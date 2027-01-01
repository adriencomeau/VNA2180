#!/usr/bin/env python3
# Copyright (C) 2025-2026 Adrien Comeau
# SPDX-License-Identifier: GPL-3.0-or-later

"""VNA2180 version 1 SCPI-style TCP gateway (one command per line)."""
import argparse
from collections import deque
import json
import math
import os
from pathlib import Path
import socket
import socketserver
import threading

from . import __version__
from .engine import MeasurementEngine, Stopped, build_frequency_grid


class CommandError(Exception):
    pass


class Instrument:
    def __init__(self, data_dir, cal_dir, device='/dev/vna2180', engine_factory=MeasurementEngine):
        self.data_dir = Path(data_dir).resolve()
        self.cal_dir = Path(cal_dir).resolve()
        self.device = device
        self.engine_factory = engine_factory
        self.settings = {
            'SENS:FUNC': 'S21',
            'SENS:FREQ:STAR': 3e6,
            'SENS:FREQ:STOP': 30e6,
            'SENS:FREQ:STEP': 50e3,
            'SENS:AVER:COUN': 1,
            'SENS:GAIN': 'LOW',
            'SOUR:AMPL:CODE': 1023,
        }
        self._lock = threading.RLock()
        self._errors = deque(maxlen=100)
        self._done = threading.Event()
        self._done.set()
        self._cancel = threading.Event()
        self._worker = None
        self._closing = False
        self._keepalive_stop = threading.Event()
        self._keepalive_thread = None
        self.state = 'IDLE'
        self.result = None

    def keep_alive_once(self):
        """Keep the existing hardware timer alive without starting a sweep."""
        # Interlock with _start() so a network INIT cannot race the pulse.
        # The engine separately takes the same non-blocking file lock as the GUI.
        with self._lock:
            if self._closing or self._keepalive_stop.is_set() or self.state == 'RUNNING':
                return False
            return MeasurementEngine().keep_alive(self.device)

    def _keepalive_loop(self, interval):
        last_error=None
        while not self._keepalive_stop.wait(interval):
            try:
                if self.keep_alive_once():
                    print('Keep-alive: RF OFF command sent',flush=True)
                    last_error=None
            except Exception as e:
                # Do not change sweep status, invalidate FETC? or flood the SCPI
                # error queue when USB is absent or temporarily unavailable.
                message=f'{type(e).__name__}: {e}'
                if message != last_error:
                    print(f'Keep-alive unavailable: {message}',flush=True)
                    last_error=message

    def start_keepalive(self, interval=60.0):
        if not math.isfinite(interval) or interval < 0:
            raise ValueError('Keep-alive interval must be finite and nonnegative')
        if interval == 0:
            return
        with self._lock:
            if self._closing or self._keepalive_thread is not None:
                return
            self._keepalive_thread=threading.Thread(
                target=self._keepalive_loop,args=(interval,),name='vna-keepalive',daemon=False)
            self._keepalive_thread.start()

    def _error(self, message, code=-200):
        with self._lock:
            self._errors.append((code, str(message).replace('\r',' ').replace('\n',' ')))

    def _parse_setting(self, key, argument):
        if not argument:
            raise CommandError('Missing argument')
        if key in ('SENS:FUNC','SENS:GAIN'):
            value = argument.upper()
            allowed = ('S11','S21') if key == 'SENS:FUNC' else ('AUTO','LOW','HIGH')
            if value not in allowed:
                raise CommandError('Expected one of '+','.join(allowed))
            return value
        if key in ('SENS:AVER:COUN','SOUR:AMPL:CODE'):
            value = int(argument)
            upper = 128 if key == 'SENS:AVER:COUN' else 1023
            if not 1 <= value <= upper:
                raise CommandError(f'Argument must be in 1..{upper}')
            return value
        value = float(argument)
        if not math.isfinite(value):
            raise CommandError('Frequency must be finite')
        if key == 'SENS:FREQ:STEP':
            if value <= 0: raise CommandError('Step must be positive')
        elif not 5000 <= value <= 182e6:
            raise CommandError('Frequency must be in 5000..182000000 Hz')
        return value

    def _start(self):
        with self._lock:
            if self._closing: raise CommandError('Server is shutting down')
            if self.state == 'RUNNING': raise CommandError('Sweep already running')
            # An attempted new acquisition must never leave an earlier trace fetchable.
            self.result = None
            self.state = 'IDLE'
            cfg = self.settings.copy()
            try:
                freq = build_frequency_grid(
                    cfg['SENS:FREQ:STAR']/1e6, cfg['SENS:FREQ:STOP']/1e6,
                    cfg['SENS:FREQ:STEP']/1e6, cfg['SENS:AVER:COUN'], cfg['SOUR:AMPL:CODE'])
            except Exception:
                self.state = 'ERROR'
                raise
            s = dict(port='A' if cfg['SENS:FUNC']=='S11' else 'B', device=self.device,
                     freq=freq, navg=cfg['SENS:AVER:COUN'],
                     gain={'AUTO':0,'LOW':5,'HIGH':6}[cfg['SENS:GAIN']],
                     amplitude=cfg['SOUR:AMPL:CODE'], label='SCPI',
                     cal_dir=self.cal_dir, continuous=False)
            self._cancel = threading.Event()
            self._done = threading.Event()
            self.state = 'RUNNING'
            self._worker = threading.Thread(target=self._run, args=(s,self._cancel,self._done),
                                             name='vna-acquisition',daemon=False)
            try:
                self._worker.start()
            except Exception:
                self.state='ERROR'; self._done.set(); raise

    def _run(self, s, cancel, done):
        errors=[]
        result=None
        state='ERROR'
        def event(kind,data):
            if kind=='error':
                errors.append(str(data))
        try:
            engine=self.engine_factory(cancel=cancel,event_sink=event)
            result=engine.run_measurement(s,self.data_dir/'raw',live=False)
            if errors: raise RuntimeError('; '.join(errors))
            if cancel.is_set(): state='ABORTED'
            elif result is not None: state='COMPLETE'
            else: raise RuntimeError('No completed acquisition')
        except Stopped:
            state='ABORTED'
            for e in errors: self._error(e)
            if errors: state='ERROR'
        except Exception as e:
            self._error(f'{type(e).__name__}: {e}')
        finally:
            with self._lock:
                self.state=state
                self.result=result if state=='COMPLETE' else None
                done.set()

    def execute(self, line):
        """Return a response string for a query, or None for a write command."""
        parts=line.strip().split(maxsplit=1)
        if not parts: return None
        key=parts[0].upper().lstrip(':')
        argument=parts[1].strip() if len(parts)>1 else ''
        query=key.endswith('?')
        try:
            if query and argument: raise CommandError('Query takes no argument')
            if query and key[:-1] in self.settings:
                with self._lock: return str(self.settings[key[:-1]])
            if key in self.settings:
                value=self._parse_setting(key,argument)
                with self._lock:
                    if self._closing: raise CommandError('Server is shutting down')
                    if self.state=='RUNNING': raise CommandError('Cannot change settings during sweep')
                    if self.settings[key] != value:
                        self.settings[key]=value
                        self.result=None
                        self.state='IDLE'
                return None
            if argument: raise CommandError('Unexpected argument')
            if key=='*IDN?':
                return f'VNA2180,VNA2180-GATEWAY,{socket.gethostname()},{__version__}'
            if key=='INIT':
                self._start(); return None
            if key=='ABOR':
                with self._lock:
                    if self.state=='RUNNING': self._cancel.set()
                return None
            if key=='*OPC?':
                with self._lock: done=self._done
                done.wait()
                return '1'
            if key=='SYST:STAT?':
                with self._lock: return self.state
            if key=='SYST:ERR?':
                with self._lock:
                    code,msg=self._errors.popleft() if self._errors else (0,'No error')
                return f'{code},{json.dumps(msg,ensure_ascii=True)}'
            if key=='FETC?':
                with self._lock:
                    if self.state!='COMPLETE' or self.result is None:
                        raise CommandError('No completed sweep available')
                    result=self.result
                df=result['df']
                values=df['S11' if result['port']=='A' else 'S21'].to_numpy(dtype=complex)
                freq=df['freq_MHz'].to_numpy(dtype=float)*1e6
                return ','.join(f'{f:.15g},{z.real:.15g},{z.imag:.15g}'
                                if math.isfinite(z.real) and math.isfinite(z.imag)
                                else f'{f:.15g},nan,nan' for f,z in zip(freq,values))
            raise CommandError('Unknown command')
        except Exception as e:
            self._error(e)
            return f'ERR,{json.dumps(str(e).replace(chr(10)," ").replace(chr(13)," "),ensure_ascii=True)}' if query else None

    def close(self):
        self._keepalive_stop.set()
        with self._lock:
            self._closing=True
            self._cancel.set()
            worker=self._worker
            keepalive=self._keepalive_thread
        if worker is not None: worker.join()
        if keepalive is not None: keepalive.join()


class Handler(socketserver.StreamRequestHandler):
    def handle(self):
        self.request.settimeout(120)
        try:
            while True:
                line=self.rfile.readline(4097)
                if not line: break
                if len(line)>4096 or not line.endswith(b'\n'):
                    self.wfile.write(b'ERR,"Command must be newline-terminated and at most 4096 bytes"\n')
                    break
                try: command=line.decode('ascii')
                except UnicodeError:
                    self.wfile.write(b'ERR,"ASCII commands only"\n')
                    continue
                reply=self.server.instrument.execute(command)
                if reply is not None: self.wfile.write(reply.encode('ascii')+b'\n')
        except (OSError, TimeoutError):
            pass


class Server(socketserver.ThreadingTCPServer):
    allow_reuse_address=True
    daemon_threads=True
    def __init__(self, address, instrument):
        self.instrument=instrument
        super().__init__(address,Handler)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bind',default='127.0.0.1',help='Network interface IP; default is loopback only')
    parser.add_argument('--port',type=int,default=5025)
    parser.add_argument('--data-dir',type=Path,default=Path.home()/'vna2180')
    parser.add_argument('--cal-dir',type=Path,help='Directory containing both calibration sets (default DATA_DIR/raw)')
    parser.add_argument('--device',default='/dev/vna2180')
    parser.add_argument('--keepalive-interval',type=float,default=60.0,
                        help='Idle RF-OFF interval in seconds; 0 disables (default 60)')
    args=parser.parse_args(argv)
    if not math.isfinite(args.keepalive_interval) or args.keepalive_interval < 0:
        parser.error('--keepalive-interval must be finite and nonnegative')
    data=args.data_dir.expanduser().resolve()
    data.mkdir(parents=True,exist_ok=True)
    os.chdir(data)
    cal=(args.cal_dir or data/'raw').expanduser().resolve()
    instrument=Instrument(data,cal,args.device)
    with Server((args.bind,args.port),instrument) as server:
        print(f'VNA2180 gateway listening on {server.server_address[0]}:{server.server_address[1]}',flush=True)
        print(f'Calibration: {cal}; serial: {args.device}',flush=True)
        try:
            if args.keepalive_interval:
                print(f'Idle keep-alive enabled ({args.keepalive_interval:g} s)',flush=True)
                if args.keepalive_interval >= 600:
                    print('Warning: keep-alive interval is at or above the 10-minute power-off timer',flush=True)
            else:
                print('Idle keep-alive disabled',flush=True)
            instrument.start_keepalive(args.keepalive_interval)
            server.serve_forever()
        except KeyboardInterrupt:
            print('Stopping gateway...',flush=True)
        finally:
            instrument.close()


if __name__=='__main__':
    main()
