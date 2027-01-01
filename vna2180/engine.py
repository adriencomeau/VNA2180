#!/usr/bin/env python3
# Copyright (C) 2025-2026 Adrien Comeau
# SPDX-License-Identifier: GPL-3.0-or-later
"""Shared measurement pipeline used by the local GUI and Ethernet server."""
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
import re
import fcntl
import hashlib
import os
import threading
import time

import numpy as np
import pandas as pd

from .hardware import VNA2180
from .rawio import VNARawIO
from .processing import VNAMeasurementProcessor
from .calibration import VNACalibration


class Stopped(Exception):
    pass


class DeviceBusy(RuntimeError):
    """Another GUI or gateway operation holds the shared hardware lock."""


def build_frequency_grid(a, b, d, n, amp):
    """Validate the original GUI parameters (MHz) before allocating the grid."""
    if not all(np.isfinite([a,b,d])) or not (0.005 <= a <= b <= 182 and d > 0):
        raise ValueError('Require 0.005 <= start <= stop <= 182 MHz, and step > 0')
    if not 1 <= n <= 128 or not 1 <= amp <= 1023:
        raise ValueError('Averages: 1-128; DDS: 1-1023')
    ratio = (b-a)/d
    if not np.isfinite(ratio) or ratio >= 200000:
        raise ValueError('Limit: 200,000 frames per acquisition')
    count = int(np.floor(ratio + 1e-8))+1
    if count*n > 200000:
        raise ValueError('Limit: 200,000 frames per acquisition')
    return np.round(a + np.arange(count)*d, 12)


class MeasurementEngine:
    """Tk-independent engine. GUI overrides the event sink and shares its cancel event."""

    def __init__(self, cancel=None, event_sink=None):
        self.cancel = cancel if cancel is not None else threading.Event()
        self._event_sink = event_sink

    def _measurement_event(self, kind, data):
        if self._event_sink is not None:
            self._event_sink(kind, data)

    def check_stop(self):
        if self.cancel.is_set(): raise Stopped()

    @contextmanager
    def session(self, device, port):
        v=VNA2180(port=device,verbose=False)
        try:
            if port=='A':
                v.initArm(); v.relayArm(port='A'); v.detectorConfig()
            else:
                for command in (bytes.fromhex('41 86 05'),bytes.fromhex('4A 10'),bytes.fromhex('41 86 05'),bytes.fromhex('4B 2B'),b'G01EDA662',bytes.fromhex('4B AB'),b'B'):
                    v.send(command)
            yield v
        finally:
            errors=[]
            for name in ('rfOff','relayOff','final','close'):
                try: getattr(v,name)()
                except Exception as e: errors.append(f'{name}: {e}')
            if errors: self._measurement_event('error','Hardware shutdown: '+'; '.join(errors))

    def capture(self,v,port,freq,navg,gain,amplitude,label,part=0,parts=1,cal=False,on_point=None):
        auto=port=='B' and gain==0
        active=5 if auto else gain
        if port=='B':
            m=f'M{amplitude:04X}'.encode('ascii'); a=bytes([0x41,0x86,active])
            for cmd in ((a,m) if cal and active==5 else (m,a)): v.send(cmd)
        rows=[]; frames=[]; clipped=0
        def rawdf(rows,frames):
            df=pd.DataFrame(rows); df['frame']=frames; df.attrs['stage']='raw'; return df
        def read(f):
            self.check_stop(); time.sleep(.05)
            frame=v.getRaw() if port=='A' else v.getRawPortB(f)
            expected=int(f/400.0*2**32+.5)&0xffffffff
            if len(frame)!=72 or (port=='B' and int.from_bytes(frame[:4],'big')!=expected):
                raise RuntimeError(f'Invalid raw frame at {f:.6f} MHz')
            return frame
        def set_gain(g):
            nonlocal active
            if active!=g: v.send(bytes([0x41,0x86,g])); active=g
        def rail(frame):
            samples=np.frombuffer(frame[4:68],dtype='>u2')
            return bool(np.any((samples<=64)|(samples>=65471)))
        def receiver_peak(frame):
            x=np.frombuffer(frame[4:36],dtype='>u2').astype(float)
            return float(np.max(np.abs(x-x.mean())))
        for idx,f in enumerate(freq):
            try:
                self.check_stop(); f=float(f)
                if port=='A': v.setDDS(f)
                if auto:
                    # Start each point low; switch only with headroom. Retry low if high clips.
                    set_gain(5); probe=read(f)
                    if not rail(probe) and receiver_peak(probe)<6500:
                        set_gain(6); probe_hi=read(f)
                        if not rail(probe_hi): point_frames=[probe_hi]
                        else: set_gain(5); point_frames=[probe]
                    else: point_frames=[probe]
                else: point_frames=[]
                while len(point_frames)<navg: point_frames.append(read(f))
                if auto and active==6 and any(map(rail,point_frames)):
                    set_gain(5); point_frames=[read(f) for _ in range(navg)]
            except Stopped:
                if cal or not rows: raise
                break
            point_rows=[]
            for k,frame in enumerate(point_frames):
                row=dict(port=port,label=label,freq_MHz=f,sample=k)
                if port=='B':
                    row.update(A=active,M=amplitude,clip_warning=rail(frame)); clipped+=int(row['clip_warning'])
                point_rows.append(row)
            rows.extend(point_rows); frames.extend(point_frames)
            if on_point: on_point(rawdf(point_rows,point_frames),active,idx+1,len(freq))
            self._measurement_event('progress',(100*(part+(idx+1)/len(freq))/parts,f'{f:.6f} MHz  |  {idx+1}/{len(freq)}'))
        return rawdf(rows,frames),clipped

    @staticmethod
    def cal_files(port,d):
        names=[f'CAL_A_{s}_B.raw' for s in ('OPEN','SHORT','LOAD')] if port=='A' else [f'CAL_B_THRU_{i}.raw' for i in (1,2)]
        return [d/n for n in names]

    def load_cal(self,port,d):
        files=self.cal_files(port,d)
        if not all(p.is_file() for p in files): raise RuntimeError('Missing calibration files: '+', '.join(p.name for p in files if not p.is_file()))
        io=VNARawIO(); proc=VNAMeasurementProcessor(); cal=VNACalibration()
        if port=='A': info=cal.loadCal(io,proc,*map(str,files))
        else:
            # Refuse old misaligned Port B captures rather than silently decode.
            for file in files: self.validate_b(io.loadRaw(str(file)))
            info=cal.loadCalPortB(io,proc,*map(str,files))
        return cal,info

    @staticmethod
    def validate_b(raw):
        for f,frame in zip(raw['freq_MHz'],raw['frame']):
            word=int(float(f)/400.0*2**32+.5)&0xffffffff
            if len(frame)!=72 or int.from_bytes(frame[:4],'big')!=word:
                raise RuntimeError('Port B RAW is not DDS-aligned; use synchronized acquisition files')

    @staticmethod
    def process(raw,port,gain,cal,info):
        proc=VNAMeasurementProcessor()
        x=proc.decodeMeas(raw); x=proc.conditionMeas(x); x=proc.extractPhasorsFromMeas(x)
        avg=proc.avgPhasorsByFreq(x)
        if port=='B': return cal.applyCalibrationPortB(avg,info,gain=gain)['df']
        cf=info['df']['freq_MHz']; f=avg['df']['freq_MHz']
        if f.min()<cf.min()-1e-8 or f.max()>cf.max()+1e-8: raise RuntimeError('DUT outside OSL calibration frequency range')
        df=cal.apply_calibration(avg,info)['df'].copy()
        df['S11']=df['Gamma']
        df['S11_mag']=np.abs(df['S11'])
        df['S11_dB']=-df['ReturnLoss']
        df['S11_phase_deg']=np.angle(df['S11'].to_numpy(dtype=complex),deg=True)
        return df

    @contextmanager
    def operation_lock(self, device):
        """Reject concurrent acquisitions (including interactive calibration prompts).

        Shared by local GUI and server running under the same Linux account.
        The serial driver additionally requests exclusive access to the tty.
        """
        directory = Path(os.environ.get('XDG_STATE_HOME') or Path.home()/'.local/state')/'vna2180'
        directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        identity = hashlib.sha256(os.path.realpath(device).encode()).hexdigest()[:24]
        with (directory/('device-'+identity+'.lock')).open('a') as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise DeviceBusy('VNA busy: another acquisition or calibration owns the device') from None
            try:
                yield
            finally:
                fcntl.flock(lock, fcntl.LOCK_UN)

    def keep_alive(self, device):
        """Send RF OFF only when no other operation owns the VNA.

        A successful serial write does not establish that the instrument is on.
        This is the bench-tested workaround, not an AutoPwrOff setting command.
        """
        try:
            with self.operation_lock(device):
                v=VNA2180(port=device,verbose=False)
                try:
                    v.rfOff()
                finally:
                    v.close()
        except DeviceBusy:
            return False
        return True

    def run_measurement(self, s, raw_dir, *, sweep_context=None, live=True):
        """Run the original calibrated sweep pipeline; return last completed/partial sweep."""
        with self.operation_lock(s['device']):
            return self._run_measurement_locked(s, raw_dir, sweep_context=sweep_context, live=live)

    def _run_measurement_locked(self, s, raw_dir, *, sweep_context=None, live=True):
        raw_dir=Path(raw_dir).resolve()
        raw_dir.mkdir(parents=True, exist_ok=True)
        cal,info=self.load_cal(s['port'],s['cal_dir'])
        grids=[info['tables'][g]['freq_MHz'] for g in ([5,6] if s['gain']==0 else [s['gain']])] if s['port']=='B' else [info['df']['freq_MHz']]
        if any(s['freq'][0]<cf.min()-1e-8 or s['freq'][-1]>cf.max()+1e-8 for cf in grids): raise RuntimeError('Sweep outside calibration range')
        sweep=0; result=None
        self.check_stop()
        with self.session(s['device'],s['port']) as v:
            while not self.cancel.is_set():
                sweep+=1; points=[]; last=0
                span = (s['freq'][0], s['freq'][-1])
                # Read once per sweep, including each continuous sweep.
                ham_bands = sweep_context(*span) if sweep_context and s['port']=='A' else ()
                def on_point(raw,gain,idx,total):
                    nonlocal last
                    df=self.process(raw,s['port'],gain,cal,info)
                    if s['port']=='B':
                        df['A']=gain; df['M']=s['amplitude']; df['clip_warning']=bool(raw['clip_warning'].any())
                        if df['clip_warning'].any(): df.loc[:,['S21','S21_mag','S21_dB','S21_phase_deg']]=np.nan
                    points.append(df)
                    now=time.monotonic()
                    if live and (idx==1 or idx==total or now-last>=.15):
                        last=now
                        self._measurement_event('live',dict(df=pd.concat(points,ignore_index=True),port=s['port'],label=s['label'],status=f'Sweep {sweep}: {idx}/{total}',span=span,ham_bands=ham_bands))
                raw,clipped=self.capture(v,s['port'],s['freq'],s['navg'],s['gain'],s['amplitude'],s['label'],on_point=on_point)
                safe=re.sub(r'[^A-Za-z0-9_.-]+','_',s['label']); stamp=datetime.now().strftime('%Y%m%d_%H%M%S_%f')
                path=raw_dir/f'Meas_{s["port"]}_{safe}_{stamp}.raw'
                VNARawIO().saveRaw(str(path),raw)
                result=dict(df=pd.concat(points,ignore_index=True),port=s['port'],label=s['label'],span=span,ham_bands=ham_bands,raw_path=str(path),cal_dir=str(s['cal_dir']),measured_at=datetime.now().isoformat(),status=('Stopped - partial sweep saved: ' if self.cancel.is_set() else 'Saved ')+path.name+(f' | WARNING: {clipped} frames near ADC rails' if clipped else ''))
                self._measurement_event('result',result)
                if not s['continuous'] or self.cancel.is_set(): break
        return result
