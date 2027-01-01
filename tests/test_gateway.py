#!/usr/bin/env python3
# Copyright (C) 2025-2026 Adrien Comeau
# SPDX-License-Identifier: GPL-3.0-or-later
"""Hardware-free regression tests. The physical serial port is never opened."""
import importlib.util
import sys
import types

# The development test environment may lack serial and the plotting dependency.
# Stub only missing imports; the engine, processing and calibration code are real.
if importlib.util.find_spec('serial') is None:
    serial=types.ModuleType('serial')
    def no_serial(*args, **kwargs):
        raise AssertionError('A unit test attempted to open real serial hardware')
    serial.Serial=no_serial
    sys.modules['serial']=serial
if importlib.util.find_spec('skrf') is None:
    skrf=types.ModuleType('skrf')
    skrf.__path__=[]
    skrf.plotting=types.ModuleType('skrf.plotting')
    sys.modules.update({'skrf':skrf,'skrf.plotting':skrf.plotting})

from pathlib import Path
import math
import os
import socket
import tempfile
import threading
import unittest
from unittest.mock import Mock
from unittest.mock import patch

import numpy as np
import pandas as pd

from vna2180.engine import MeasurementEngine, build_frequency_grid
from vna2180.rawio import VNARawIO
from vna2180.scpi_server import Instrument, Server


def frame(freq, i_amp=20, v_amp=1000, clipped=False):
    word=int(freq/400.0*2**32+.5)&0xffffffff
    x=np.cos(2*np.pi*np.arange(16)/16)
    a=np.round(32768+i_amp*x).astype('>u2')
    b=np.round(32768+v_amp*x).astype('>u2')
    if clipped: a[0]=0
    return word.to_bytes(4,'big')+a.tobytes()+b.tobytes()+b'\x00\x00\x00\x00'


class FakeHardware:
    events=[]
    clipped=False
    def __init__(self, **kwargs):
        self.freq=3
        self.events.append('open')
    def initArm(self): self.events.append('arm')
    def relayArm(self,port='A'): self.events.append('relay'+port)
    def detectorConfig(self): self.events.append('detector')
    def send(self,command): self.events.append(command)
    def setDDS(self,f): self.freq=f
    def getRaw(self): return frame(self.freq)
    def getRawPortB(self,f): return frame(f,clipped=self.clipped)
    def rfOff(self): self.events.append('rfOff')
    def relayOff(self): self.events.append('relayOff')
    def final(self): self.events.append('final')
    def close(self): self.events.append('close')


def save_cal(directory):
    io=VNARawIO()
    for name,i,v in [('CAL_A_OPEN_B.raw',1,1000),('CAL_A_SHORT_B.raw',1000,50),
                      ('CAL_A_LOAD_B.raw',20,1000),('CAL_B_THRU_1.raw',20,1000),
                      ('CAL_B_THRU_2.raw',20,1000)]:
        df=pd.DataFrame({'freq_MHz':[3.,4.], 'frame':[frame(3,i,v),frame(4,i,v)]})
        df.attrs['stage']='raw'
        io.saveRaw(str(directory/name),df)


class GatewayTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.dir=Path(self.temp.name)
        self.old_cwd=Path.cwd()
        os.chdir(self.dir)
        self.addCleanup(os.chdir,self.old_cwd)
        self.cal=self.dir/'raw'
        self.cal.mkdir()
        save_cal(self.cal)
        FakeHardware.events.clear()
        FakeHardware.clipped=False
        self.patches=[patch('vna2180.engine.VNA2180',FakeHardware),
                      patch('vna2180.engine.time.sleep',return_value=None),
                      patch.dict(os.environ,{'XDG_STATE_HOME':str(self.dir/'state')})]
        for p in self.patches: p.start(); self.addCleanup(p.stop)
        self.instrument=Instrument(self.dir,self.cal)
        self.addCleanup(self.instrument.close)
        for command in ('SENS:FREQ:STAR 3000000','SENS:FREQ:STOP 4000000','SENS:FREQ:STEP 1000000'):
            self.instrument.execute(command)

    def test_grid_limits(self):
        np.testing.assert_array_equal(build_frequency_grid(3,4,.5,1,1023),[3,3.5,4])
        for args in [(3,2,.1,1,1023),(3,4,1e-12,1,1023),(3,4,.1,129,1023),
                     (3,4,.1,1,0),(.001,4,.1,1,100),(3,4,float('nan'),1,1)]:
            with self.assertRaises(ValueError): build_frequency_grid(*args)

    def test_actual_calibrated_a_and_b(self):
        for mode,expected in [('S11',0),('S21',1)]:
            self.instrument.execute('SENS:FUNC '+mode)
            self.instrument.execute('INIT')
            self.assertEqual(self.instrument.execute('*OPC?'),'1')
            self.assertEqual(self.instrument.execute('SYST:STAT?'),'COMPLETE',self.instrument.execute('SYST:ERR?'))
            result=np.array([float(x) for x in self.instrument.execute('FETC?').split(',')]).reshape(-1,3)
            np.testing.assert_allclose(result[:,0],[3e6,4e6])
            np.testing.assert_allclose(result[:,1],expected,atol=1e-10)
            np.testing.assert_allclose(result[:,2],0,atol=1e-10)
            self.assertEqual(FakeHardware.events[-4:],['rfOff','relayOff','final','close'])
        self.assertEqual(len(list(self.cal.glob('Meas_*.raw'))),2)

    def test_clipping(self):
        FakeHardware.clipped=True
        self.instrument.execute('INIT')
        self.instrument.execute('*OPC?')
        self.assertEqual(self.instrument.execute('SYST:STAT?'),'COMPLETE')
        self.assertTrue(math.isnan(float(self.instrument.execute('FETC?').split(',')[1])))

    def test_no_stale_result(self):
        self.instrument.execute('INIT')
        self.instrument.execute('*OPC?')
        self.assertFalse(self.instrument.execute('FETC?').startswith('ERR'))
        self.instrument.execute('SENS:FREQ:STOP 5000000')
        self.assertTrue(self.instrument.execute('FETC?').startswith('ERR'))
        self.instrument.execute('INIT')
        self.instrument.execute('*OPC?')
        self.assertEqual(self.instrument.execute('SYST:STAT?'),'ERROR')
        self.assertTrue(self.instrument.execute('FETC?').startswith('ERR'))

    def test_commands_and_errors(self):
        self.assertIn('VNA2180-GATEWAY',self.instrument.execute('*IDN?'))
        self.assertIsNone(self.instrument.execute('SENS:AVER:COUN 128'))
        self.assertEqual(self.instrument.execute('SENS:AVER:COUN?'),'128')
        self.instrument.execute('SENS:AVER:COUN 129')
        self.assertEqual(self.instrument.execute('SENS:AVER:COUN?'),'128')
        self.assertTrue(self.instrument.execute('SYST:ERR?').startswith('-200,'))
        self.assertTrue(self.instrument.execute('SYST:ERR?').startswith('0,'))
        self.assertTrue(self.instrument.execute('INVALID?').startswith('ERR,'))
        self.assertTrue(self.instrument.execute('SENS:FUNC? B').startswith('ERR,'))

    def test_lock(self):
        with MeasurementEngine().operation_lock('/dev/vna2180'):
            self.instrument.execute('INIT')
            self.instrument.execute('*OPC?')
            self.assertEqual(self.instrument.execute('SYST:STAT?'),'ERROR')
            self.assertIn('VNA busy',self.instrument.execute('SYST:ERR?'))
            self.assertNotIn('open',FakeHardware.events)

    def test_keepalive_idle_preserves_result(self):
        self.instrument.execute('INIT')
        self.instrument.execute('*OPC?')
        self.assertEqual(self.instrument.execute('SYST:STAT?'),'COMPLETE')
        trace=self.instrument.execute('FETC?')
        FakeHardware.events.clear()
        self.assertTrue(self.instrument.keep_alive_once())
        self.assertEqual(FakeHardware.events,['open','rfOff','close'])
        self.assertEqual(self.instrument.execute('SYST:STAT?'),'COMPLETE')
        self.assertEqual(self.instrument.execute('FETC?'),trace)
        self.assertEqual(self.instrument.execute('SYST:ERR?'),'0,"No error"')

    def test_keepalive_skips_gui_lock(self):
        with MeasurementEngine().operation_lock('/dev/vna2180'):
            self.assertFalse(self.instrument.keep_alive_once())
            self.assertEqual(FakeHardware.events,[])
        self.assertTrue(self.instrument.keep_alive_once())

    def test_keepalive_skips_running_sweep_and_closed_server(self):
        self.instrument.state='RUNNING'
        self.assertFalse(self.instrument.keep_alive_once())
        self.assertEqual(FakeHardware.events,[])
        self.instrument.state='IDLE'
        self.instrument.close()
        self.assertFalse(self.instrument.keep_alive_once())
        self.assertEqual(FakeHardware.events,[])

    def test_keepalive_closes_on_error(self):
        with patch.object(FakeHardware,'rfOff',side_effect=OSError('USB disconnected')):
            with self.assertRaises(OSError):
                self.instrument.keep_alive_once()
        self.assertEqual(FakeHardware.events,['open','close'])
        self.assertTrue(self.instrument.keep_alive_once())
        self.assertEqual(self.instrument.execute('SYST:ERR?'),'0,"No error"')

    def test_keepalive_worker_shutdown(self):
        self.instrument.start_keepalive(0)
        self.assertIsNone(self.instrument._keepalive_thread)
        sent=threading.Event()
        self.instrument.keep_alive_once=Mock(side_effect=lambda:(sent.set() or True))
        self.instrument.start_keepalive(.02)
        self.assertTrue(sent.wait(2))
        self.instrument.close()
        thread=self.instrument._keepalive_thread
        self.assertFalse(thread.is_alive())

    def test_abort_and_busy_settings(self):
        started=threading.Event()
        class BlockingEngine:
            def __init__(self,cancel,event_sink):
                self.cancel=cancel
            def run_measurement(self,*args,**kwargs):
                started.set()
                if not self.cancel.wait(3): raise RuntimeError('Test timed out')
                return None
        self.instrument.engine_factory=BlockingEngine
        self.instrument.execute('INIT')
        self.assertTrue(started.wait(1))
        self.instrument.execute('SENS:GAIN HIGH')
        self.assertEqual(self.instrument.execute('SENS:GAIN?'),'LOW')
        self.instrument.execute('ABOR')
        self.assertEqual(self.instrument.execute('*OPC?'),'1')
        self.assertEqual(self.instrument.execute('SYST:STAT?'),'ABORTED')
        self.assertTrue(self.instrument.execute('FETC?').startswith('ERR'))

    def test_socket(self):
        with Server(('127.0.0.1',0),self.instrument) as server:
            t=threading.Thread(target=server.serve_forever,daemon=True); t.start()
            try:
                with socket.create_connection(server.server_address,timeout=3) as sock:
                    with sock.makefile('rwb') as f:
                        f.write(b'*IDN?\nSENS:FUNC S11\nSENS:FUNC?\nINIT\n*OPC?\nFETC?\n'); f.flush()
                        self.assertIn(b'VNA2180',f.readline())
                        self.assertEqual(f.readline(),b'S11\n')
                        self.assertEqual(f.readline(),b'1\n')
                        self.assertEqual(len(f.readline().strip().split(b',')),6)
            finally:
                server.shutdown(); t.join()

    def test_gui_uses_same_methods(self):
        import vna_app
        self.assertIs(vna_app.VNAApp.capture,MeasurementEngine.capture)
        self.assertIs(vna_app.VNAApp.session,MeasurementEngine.session)
        self.assertIs(vna_app.VNAApp.run_measurement,MeasurementEngine.run_measurement)


if __name__=='__main__':
    unittest.main()
