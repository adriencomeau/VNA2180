#!/usr/bin/env python3
# Copyright (C) 2025-2026 Adrien Comeau
# SPDX-License-Identifier: GPL-3.0-or-later

"""VNA2180 desktop front end. Run alongside your existing vna2180 package."""
import queue
import threading
import time
import re
from datetime import datetime
from pathlib import Path
from contextlib import contextmanager
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from vna2180 import VNA2180, VNARawIO, VNAMeasurementProcessor, VNACalibration, __version__


class Stopped(Exception):
    pass


class VNAApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title('VNA2180 | Vector Network Analyzer')
        self.geometry('1440x900')
        self.minsize(920, 620)
        self.events = queue.Queue()
        self.cancel = threading.Event()
        self.worker = None
        self.result = None
        self.references = {}
        self.marker_freqs = {}
        self.plot_lines = []
        self.plot_key = None
        self.active_marker = tk.StringVar(value="M1")
        self.track = tk.StringVar(value="Off")
        self.delta = tk.BooleanVar(value=False)
        self.continuous = tk.BooleanVar(value=False)
        self.math_trace = tk.StringVar(value="None")
        self.marker_metric = tk.StringVar(value="Primary")
        self.axes = []
        self.smith_axis = None
        self.smith_line = None
        self.s11_view = tk.StringVar(value="All + Smith")
        self.marker_artists = []
        self.raw_dir = Path('raw').resolve()
        self.raw_dir.mkdir(exist_ok=True)
        self.cal_dir = self.raw_dir
        self.mode = tk.StringVar(value='S21 — Transmission (B)')
        self.port = tk.StringVar(value='/dev/vna2180')
        self.start = tk.StringVar(value='3.0')
        self.stop = tk.StringVar(value='30.0')
        self.step = tk.StringVar(value='0.05')
        self.avg = tk.StringVar(value='1')
        self.gain = tk.StringVar(value='Low (05)')
        self.amp = tk.StringVar(value='1023')
        self.label = tk.StringVar(value='DUT')
        self.status = tk.StringVar(value='Ready — device opens only during acquisition')
        self.cal_status = tk.StringVar()
        self.point_status = tk.StringVar(value='')
        self.marker = tk.StringVar(value='Click a trace to place a marker')
        self.build()
        self.refresh_cal()
        self.protocol('WM_DELETE_WINDOW', self.close_window)
        self.after(80, self.poll)

    def build(self):
        style = ttk.Style(self)
        style.configure('Heading.TLabel', font=('TkDefaultFont', 11, 'bold'))
        style.configure('Run.TButton', font=('TkDefaultFont', 11, 'bold'))
        header = ttk.Frame(self, padding=(14, 10)); header.pack(fill='x')
        ttk.Label(header, text='VNA2180', font=('TkDefaultFont', 20, 'bold')).pack(side='left')
        ttk.Label(header, text=f'   VECTOR NETWORK ANALYZER  /  V{__version__}').pack(side='left')
        self.stop_button = ttk.Button(header, text='■  Stop', command=self.request_stop, state='disabled')
        self.stop_button.pack(side='right', padx=(6,0))
        self.controls = []
        self.run_button = ttk.Button(header, text='▶  Sweep', command=self.run_sweep, style='Run.TButton')
        self.run_button.pack(side='right'); self.controls.append(self.run_button)
        repeat=ttk.Checkbutton(header,text='Continuous',variable=self.continuous); repeat.pack(side='right',padx=8); self.controls.append(repeat)
        body = ttk.Panedwindow(self, orient='horizontal'); body.pack(fill='both', expand=True, padx=12, pady=(0,6))
        sidebar = ttk.Frame(body, width=315); right = ttk.Frame(body, padding=5)
        body.add(sidebar, weight=0); body.add(right, weight=1)
        sc = tk.Canvas(sidebar, width=285, highlightthickness=0)
        sb = ttk.Scrollbar(sidebar, orient='vertical', command=sc.yview)
        sc.configure(yscrollcommand=sb.set); sb.pack(side='right',fill='y'); sc.pack(side='left',fill='both',expand=True)
        left = ttk.Frame(sc,padding=8); win=sc.create_window((0,0),window=left,anchor='nw')
        left.bind('<Configure>',lambda e:sc.configure(scrollregion=sc.bbox('all')))
        sc.bind('<Configure>',lambda e:sc.itemconfigure(win,width=e.width))
        def group(title):
            f = ttk.LabelFrame(left, text=title, padding=9); f.pack(fill='x', pady=(0,8)); return f
        def entry(parent, text, variable):
            r = ttk.Frame(parent); r.pack(fill='x', pady=3)
            ttk.Label(r, text=text, width=15).pack(side='left')
            e = ttk.Entry(r, textvariable=variable, width=15); e.pack(side='right', fill='x', expand=True); self.controls.append(e)
        def button(parent, text, command):
            b = ttk.Button(parent, text=text, command=command); b.pack(fill='x', pady=2); self.controls.append(b); return b
        f = group('Instrument')
        entry(f, 'Serial device', self.port)
        c = ttk.Combobox(f, textvariable=self.mode, values=['S21 — Transmission (B)', 'S11 — Reflection (A)'], state='readonly', width=25)
        c.pack(fill='x', pady=4); self.controls.append(c)
        c.bind('<<ComboboxSelected>>', lambda _: self.refresh_cal())
        ttk.Label(f,text='S11 display').pack(anchor='w')
        view=ttk.Combobox(f,textvariable=self.s11_view,values=['All + Smith','Magnitude / Phase','SWR','Impedance','Smith chart'],state='readonly',width=25)
        view.pack(fill='x',pady=3)
        view.bind('<<ComboboxSelected>>',lambda _: self.draw_result())
        f = group('Sweep settings')
        for text, var in [('Start (MHz)',self.start),('Stop (MHz)',self.stop),('Step (MHz)',self.step),('Averages',self.avg),('Run label',self.label)]: entry(f,text,var)
        r = ttk.Frame(f); r.pack(fill='x', pady=3); ttk.Label(r,text='B receiver gain').pack(side='left')
        c = ttk.Combobox(r, textvariable=self.gain, values=['Low (05)','High (06)','Auto'], state='readonly', width=11); c.pack(side='right'); self.controls.append(c)
        entry(f,'B DDS (1–1023)',self.amp)
        f = group('Calibration')
        ttk.Label(f,textvariable=self.cal_status,wraplength=245,justify='left').pack(anchor='w',pady=(0,4))
        button(f,'Select calibration folder…',self.select_cal)
        button(f,'Calibrate Port A — OSL',lambda:self.calibrate('A'))
        button(f,'Calibrate Port B — THRU',lambda:self.calibrate('B'))
        f = group('Measurement files')
        button(f,'Open RAW sweep…',self.open_raw)
        button(f,'Export CSV…',self.export_csv)
        button(f,'Save plot…',self.save_plot)
        f = group('Trace memory')
        button(f,'Store named trace…',self.store_reference)
        button(f,'Clear selected trace',self.clear_reference)
        self.trace_list = tk.Listbox(f,height=4,exportselection=False)
        self.trace_list.pack(fill='x',pady=3)
        ttk.Button(f,text='Show / hide selected',command=self.toggle_reference).pack(fill='x')
        ttk.Label(f,text='Trace math (current − reference)').pack(anchor='w')
        self.math_box=ttk.Combobox(f,textvariable=self.math_trace,values=['None'],state='readonly'); self.math_box.pack(fill='x')
        self.math_box.bind('<<ComboboxSelected>>',lambda _:self.draw_result())
        f = group('Markers')
        r=ttk.Frame(f); r.pack(fill='x')
        ttk.Combobox(r,textvariable=self.active_marker,values=['M1','M2','M3','M4'],state='readonly',width=5).pack(side='left')
        self.active_marker.trace_add('write',lambda *_:self.update_markers())
        ttk.Checkbutton(r,text='Δ to M1',variable=self.delta,command=self.update_markers).pack(side='right')
        r=ttk.Frame(f); r.pack(fill='x',pady=2)
        ttk.Label(r,text='Search').pack(side='left')
        ttk.Combobox(r,textvariable=self.marker_metric,values=['Primary','Magnitude','Phase','SWR','R','X'],state='readonly',width=12).pack(side='right')
        for entries in [[('Peak',lambda:self.search_marker('peak')),('Min',lambda:self.search_marker('min'))], [('◀ Peak',lambda:self.search_marker('peak',-1)),('Peak ▶',lambda:self.search_marker('peak',1))], [('◀ Min',lambda:self.search_marker('min',-1)),('Min ▶',lambda:self.search_marker('min',1))], [('Centre sweep',self.center_marker),('Clear marker',self.clear_marker)]]:
            r=ttk.Frame(f); r.pack(fill='x',pady=2)
            for text,command in entries: ttk.Button(r,text=text,command=command).pack(side='left',fill='x',expand=True,padx=1)
        r=ttk.Frame(f); r.pack(fill='x',pady=2)
        ttk.Label(r,text='Track active marker').pack(side='left')
        ttk.Combobox(r,textvariable=self.track,values=['Off','Peak','Min'],state='readonly',width=7).pack(side='right')
        self.figure = Figure(figsize=(9,6),dpi=100,layout='constrained')
        self.canvas = FigureCanvasTkAgg(self.figure, master=right)
        self.toolbar = NavigationToolbar2Tk(self.canvas,right,pack_toolbar=False); self.toolbar.update(); self.toolbar.pack(fill='x',side='top')
        self.canvas.get_tk_widget().pack(fill='both',expand=True)
        self.canvas.mpl_connect('button_press_event', self.click_marker)
        self.figure.text(.5,.5,'Connect the VNA or open a saved RAW sweep',ha='center',va='center',fontsize=14,color='#64748b')
        self.canvas.draw()
        ttk.Label(right,textvariable=self.marker,anchor='w',padding=5,wraplength=1050,justify='left').pack(fill='x')
        foot = ttk.Frame(self,padding=(14,4)); foot.pack(fill='x')
        ttk.Label(foot,textvariable=self.status).pack(anchor='w')
        ttk.Label(foot,textvariable=self.point_status).pack(side='right')
        self.progress = ttk.Progressbar(foot,maximum=100); self.progress.pack(fill='x',expand=True,pady=5)

    def refresh_cal(self):
        a = all((self.cal_dir / f'CAL_A_{s}_B.raw').is_file() for s in ('OPEN','SHORT','LOAD'))
        b = all((self.cal_dir / f'CAL_B_THRU_{i}.raw').is_file() for i in (1,2))
        self.cal_status.set(f'A / OSL: {"files present" if a else "not loaded"}\nB / THRU: {"files present" if b else "not loaded"}\n{self.cal_dir}')

    def select_cal(self):
        d = filedialog.askdirectory(initialdir=self.cal_dir)
        if d: self.cal_dir = Path(d); self.refresh_cal()

    def settings(self):
        a,b,d = (float(x.get()) for x in (self.start,self.stop,self.step))
        n = int(self.avg.get()); amp = int(self.amp.get())
        port = 'B' if self.mode.get().startswith('S21') else 'A'
        if not all(np.isfinite([a,b,d])) or not (0.005 <= a <= b <= 182 and d > 0):
            raise ValueError('Require 0.005 ≤ start ≤ stop ≤ 182 MHz, and step > 0')
        if not 1 <= n <= 128 or not 1 <= amp <= 1023: raise ValueError('Averages: 1–128; DDS: 1–1023')
        count = int(np.floor((b-a)/d + 1e-8))+1
        if count*n > 200000: raise ValueError('Limit: 200,000 frames per acquisition')
        freq = a + np.arange(count)*d
        freq = np.round(freq, 12)
        return dict(port=port,device=self.port.get().strip(),freq=freq,navg=n,gain=0 if self.gain.get()=='Auto' else (5 if self.gain.get().startswith('Low') else 6),amplitude=amp,label=self.label.get().strip() or 'DUT',cal_dir=self.cal_dir,continuous=self.continuous.get())

    def launch(self, fn):
        if self.worker is not None: return
        self.cancel.clear(); self.progress['value']=0; self.point_status.set('')
        for c in self.controls: c.state(['disabled'])
        self.stop_button.state(['!disabled']); self.status.set('Working…')
        def work():
            try: fn()
            except Stopped: self.events.put(('status','Stopped — no additional complete frequency points saved'))
            except Exception as e: self.events.put(('error',f'{type(e).__name__}: {e}'))
            finally: self.events.put(('done',None))
        self.worker = threading.Thread(target=work,daemon=False); self.worker.start()

    def check_stop(self):
        if self.cancel.is_set(): raise Stopped()

    def request_stop(self):
        self.cancel.set(); self.status.set('Stopping after current hardware operation…')

    def poll(self):
        try:
            while True:
                kind,data=self.events.get_nowait()
                if kind=='progress':
                    p,msg=data; self.progress['value']=p; self.point_status.set(msg)
                elif kind=='status': self.status.set(data)
                elif kind in ('result','live'):
                    self.result=data; self.draw_result(live=(kind=='live')); self.status.set(data['status'])
                elif kind=='prompt':
                    label,answer,reply=data
                    if self.cancel.is_set(): reply.append(False)
                    else: reply.append(messagebox.askokcancel('Port A calibration',f'Connect {label} to Port A, then press OK.',parent=self))
                    answer.set()
                elif kind=='cal_dir': self.cal_dir=data; self.refresh_cal(); self.status.set('Calibration saved — selected new profile')
                elif kind=='error': self.status.set('Error — see dialog'); messagebox.showerror('VNA2180',data,parent=self)
                elif kind=='done':
                    self.worker=None
                    for c in self.controls: c.state(['!disabled'])
                    self.stop_button.state(['disabled'])
        except queue.Empty: pass
        self.after(80,self.poll)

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
            if errors: self.events.put(('error','Hardware shutdown: '+'; '.join(errors)))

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
            self.events.put(('progress',(100*(part+(idx+1)/len(freq))/parts,f'{f:.6f} MHz  |  {idx+1}/{len(freq)}')))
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

    def run_sweep(self):
        try: s=self.settings()
        except Exception as e: messagebox.showerror('Sweep settings',str(e),parent=self); return
        def work():
            cal,info=self.load_cal(s['port'],s['cal_dir'])
            grids=[info['tables'][g]['freq_MHz'] for g in ([5,6] if s['gain']==0 else [s['gain']])] if s['port']=='B' else [info['df']['freq_MHz']]
            if any(s['freq'][0]<cf.min()-1e-8 or s['freq'][-1]>cf.max()+1e-8 for cf in grids): raise RuntimeError('Sweep outside calibration range')
            sweep=0
            with self.session(s['device'],s['port']) as v:
                while not self.cancel.is_set():
                    sweep+=1; points=[]; last=0
                    def on_point(raw,gain,idx,total):
                        nonlocal last
                        df=self.process(raw,s['port'],gain,cal,info)
                        if s['port']=='B':
                            df['A']=gain; df['M']=s['amplitude']; df['clip_warning']=bool(raw['clip_warning'].any())
                            if df['clip_warning'].any(): df.loc[:,['S21','S21_mag','S21_dB','S21_phase_deg']]=np.nan
                        points.append(df)
                        now=time.monotonic()
                        if idx==1 or idx==total or now-last>=.15:
                            last=now
                            self.events.put(('live',dict(df=pd.concat(points,ignore_index=True),port=s['port'],label=s['label'],status=f'Sweep {sweep}: {idx}/{total}',span=(s['freq'][0],s['freq'][-1]))))
                    raw,clipped=self.capture(v,s['port'],s['freq'],s['navg'],s['gain'],s['amplitude'],s['label'],on_point=on_point)
                    safe=re.sub(r'[^A-Za-z0-9_.-]+','_',s['label']); stamp=datetime.now().strftime('%Y%m%d_%H%M%S_%f')
                    path=self.raw_dir/f'Meas_{s["port"]}_{safe}_{stamp}.raw'
                    VNARawIO().saveRaw(str(path),raw)
                    self.events.put(('result',dict(df=pd.concat(points,ignore_index=True),port=s['port'],label=s['label'],span=(s['freq'][0],s['freq'][-1]),status=('Stopped — partial sweep saved: ' if self.cancel.is_set() else 'Saved ')+path.name+(f' | WARNING: {clipped} frames near ADC rails' if clipped else ''))))
                    if not s['continuous'] or self.cancel.is_set(): break
        self.launch(work)

    def calibrate(self,port):
        try: s=self.settings()
        except Exception as e: messagebox.showerror('Calibration settings',str(e),parent=self); return
        if port=='B':
            if not messagebox.askokcancel('THRU calibration','Connect a short cable from Port A to Port B.\nBoth gain configurations will be captured.',parent=self): return
            steps=[('THRU_1',5,1023),('THRU_2',6,256)]
            freq=np.array([k/1000 for k in range(5,100,5)]+[.1,.2,.4,.6,.8]+list(range(1,183)))
            navg=1
        else:
            if not messagebox.askokcancel('OSL calibration','Use the current sweep frequency grid for OPEN, SHORT and 50 Ω LOAD.\nA dialog will prompt for each standard.',parent=self): return
            steps=[('OPEN',5,1023),('SHORT',5,1023),('LOAD',5,1023)]; freq=s['freq']; navg=s['navg']
        old_dir=s['cal_dir']
        def work():
            import tempfile, shutil
            with tempfile.TemporaryDirectory(dir=self.raw_dir,prefix='.cal_') as temp:
                stage=Path(temp); files=self.cal_files(port,stage)
                # Preserve the other port's existing calibration, if present.
                for p in self.cal_files('A' if port=='B' else 'B',old_dir):
                    if p.exists(): shutil.copy2(p,stage/p.name)
                def save_step(v,i,label,gain,amp):
                    raw,clip=self.capture(v,port,freq,navg,gain,amp,label,i,len(steps),cal=True)
                    if clip: raise RuntimeError(f'{label}: {clip} frames near ADC rails; calibration not saved')
                    VNARawIO().saveRaw(str(files[i]),raw)
                if port=='B':
                    with self.session(s['device'],port) as v:
                        for i,(label,gain,amp) in enumerate(steps):
                            self.check_stop(); save_step(v,i,label,gain,amp)
                else:
                    for i,(label,gain,amp) in enumerate(steps):
                        self.check_stop()
                        # Ask on the Tk event loop, with RF off and serial closed.
                        answer=threading.Event(); reply=[]
                        self.events.put(('prompt',(label,answer,reply)))
                        while not answer.wait(.1): self.check_stop()
                        if not reply or not reply[0]: raise Stopped()
                        with self.session(s['device'],port) as v:
                            save_step(v,i,label,gain,amp)
                self.check_stop(); self.load_cal(port,stage)
                target=self.raw_dir/('cal_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
                shutil.copytree(stage,target)
                self.events.put(('cal_dir',target))
        self.launch(work)

    def open_raw(self):
        p=filedialog.askopenfilename(initialdir=self.raw_dir,filetypes=[('VNA RAW','*.raw'),('All files','*')])
        if not p: return
        cal_dir=self.cal_dir; default_gain=5 if self.gain.get().startswith('Low') else 6
        def work():
            raw=VNARawIO().loadRaw(p)
            if raw.empty or raw['port'].nunique()!=1: raise RuntimeError('Expected one nonempty port sweep')
            port=str(raw['port'].iloc[0]); gain=default_gain
            if port not in ('A','B'): raise RuntimeError('Unknown port')
            if port=='B':
                self.validate_b(raw)
                if 'A' in raw:
                    gain=int(raw['A'].iloc[0])
                elif 'label' in raw and raw['label'].iloc[0] in ('THRU_1','THRU_2'):
                    gain=5 if raw['label'].iloc[0]=='THRU_1' else 6
                else: raise RuntimeError('Port B file has no gain metadata')
                if 'M' in raw and raw['M'].nunique()!=1: raise RuntimeError('Mixed excitation RAW: split configurations before loading')
            cal,info=self.load_cal(port,cal_dir)
            if port=='B' and 'A' in raw:
                if raw.groupby('freq_MHz')['A'].nunique().max()>1: raise RuntimeError('Multiple gains at one frequency; split measurements first')
                pieces=[]
                for g,group in raw.groupby('A'):
                    d=self.process(group,port,int(g),cal,info); d['A']=int(g)
                    if 'clip_warning' in group:
                        d['clip_warning']=d['freq_MHz'].map(group.groupby('freq_MHz')['clip_warning'].any()); d.loc[d['clip_warning'],['S21','S21_mag','S21_dB','S21_phase_deg']]=np.nan
                    pieces.append(d)
                df=pd.concat(pieces,ignore_index=True).sort_values('freq_MHz')
            else: df=self.process(raw,port,gain,cal,info)
            self.events.put(('result',dict(df=df,port=port,label=Path(p).stem,status=f'Loaded {Path(p).name}')))
        self.launch(work)

    @staticmethod
    def phase_values(z):
        phase=np.angle(np.asarray(z,dtype=complex))
        good=np.flatnonzero(np.isfinite(phase) & (np.abs(z)>0))
        phase[np.abs(z)==0]=np.nan
        for inds in np.split(good,np.where(np.diff(good)>1)[0]+1):
            if len(inds): phase[inds]=np.unwrap(phase[inds])
        return np.rad2deg(phase)

    @staticmethod
    def values(df,port):
        if port=='B':
            phase=np.angle(df['S21'].to_numpy()); good=np.isfinite(phase)
            for inds in np.split(np.flatnonzero(good),np.where(np.diff(np.flatnonzero(good))>1)[0]+1):
                if len(inds): phase[inds]=np.unwrap(phase[inds])
            return [df['S21_dB'].to_numpy(),np.rad2deg(phase)]
        return [-df['ReturnLoss'].to_numpy(dtype=float),VNAApp.phase_values(df['Gamma'].to_numpy()),df['SWR'].to_numpy(dtype=float),np.real(df['Z'].to_numpy(dtype=complex)),np.imag(df['Z'].to_numpy(dtype=complex))]

    @staticmethod
    def smith_grid(ax):
        """Normalized impedance grid in the complex reflection plane (Z0=50 ohm)."""
        t=np.linspace(0,2*np.pi,361)
        ax.plot(np.cos(t),np.sin(t),color='#64748b',lw=1)
        ax.axhline(0,color='#94a3b8',lw=.7)
        for r in (.2,.5,1,2,5):
            g=(r/(1+r))+np.exp(1j*t)/(1+r)
            ax.plot(g.real,g.imag,color='#94a3b8',lw=.65,alpha=.8)
            ax.text((r-1)/(r+1),.025,str(r),fontsize=8,color='#64748b',ha='center')
        r=np.r_[0,np.geomspace(.001,1e5,600)]
        for x in (.2,.5,1,2,5):
            for sign in (-1,1):
                z=r+1j*sign*x; g=(z-1)/(z+1)
                ax.plot(g.real,g.imag,color='#94a3b8',lw=.65,alpha=.8)
        ax.set_aspect('equal',adjustable='box'); ax.set_xlim(-1.08,1.08); ax.set_ylim(-1.08,1.08)
        ax.set_title('Smith chart • 50 Ω'); ax.set_axis_off()
        ax.text(-1,-.075,'Short',ha='center',fontsize=8); ax.text(1,-.075,'Open',ha='center',fontsize=8)
        ax.text(0,-.075,'50 Ω',ha='center',fontsize=8)

    def draw_s11(self,live=False):
        r=self.result; df=r['df'].sort_values('freq_MHz'); f=df['freq_MHz'].to_numpy(dtype=float)
        vals=self.values(df,'A'); g=df['Gamma'].to_numpy(dtype=complex)
        refs=[(n,q) for n,q in self.references.items() if q['port']=='A' and q['visible']]
        view=self.s11_view.get(); math_name=self.math_trace.get(); math_ref=self.references.get(math_name)
        math_on=math_ref is not None and math_ref['port']=='A' and view!='Smith chart'
        key=('A',view,tuple(n for n,_ in refs),math_name if math_on else '',r['label'])
        rebuild=key!=self.plot_key
        if rebuild:
            self.figure.clear(); self.marker_artists=[]; self.plot_key=key; self.axes=[]; self.plot_lines=[]; self.smith_axis=None; self.smith_line=None
            self.figure.suptitle(r['label'])
            # Frequency panels share the horizontal scale; Smith has independent axes.
            panels={'All + Smith':[(0,), (1,), (2,), (3,4)],'Magnitude / Phase':[(0,),(1,)],'SWR':[(2,)],'Impedance':[(3,4)],'Smith chart':[]}[view]
            has_smith=view in ('All + Smith','Smith chart')
            nrows=len(panels)+int(math_on)
            if view=='All + Smith':
                gs=self.figure.add_gridspec(nrows,2,width_ratios=[1.25,1])
                self.smith_axis=self.figure.add_subplot(gs[:,1])
            elif view=='Smith chart': self.smith_axis=self.figure.add_subplot(111)
            else: gs=self.figure.add_gridspec(nrows,1)
            names=['S11 (dB)','S11 phase (deg)','SWR','Z (Ω)','Z (Ω)']
            for i,indices in enumerate(panels):
                ax=self.figure.add_subplot(gs[i,0],sharex=self.axes[0] if self.axes else None); self.axes.append(ax)
                ax.set_ylabel(names[indices[0]]); ax.grid(True,alpha=.35)
                if indices[0]==0: ax.axhline(0,color='red',lw=.7)
                if indices[0]==2: ax.axhline(1,color='red',lw=.7)
                for j in indices:
                    line,=ax.plot([],[],label='R' if j==3 else 'X' if j==4 else r['label']); self.plot_lines.append((j,line))
                    for name,q in refs:
                        rd=q['df'].sort_values('freq_MHz'); rv=self.values(rd,'A'); y=np.where(np.isfinite(rv[j]),rv[j],np.nan)
                        ax.plot(rd['freq_MHz'],y,ls=':' if j==4 else '--',color=q['color'],alpha=.8,label=name+(' R' if j==3 else ' X' if j==4 else ''))
                if len(indices)>1 or refs: ax.legend(loc='best',fontsize=8)
            if math_on:
                ax=self.figure.add_subplot(gs[len(panels),0],sharex=self.axes[0]); self.axes.append(ax)
                self.math_line,=ax.plot([],[],color='#8b5cf6'); ax.set_ylabel('Δ S11 (dB)'); ax.axhline(0,color='gray',lw=.7); ax.grid(True,alpha=.35)
            if self.axes: self.axes[-1].set_xlabel('Frequency (MHz)')
            if has_smith:
                self.smith_grid(self.smith_axis)
                self.smith_line,=self.smith_axis.plot([],[],color='#1f77b4',lw=1.5,label=r['label'])
                for name,q in refs:
                    rg=q['df'].sort_values('freq_MHz')['Gamma'].to_numpy(dtype=complex)
                    self.smith_axis.plot(rg.real,rg.imag,ls='--',color=q['color'],label=name)
                if refs: self.smith_axis.legend(loc='upper right',fontsize=8)
        for j,line in self.plot_lines: line.set_data(f,np.where(np.isfinite(vals[j]),vals[j],np.nan))
        if self.smith_line is not None: self.smith_line.set_data(g.real,g.imag)
        if math_on:
            rd=math_ref['df'].sort_values('freq_MHz'); ref=np.interp(f,rd['freq_MHz'],-rd['ReturnLoss'],left=np.nan,right=np.nan)
            self.math_line.set_data(f,np.where(np.isfinite(vals[0]-ref),vals[0]-ref,np.nan))
        for ax in self.axes: ax.relim(); ax.autoscale_view()
        if (rebuild or live) and self.axes and 'span' in r:
            lo,hi=r['span']; pad=max((hi-lo)*.015,.000001); self.axes[0].set_xlim(lo-pad,hi+pad)
        if self.track.get()!='Off': self.search_marker(self.track.get().lower(),redraw=False)
        self.update_markers(); self.canvas.draw_idle()

    def draw_result(self,live=False):
        if not self.result: return
        r=self.result; df=r['df'].sort_values('freq_MHz'); port=r['port']; f=df['freq_MHz'].to_numpy(); vals=self.values(df,port)
        if port=='A': return self.draw_s11(live=live)
        self.smith_axis=None; self.smith_line=None
        refs=[(n,q) for n,q in self.references.items() if q['port']==port and q['visible']]
        math_name=self.math_trace.get(); math_ref=self.references.get(math_name)
        math_on=port=='B' and math_ref is not None and math_ref['port']==port
        key=(port,tuple(n for n,_ in refs),math_name if math_on else '',r['label'])
        mapping=[0,1] if port=='B' else [0,1,2,2]
        rebuild=key!=self.plot_key or not self.axes
        if rebuild:
            self.figure.clear(); self.marker_artists=[]; self.plot_key=key
            self.axes=list(self.figure.subplots((2 if port=='B' else 3)+int(math_on),1,sharex=True,squeeze=False).ravel())
            self.plot_lines=[]
            for j,axidx in enumerate(mapping):
                line,=self.axes[axidx].plot([],[],label=(r['label'] if j==0 else ('R' if j==2 else 'X' if j==3 else '_nolegend_'))); self.plot_lines.append(line)
            labels=['S21 (dB)','Phase (deg)'] if port=='B' else ['SWR','S11 (dB)','Z (Ω)']
            for ax,label in zip(self.axes,labels): ax.set_ylabel(label)
            self.axes[0].axhline(0 if port=='B' else 1,color='red',lw=.7)
            if port=='B': self.axes[1].axhline(0,color='red',lw=.7)
            for k,(name,q) in enumerate(refs):
                rd=q['df'].sort_values('freq_MHz'); rv=self.values(rd,port)
                for j,axidx in enumerate(mapping): self.axes[axidx].plot(rd['freq_MHz'],rv[j],ls='--' if j!=3 else ':',alpha=.8,color=q['color'],label=name if j==0 else '_nolegend_')
            if math_on:
                self.math_line,=self.axes[-1].plot([],[],color='#8b5cf6'); self.axes[-1].set_ylabel('Δ S21 (dB)'); self.axes[-1].axhline(0,color='gray',lw=.7)
            self.axes[0].legend(loc='best'); self.axes[0].set_title(r['label']); self.axes[-1].set_xlabel('Frequency (MHz)')
            if port=='A': self.axes[2].legend(loc='best')
            for ax in self.axes: ax.grid(True,alpha=.35)
        for line,y in zip(self.plot_lines,vals): line.set_data(f,y)
        if math_on:
            rd=math_ref['df'].sort_values('freq_MHz'); ref=np.interp(f,rd['freq_MHz'],rd['S21_dB'],left=np.nan,right=np.nan)
            self.math_line.set_data(f,vals[0]-ref)
        if rebuild or live:
            for ax in self.axes: ax.relim(); ax.autoscale_view()
            if 'span' in r:
                lo,hi=r['span']; pad=max((hi-lo)*.015,.000001); self.axes[0].set_xlim(lo-pad,hi+pad)
        else:
            # Final update also includes final samples, preserving toolbar zoom.
            for ax in self.axes: ax.relim(); ax.autoscale_view()
        if self.track.get()!='Off': self.search_marker(self.track.get().lower(),redraw=False)
        self.update_markers(); self.canvas.draw_idle()

    def refresh_references(self):
        self.trace_list.delete(0,'end')
        for n,r in self.references.items(): self.trace_list.insert('end',('● ' if r['visible'] else '○ ')+n)
        self.math_box.configure(values=['None']+list(self.references))
        if self.math_trace.get() not in self.references: self.math_trace.set('None')
        self.plot_key=None; self.draw_result()
    def store_reference(self):
        if not self.result: return
        from tkinter import simpledialog
        name=simpledialog.askstring('Store trace','Trace name:',initialvalue=self.result['label'],parent=self)
        if not name or not name.strip() or name.strip()=='None': return
        name=name.strip()
        if name in self.references and not messagebox.askyesno('Store trace',f'Replace {name}?',parent=self): return
        palette=['#d97706','#16a34a','#dc2626','#9333ea','#0891b2','#a16207']
        self.references[name]=dict(self.result,df=self.result['df'].copy(),visible=True,color=palette[len(self.references)%len(palette)])
        self.refresh_references()
    def selected_reference(self):
        sel=self.trace_list.curselection(); return list(self.references)[sel[0]] if sel else None
    def clear_reference(self):
        name=self.selected_reference()
        if name: del self.references[name]; self.refresh_references()
    def toggle_reference(self):
        name=self.selected_reference()
        if name: self.references[name]['visible']=not self.references[name]['visible']; self.refresh_references()
    def marker_values(self,df):
        if self.result['port']=='B': return df['S21_phase_deg'].to_numpy() if self.marker_metric.get()=='Phase' else df['S21_dB'].to_numpy()
        if self.marker_metric.get()=='Magnitude': return -df['ReturnLoss'].to_numpy()
        if self.marker_metric.get()=='Phase': return self.phase_values(df['Gamma'].to_numpy())
        if self.marker_metric.get()=='R': return np.real(df['Z'].to_numpy(dtype=complex))
        if self.marker_metric.get()=='X': return np.imag(df['Z'].to_numpy(dtype=complex))
        return df['SWR'].to_numpy()
    def search_marker(self,kind,direction=0,redraw=True):
        if not self.result: return
        df=self.result['df'].sort_values('freq_MHz'); f=df['freq_MHz'].to_numpy(); y=self.marker_values(df); good=np.isfinite(y)
        if not good.any(): return
        if direction:
            if len(y)<3: return
            a,b,c=y[:-2],y[1:-1],y[2:]
            cand=np.flatnonzero(((b>=a)&(b>c))|((b>a)&(b>=c)) if kind=='peak' else ((b<=a)&(b<c))|((b<a)&(b<=c)))+1
            here=self.marker_freqs.get(self.active_marker.get(),-np.inf if direction>0 else np.inf)
            cand=cand[f[cand]>here] if direction>0 else cand[f[cand]<here]
            if not len(cand): return
            i=cand[0] if direction>0 else cand[-1]
        else: i=int(np.nanargmax(np.where(good,y,np.nan)) if kind=='peak' else np.nanargmin(np.where(good,y,np.nan)))
        self.marker_freqs[self.active_marker.get()]=float(f[i])
        if redraw: self.update_markers()
    def minimum_marker(self): self.search_marker('min')
    def click_marker(self,event):
        if not self.result or event.xdata is None or self.toolbar.mode: return
        if event.inaxes in self.axes: self.set_marker(event.xdata)
        elif self.smith_axis is not None and event.inaxes is self.smith_axis and event.ydata is not None:
            df=self.result['df']; g=df['Gamma'].to_numpy(dtype=complex)
            dist=np.abs(g-complex(event.xdata,event.ydata)); good=np.isfinite(dist)
            if good.any(): self.set_marker(float(df['freq_MHz'].iloc[np.argmin(np.where(good,dist,np.inf))]))
    def set_marker(self,f):
        self.marker_freqs[self.active_marker.get()]=float(f); self.update_markers()
    def clear_marker(self):
        self.marker_freqs.pop(self.active_marker.get(),None); self.update_markers()
    def center_marker(self):
        if self.worker is not None: return
        f=self.marker_freqs.get(self.active_marker.get())
        if f is None: return
        try:
            span=float(self.stop.get())-float(self.start.get()); lo=max(.005,min(f-span/2,182-span)); self.start.set(f'{lo:.9g}'); self.stop.set(f'{lo+span:.9g}')
        except ValueError: pass
    def update_markers(self):
        if not self.result or (not self.axes and self.smith_axis is None): return
        df=self.result['df']; fs=df['freq_MHz'].to_numpy(); rows={}; lines=[]
        for artist in self.marker_artists: artist.remove()
        self.marker_artists=[]
        for name,f in sorted(self.marker_freqs.items()):
            if f<fs.min() or f>fs.max(): continue
            from types import SimpleNamespace
            idx=int(np.argmin(abs(fs-f))); row=SimpleNamespace(**{col:df[col].iloc[idx] for col in df.columns}); row.freq_MHz=float(fs[idx]); rows[name]=row
            color={'M1':'#d97706','M2':'#16a34a','M3':'#9333ea','M4':'#0891b2'}[name]
            for ax in self.axes: self.marker_artists.append(ax.axvline(row.freq_MHz,color=color,ls='--',lw=.9))
            if self.axes: self.marker_artists.append(self.axes[0].text(row.freq_MHz,.97,name,transform=self.axes[0].get_xaxis_transform(),color=color,ha='center',va='top'))
            if self.smith_axis is not None and np.isfinite(row.Gamma):
                g=complex(row.Gamma); dot,=self.smith_axis.plot(g.real,g.imag,'o',color=color,ms=5,zorder=10)
                self.marker_artists.extend([dot,self.smith_axis.annotate(name,(g.real,g.imag),xytext=(5,5),textcoords='offset points',color=color,fontsize=9)])
            if self.result['port']=='B': lines.append(f'{name}: {row.freq_MHz:.6f} MHz | {row.S21_dB:.3f} dB | {row.S21_phase_deg:.3f}°')
            else: lines.append(f'{name}: {row.freq_MHz:.6f} MHz | S11 {-row.ReturnLoss:.3f} dB | ∠Γ {np.angle(row.Gamma,deg=True):.2f}° | SWR {row.SWR:.3f} | R {row.Z.real:.2f} Ω | X {row.Z.imag:+.2f} Ω')
        name=self.active_marker.get()
        if self.delta.get() and name!='M1' and name in rows and 'M1' in rows:
            a,b=rows[name],rows['M1']; text=f'Δ {name}−M1: {a.freq_MHz-b.freq_MHz:+.6f} MHz'
            if self.result['port']=='B': text+=f' | {a.S21_dB-b.S21_dB:+.3f} dB | {np.angle(a.S21/b.S21,deg=True) if abs(b.S21)>0 else np.nan:+.3f}°'
            else: text+=f' | ΔS11 {b.ReturnLoss-a.ReturnLoss:+.3f} dB | Δphase {np.angle(a.Gamma/b.Gamma,deg=True) if abs(b.Gamma)>0 else np.nan:+.3f}° | ΔSWR {a.SWR-b.SWR:+.3f} | ΔZ {a.Z-b.Z:.3f} Ω'
            lines.append(text)
        self.marker.set('\n'.join(lines) or 'Click a trace to place a marker'); self.canvas.draw_idle()
    def export_csv(self):
        if not self.result: return
        p=filedialog.asksaveasfilename(defaultextension='.csv',filetypes=[('CSV','*.csv')])
        if p: self.result['df'].to_csv(p,index=False)
    def save_plot(self):
        if not self.result: return
        p=filedialog.asksaveasfilename(defaultextension='.png',filetypes=[('PNG','*.png')])
        if p: self.figure.savefig(p,dpi=150)
    def close_window(self):
        if self.worker is not None:
            self.request_stop(); messagebox.showinfo('VNA2180','Stop requested. Close the window again after shutdown completes.',parent=self)
        else: self.destroy()


if __name__=='__main__':
    VNAApp().mainloop()
