#!/usr/bin/env python3
# Copyright (C) 2025-2026 Adrien Comeau
# SPDX-License-Identifier: GPL-3.0-or-later

"""VNA2180 desktop front end. Run alongside your existing vna2180 package."""
import os
import json
import queue
import threading
import time
import re
from urllib.parse import quote, unquote
from tempfile import NamedTemporaryFile
from datetime import datetime
from pathlib import Path
import tkinter as tk
from tkinter import ttk, filedialog, messagebox, simpledialog
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from vna2180 import VNARawIO, __version__
from vna2180.engine import MeasurementEngine, Stopped, build_frequency_grid
from vna2180.nec import VNANEC, NECStopped


def estimate_antenna_delay(df, max_delay_ns=1000.0):
    """Estimate one-way delay from uncompensated S11 of a resonant antenna.

    Returns diagnostic candidates; uses no NEC model, prior delay, phase offset
    or attenuation. Heuristic, not a unique reference-plane measurement.
    """
    from scipy.signal import find_peaks, peak_widths
    from scipy.optimize import minimize_scalar

    if not np.isfinite(max_delay_ns) or max_delay_ns <= 0:
        raise ValueError('Maximum search delay must be positive.')
    df = df.sort_values('freq_MHz')
    f = df['freq_MHz'].to_numpy(dtype=float)
    g = df['Gamma'].to_numpy(dtype=complex)
    if len(f) < 9 or not np.all(np.isfinite(f)) or not np.all(np.isfinite(g)):
        raise ValueError('Need at least nine valid calibrated S11 samples.')
    if 'cal_valid' in df and not np.all(df['cal_valid'].isin([True, 'True'])):
        raise ValueError('Sweep contains invalid calibration points.')
    spacing = np.diff(f)
    if f[0] <= 0 or np.any(spacing <= 0) or np.max(spacing) > 1.5*np.median(spacing):
        raise ValueError('Need a positive, strictly increasing frequency grid without large gaps.')
    p = np.abs(g)**2
    if np.any(p > 1.05**2):
        raise ValueError('Non-passive S11 samples; check calibration before estimating delay.')
    # For a pure delay, a 180-degree phase increment gives this sampling bound.
    # Antenna phase also contributes, so this is a conservative search limit,
    # not a guarantee of absence of aliases.
    alias_limit = 250.0/np.max(spacing)
    limit = min(float(max_delay_ns), 0.9*alias_limit)
    if limit <= 0:
        raise ValueError('Sweep step is too large.')

    # Significant minima in reflected power. Ignore shallow ripple; thresholds
    # are heuristic and intentionally independent of frequency or antenna type.
    prominence = max(0.025, 0.18*np.ptp(p))
    mins, _ = find_peaks(-p, prominence=prominence)
    if len(mins) < 1:
        raise ValueError('No significant SWR minimum; widen the sweep or use manual delay.')
    if len(mins) > 50:
        raise ValueError('Too many SWR extrema; use a cleaner or narrower sweep.')
    maxs = np.array([a+np.argmax(p[a:b+1]) for a,b in zip(mins[:-1], mins[1:])], dtype=int)
    # Only use the strongest intervening maximum, not small ripple maxima.
    _, _, left, right = peak_widths(-p, mins, rel_height=0.5)
    sample_index = np.arange(len(f))
    left = np.interp(left, sample_index, f)
    right = np.interp(right, sample_index, f)

    def landmark(i):
        # Quadratic sub-grid extremum; interpolate the complex measurement at
        # that frequency. No extrapolation or phase unwrapping is needed.
        x = f[i-1:i+2]-f[i]
        a,b,_ = np.polyfit(x, p[i-1:i+2], 2)
        dx = -b/(2*a) if a != 0 else 0.0
        dx = float(np.clip(dx, x[0], x[-1]))
        ff = f[i]+dx
        gg = np.interp(ff, f[i-1:i+2], g[i-1:i+2].real) + 1j*np.interp(ff, f[i-1:i+2], g[i-1:i+2].imag)
        return ff, gg

    inds = np.r_[mins,maxs]
    pairs = [landmark(i) for i in inds]
    lf = np.array([v[0] for v in pairs]); lg = np.array([v[1] for v in pairs])
    w = np.abs(lg)**2
    n = len(mins)
    if n == 1:
        # A nearly perfect match has no reliable phase, but its shoulders do.
        # Use the landmark phase only to partition the delay search.
        w = np.ones(1)
    elif np.sum(w) <= 1e-8:
        raise ValueError('Reflected signal is too weak.')
    phase = np.angle(lg)
    k = 4*np.pi*lf/1000.0

    def objective(t):
        a = phase + k*t
        e = np.r_[np.sin(a[:n])**2, 1-np.cos(a[n:])]
        return float(np.dot(w,e)/np.sum(w))

    # Resolve even the fastest landmark oscillation by >= 32 samples per
    # period of sin^2. Refine every local minimum, including search boundaries.
    step = min(0.5, 125.0/(32*f[-1]))
    size = int(np.ceil(limit/step))+1
    if size > 100001:
        raise ValueError('Delay search too large; reduce frequency range or maximum delay.')
    grid = np.linspace(0, limit, size)
    vals = np.array([objective(t) for t in grid])
    ids = list(find_peaks(-vals)[0])
    if vals[0] <= vals[1]: ids.insert(0,0)
    if vals[-1] <= vals[-2]: ids.append(size-1)
    if not ids:
        raise ValueError('No delay candidates found.')

    def validate(t):
        h = g*np.exp(1j*(4*np.pi*f*t/1000.0))
        # Im(Z) and Im(Gamma) have the same sign for real positive Z0.
        # Use a small hysteresis to suppress chatter near the real axis.
        im = h.imag
        nz = np.flatnonzero(np.abs(im) > 0.002)
        aa = nz[:-1]; bb = nz[1:]
        change = im[aa]*im[bb] < 0
        aa = aa[change]; bb = bb[change]
        fc = f[aa] - im[aa]*(f[bb]-f[aa])/(im[bb]-im[aa])
        direction = np.sign(im[bb]-im[aa])
        real = np.interp(fc,f,h.real)
        crossings = [(float(x),int(d),float(r)) for x,d,r in zip(fc,direction,real)]
        used = set(); misses = 0; distance = []
        for i in range(n):
            # Seek an upward crossing inside the half-prominence resonance
            # window (plus one frequency interval for sampling uncertainty).
            ok = [j for j,(x,d,r) in enumerate(crossings) if d>0 and
                  left[i]-np.median(spacing)<=x<=right[i]+np.median(spacing) and j not in used]
            if not ok:
                misses += 1
                continue
            j = min(ok, key=lambda j: abs(crossings[j][0]-lf[i]))
            used.add(j)
            distance.append(abs(crossings[j][0]-lf[i])/max(right[i]-left[i],np.median(spacing)))
        for i in range(n-1):
            # A high-resistance downward crossing between adjacent resonances.
            ok = [j for j,(x,d,r) in enumerate(crossings) if d<0 and r>0 and lf[i]<x<lf[i+1] and j not in used]
            if not ok:
                misses += 1
                continue
            j = min(ok, key=lambda j: abs(crossings[j][0]-lf[n+i]))
            used.add(j)
            distance.append(abs(crossings[j][0]-lf[n+i])/(lf[i+1]-lf[i]))
        extras = len(crossings)-len(used)
        error = objective(t)
        # Penalize excess rotations/crossings, but not by rejecting all
        # extra structures: real antennas can have additional modes.
        score = error + 0.03*extras + 0.02*(np.mean(distance) if distance else 1.0)
        return dict(delay_ns=float(t), objective=error, score=float(score),
                    misses=misses, extras=extras, crossings=crossings)

    if n == 1:
        # One landmark alone gives equally spaced phase aliases. Fit the
        # complex samples on both sides to a local series-resonance model.
        # R varies linearly between positive endpoints; X has positive RLC
        # slope. A is an unknown constant round-trip amplitude transmission,
        # used only as a nuisance parameter, not as a cable-loss setting.
        from scipy.optimize import least_squares
        f0 = float(lf[0])
        half = min(f0-f[0], f[-1]-f0)
        period = 250.0/f0  # 180-degree landmark ambiguity, in ns
        if limit/period > 100:
            raise ValueError('Too many single-resonance delay aliases; use a smaller search range or manual delay.')
        # Partition the entire search interval, including partial edge basins.
        seeds = [(m*np.pi-phase[0])/k[0] for m in range(
            int(np.floor(phase[0]/np.pi))-1,
            int(np.ceil((phase[0]+k[0]*limit)/np.pi))+2)]
        basins = [(max(0.,t-period/2), min(limit,t+period/2), t)
                  for t in seeds if max(0.,t-period/2)<min(limit,t+period/2)]

        def fit_window(fraction):
            idx = np.flatnonzero(np.abs(f-f0)<=half*fraction+1e-10)
            if len(idx)<13 or np.sum(f[idx]<f0)<5 or np.sum(f[idx]>f0)<5:
                raise ValueError('Single resonance needs more samples on both sides; use a wider or finer sweep.')
            if len(idx)>401:
                idx = idx[np.linspace(0,len(idx)-1,401).round().astype(int)]
            ff, gg = f[idx], g[idx]
            u = (ff-ff[0])/(ff[-1]-ff[0])
            x = ff/f0-f0/ff
            x /= np.max(np.abs(x))
            kk = 4*np.pi*ff/1000.
            scale = float(np.sqrt(np.mean(np.abs(gg)**2)))
            if scale < 0.015 or np.ptp(np.abs(gg))<0.015:
                raise ValueError('Single resonance has insufficient reflected-signal variation.')
            def residual(v):
                t, rl, rr, x0, xs, amp = v
                z = rl*(1-u)+rr*u+1j*(x0+xs*x)
                err = amp*(z-1)/(z+1)*np.exp(-1j*kk*t)-gg
                return np.r_[err.real,err.imag]
            out = []
            for j,(lo,hi,seed) in enumerate(basins):
                t = float(np.clip(seed,lo,hi))
                h = gg*np.exp(1j*kk*t)
                z = (1+h)/(1-h+1e-12)
                r = float(np.clip(z[np.argmin(abs(ff-f0))].real,0.03,20.))
                xs = float(np.clip(np.dot(x,z.imag)/np.dot(x,x),0.02,30.))
                fit = least_squares(residual, [t,r,r,0.,xs,0.9],
                         bounds=([lo,0.005,0.005,-10.,0.,0.1],
                                 [hi,30.,30.,10.,100.,1.]), max_nfev=180)
                if not fit.success or not np.all(np.isfinite(fit.x)):
                    continue
                rms = float(np.sqrt(2*np.mean(fit.fun**2)))
                c = validate(float(fit.x[0]))
                c.update(score=rms, fit_rms=rms, fit_relative=rms/scale,
                         basin=j, fit_amplitude=float(fit.x[5]))
                out.append(c)
            if not out:
                raise ValueError('Single-resonance model fit did not converge.')
            out.sort(key=lambda c:c['score'])
            return out

        candidates = fit_window(1.0)
        inner = fit_window(0.65)
        best = candidates[0]
        # Adjacent basins can converge to the same boundary; do not count
        # these numerical duplicates as independent alternatives.
        def rival(items):
            return next((c for c in items[1:] if abs(c['delay_ns']-items[0]['delay_ns'])>0.2*period),None)
        def close(items):
            other = rival(items)
            return other is not None and other['score'] <= 1.2*items[0]['score']+0.0002
        reasons = []
        if close(candidates) or close(inner):
            reasons.append('competing resonance-model fits')
        if abs(best['delay_ns']-inner[0]['delay_ns'])>min(5.,0.2*period):
            reasons.append('delay changes with fitting window')
        if best['fit_relative']>0.15 or inner[0]['fit_relative']>0.15:
            reasons.append('poor local resonance-model fit')
        if best['misses'] or inner[0]['misses']:
            reasons.append('missing upward reactance crossing')
        if best['delay_ns']>=limit-step or inner[0]['delay_ns']>=limit-step:
            reasons.append('best candidate near search limit')
        landmark_t = float(grid[np.argmin(vals)])
        return dict(delay_ns=best['delay_ns'], best=best, candidates=candidates,
                    landmark_best=validate(landmark_t), minima_MHz=lf[:n], maxima_MHz=lf[n:],
                    provisional=True, mode='single', ambiguous=bool(reasons),
                    ambiguity_reason='; '.join(reasons), inner_delay_ns=inner[0]['delay_ns'],
                    search_limit_ns=limit, alias_limit_ns=alias_limit,
                    grid_ns=grid, objective_grid=vals)

    candidates = []
    for i in ids:
        if i in (0,size-1):
            t = grid[i]
        else:
            t = minimize_scalar(objective, bounds=(grid[i-1],grid[i+1]), method='bounded',
                                options={'xatol':1e-5}).x
        candidates.append(validate(t))
    candidates.sort(key=lambda c:(c['misses'],c['score']))
    best = candidates[0]
    if best['misses']:
        raise ValueError('No candidate has all expected resonance transitions; use manual delay.')
    if best['objective'] > 0.10:
        raise ValueError('Landmark phases do not fit a plausible resonant antenna; use manual delay.')
    if best['delay_ns'] >= limit-step:
        raise ValueError('Best candidate near search limit; use a finer sweep or manual delay.')
    competing = [c for c in candidates[1:] if c['misses']==0 and c['score'] <= best['score']+0.025]
    provisional = bool(best['extras'] or competing or best['objective'] > 0.025 or
                       np.any(np.abs(lg[:n]) < 0.03))
    return dict(delay_ns=best['delay_ns'], best=best, candidates=candidates,
                landmark_best=min(candidates,key=lambda c:c['objective']),
                minima_MHz=lf[:n], maxima_MHz=lf[n:], provisional=provisional,
                search_limit_ns=limit, alias_limit_ns=alias_limit,
                grid_ns=grid, objective_grid=vals)



# Workspace files are JSON, not pickle: loading a workspace cannot execute code.
# Tag complex and nonfinite samples explicitly to preserve calibrated data.
def _workspace_encode(value):
    if isinstance(value, pd.DataFrame):
        return {'$type': 'dataframe', 'columns': list(value.columns),
                'dtypes': [str(d) for d in value.dtypes],
                'data': [_workspace_encode(value[c].tolist()) for c in value.columns]}
    if isinstance(value, np.ndarray):
        return _workspace_encode(value.tolist())
    if isinstance(value, np.generic):
        return _workspace_encode(value.item())
    if isinstance(value, complex):
        return {'$type': 'complex', 'real': _workspace_encode(value.real),
                'imag': _workspace_encode(value.imag)}
    if isinstance(value, float) and not np.isfinite(value):
        return {'$type': 'float', 'value': str(value)}
    if isinstance(value, (datetime, pd.Timestamp)):
        return {'$type': 'datetime', 'value': value.isoformat()}
    if value is pd.NA or value is pd.NaT:
        return {'$type': 'missing'}
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {k: _workspace_encode(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_workspace_encode(v) for v in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise TypeError(f'Unsupported workspace value: {type(value).__name__}')


def _workspace_decode(obj):
    kind = obj.get('$type')
    if kind == 'complex':
        return complex(obj['real'], obj['imag'])
    if kind == 'float':
        return float(obj['value'])
    if kind == 'datetime':
        return pd.Timestamp(obj['value'])
    if kind == 'missing':
        return pd.NA
    if kind == 'dataframe':
        return pd.DataFrame({c: pd.Series(v, dtype=d) for c, d, v in
                             zip(obj['columns'], obj['dtypes'], obj['data'])})
    return obj


def _write_workspace_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = None
    try:
        with NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent,
                                prefix='.workspace-', suffix='.tmp', delete=False) as f:
            tmp = Path(f.name)
            json.dump(_workspace_encode(value), f, ensure_ascii=False, allow_nan=False,
                      separators=(',', ':'))
            f.flush()
            os.fsync(f.fileno())
        tmp.replace(path)
    finally:
        if tmp is not None and tmp.exists():
            tmp.unlink()

class VNAApp(tk.Tk, MeasurementEngine):
    S11_DESIGN_COLOR = "#1f77b4"
    S11_OPTIMIZED_COLOR = "#ff7f0e"
    S11_MEASURED_COLOR = "#2ca02c"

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
        self.port_extension_enabled = tk.BooleanVar(value=False)
        self.port_extension_ns = tk.StringVar(value='0.0')
        self._port_extension_delay_ns = 0.0
        self.port_extension_phase_deg = tk.StringVar(value='0.0')
        self._port_extension_phase_deg = 0.0
        self.port_extension_loss_enabled = tk.BooleanVar(value=False)
        self.port_extension_loss_db = tk.StringVar(value='0.0')
        self._port_extension_loss_db = 0.0
        self.cable_vf = tk.StringVar(value='0.66')
        self.cable_db_per_100ft = tk.StringVar(value='0.55')
        self.cable_loss_from_specs = tk.BooleanVar(value=False)
        self._cable_vf = 0.66
        self._cable_db_per_100ft = 0.55
        self.cable_spec_status = tk.StringVar(value='')
        self.port_extension_loss_status = tk.StringVar(value='')
        self.port_extension_auto = tk.BooleanVar(value=False)
        self.port_extension_status = tk.StringVar(value='Auto delay uses SWR extrema and resonance crossings.')
        self._delay_diagnostics = None
        self._delay_diagnostics_result = None
        self._result_is_live = False
        self.swr_threshold = tk.StringVar(value='2.0')
        self._swr_threshold = 2.0
        self.band_analysis_status = tk.StringVar(value='')
        self.band_analysis_rows = []
        self._band_analysis_live = False
        self._optimizer_running = False
        self.marker_artists = []
        self.raw_dir = Path('raw').resolve()
        self.raw_dir.mkdir(exist_ok=True)
        self.cal_dir = self.raw_dir
        self.mode = tk.StringVar(value='S21 - Transmission (B)')
        self.port = tk.StringVar(value='/dev/vna2180')
        self.start = tk.StringVar(value='3.0')
        self.stop = tk.StringVar(value='30.0')
        self.step = tk.StringVar(value='0.05')
        self.avg = tk.StringVar(value='1')
        self.gain = tk.StringVar(value='Low (05)')
        self.amp = tk.StringVar(value='1023')
        self.label = tk.StringVar(value='DUT')
        self.status = tk.StringVar(value='Ready - device opens only during acquisition')
        self.cal_status = tk.StringVar()
        self.point_status = tk.StringVar(value='')
        self.marker = tk.StringVar(value='Click a trace to place a marker')

        self.settings_file = (
            Path(os.environ.get('XDG_CONFIG_HOME') or Path.home() / '.config')
            / 'vna2180'
            / 'settings.json'
        )

        self.workspace_dir = self.settings_file.parent / 'dut_workspaces'
        self._workspace_defaults = {k: v.get() for k, v in self.persistent_variables().items()
                                    if k not in ('port', 'label')}
        self._workspace_default_cal = self.cal_dir
        self._active_dut = 'DUT'
        self._workspace_blocked = set()
        self._delay_windows = []
        self.antenna_project = None
        self.nec_model = None
        self._last_antenna_project = ""
        self._last_nec_model = ""
        self.stage = 'Design'
        self.project_states = {}
        self.project_document = {}
        self.nec_performance = {}
        self.as_built = {}
        self._nec_active_sweep = None
        self._nec_context = ''
        self._nec_started = None
        self.model_edits = {}
        self.optimizer_settings = {}
        self.opt_rows = {}
        self._opt_model_name = None
        self._global_raw_dir = self.raw_dir
        self.load_settings()
        self._active_dut = self.label.get().strip() or 'DUT'
        self.label.set(self._active_dut)
        self.apply_port_extension(redraw=False)
        self.apply_swr_threshold(redraw=False)

        self.build()
        startup_mode = self.mode.get()
        self.bind('<Left>', lambda event: self.marker_key(event, -1))
        self.bind('<Right>', lambda event: self.marker_key(event, 1))
        self.refresh_cal()
        self.refresh_dut_selector()
        if startup_mode.startswith('S11'):
            if not (self._last_antenna_project and self.load_antenna_project(self._last_antenna_project, quiet=True)):
                self.restore_dut_workspace('', {}, project=True)
        else:
            self.restore_startup_workspace()
        self.update_mode_layout()
        self.protocol('WM_DELETE_WINDOW', self.close_window)
        self._poll_after_id = self.after(80, self.poll)

    def persistent_variables(self):
        return {
            'port': self.port,
            'mode': self.mode,
            'start': self.start,
            'stop': self.stop,
            'step': self.step,
            'avg': self.avg,
            'gain': self.gain,
            'amp': self.amp,
            'label': self.label,
            'continuous': self.continuous,
            's11_view': self.s11_view,
            'port_extension_enabled': self.port_extension_enabled,
            'port_extension_ns': self.port_extension_ns,
            'port_extension_phase_deg': self.port_extension_phase_deg,
            'port_extension_loss_enabled': self.port_extension_loss_enabled,
            'port_extension_loss_db': self.port_extension_loss_db,
            'cable_vf': self.cable_vf,
            'cable_db_per_100ft': self.cable_db_per_100ft,
            'cable_loss_from_specs': self.cable_loss_from_specs,
            'port_extension_auto': self.port_extension_auto,
            'swr_threshold': self.swr_threshold,
            'active_marker': self.active_marker,
            'marker_metric': self.marker_metric,
            'track': self.track,
            'delta': self.delta,
        }

    def load_settings(self):
        try:
            with self.settings_file.open('r', encoding='utf-8') as f:
                settings = json.load(f)

            if not isinstance(settings, dict):
                raise ValueError('Invalid settings format')

        except FileNotFoundError:
            return

        except (OSError, ValueError) as e:
            print(f'Unable to load application settings: {e}')
            return

        choices = {
            'mode': ['S21 - Transmission (B)', 'S11 - Reflection (A)'],
            'gain': ['Low (05)', 'High (06)', 'Auto'],
            's11_view': ['All + Smith', 'Magnitude / Phase',
                         'SWR', 'Impedance', 'Smith chart'],
            'active_marker': ['M1', 'M2', 'M3', 'M4'],
            'marker_metric': ['Primary', 'Magnitude', 'Phase',
                              'SWR', 'R', 'X'],
            'track': ['Off', 'Peak', 'Min'],
        }

        for name, variable in self.persistent_variables().items():
            if name not in settings:
                continue

            value = settings[name]

            if name == 'mode' and isinstance(value, str):
                value = value.replace('\u2014', '-')

            if type(value) is not type(variable.get()):
                continue

            if name in choices and value not in choices[name]:
                continue

            variable.set(value)

        self._last_antenna_project = settings.get('antenna_project', '')
        self._last_nec_model = settings.get('nec_model', '')
        cal_dir = settings.get('cal_dir')

        if isinstance(cal_dir, str) and cal_dir:
            self.cal_dir = Path(cal_dir)

        geometry = settings.get('window_geometry')
        if isinstance(geometry, str) and re.fullmatch(r'\d+x\d+[+-]\d+[+-]\d+', geometry):
            try: self.geometry(geometry)
            except tk.TclError: pass
        print(f'Application settings loaded: {self.settings_file}')

    def save_settings(self):
        settings = {
            name: variable.get()
            for name, variable in self.persistent_variables().items()
        }

        settings['antenna_project'] = str(self.antenna_project or '')
        settings['nec_model'] = self.nec_model.necFile.name if self.nec_model else self._last_nec_model
        settings['label'] = self._active_dut
        settings['antenna_project'] = str(self.antenna_project or self._last_antenna_project or '')
        settings['cal_dir'] = str(self.cal_dir)
        settings['window_geometry'] = self.geometry()
        settings['port_extension_ns'] = str(self._port_extension_delay_ns)
        settings['port_extension_phase_deg'] = str(self._port_extension_phase_deg)
        settings['port_extension_loss_db'] = str(self._port_extension_loss_db)
        settings['cable_vf'] = str(self._cable_vf)
        settings['cable_db_per_100ft'] = str(self._cable_db_per_100ft)
        settings['swr_threshold'] = str(self._swr_threshold)

        try:
            self.settings_file.parent.mkdir(parents=True, exist_ok=True)

            temp_file = self.settings_file.with_suffix('.tmp')

            with temp_file.open('w', encoding='utf-8') as f:
                json.dump(settings, f, indent=4, ensure_ascii=False)

            temp_file.replace(self.settings_file)

            print(f'Application settings saved: {self.settings_file}')
            return True

        except OSError as e:
            print(f'Unable to save application settings: {e}')
            return False
  
    def dut_path(self, key):
        # Encode separators and other special characters; never use a user
        # label directly as a filesystem path. The prefix also protects '.'/'..'.
        if not key or len(key.encode('utf-8')) > 70:
            raise ValueError('DUT key must contain 1-70 UTF-8 bytes.')
        return self.workspace_dir / ('dut-' + quote(key, safe='') + '.json')

    def refresh_dut_selector(self):
        keys = {unquote(p.name[4:-5]) for p in self.workspace_dir.glob('dut-*.json')}
        keys.add(self._active_dut)
        self.dut_selector.configure(values=sorted(keys, key=str.casefold))
        self.label.set(self._active_dut)

    def workspace_snapshot(self):
        settings = {k: v.get() for k, v in self.persistent_variables().items()
                    if k not in ('port', 'label')}
        # Preserve applied values, not any unfinished text in an entry.
        settings.update(port_extension_ns=str(self._port_extension_delay_ns),
                        port_extension_phase_deg=str(self._port_extension_phase_deg),
                        port_extension_loss_db=str(self._port_extension_loss_db),
                        cable_vf=str(self._cable_vf),
                        cable_db_per_100ft=str(self._cable_db_per_100ft),
                        swr_threshold=str(self._swr_threshold), cal_dir=str(self.cal_dir))
        result = self.result
        if result is not None and self._result_is_live:
            result = dict(result, status='Stopped - partial trace snapshot: ' + result['status'])
        axes = self.axes + ([self.smith_axis] if self.smith_axis is not None else [])
        return dict(schema=1, dut=self._active_dut, saved_at=datetime.now().isoformat(),
                    settings=settings, result=result, references=self.references,
                    marker_freqs=self.marker_freqs, math_trace=self.math_trace.get(),
                    selected_reference=self.selected_reference(),
                    delay_diagnostics=(self._delay_diagnostics if self._delay_diagnostics_result is self.result
                                       and not self._result_is_live else None),
                    delay_status=self.port_extension_status.get(),
                    axis_limits=[dict(x=ax.get_xlim(), y=ax.get_ylim(),
                                      auto_x=ax.get_autoscalex_on(), auto_y=ax.get_autoscaley_on()) for ax in axes])

    def save_dut_workspace(self, notify=False):
        if self.worker is not None:
            return False
        try:
            if self._active_dut in self._workspace_blocked:
                raise ValueError('Existing workspace could not be read; it will not be overwritten.')
            path = self.dut_path(self._active_dut)
            if path.exists():
                old = self.read_dut_workspace(self._active_dut)
                traces = [old.get('result'), *old.get('references', {}).values()]
                if (str(old.get('settings', {}).get('mode', '')).startswith('S11')
                        or any(t and t.get('port')=='A' for t in traces)):
                    # Earlier releases allowed S11 under DUT. Retain the original
                    # data before converting the workspace to S21-only operation.
                    backup = path.with_name(path.name+'.pre-antenna-project.bak')
                    if not backup.exists():
                        with backup.open('xb') as out:
                            out.write(path.read_bytes())
            _write_workspace_json(path, self.workspace_snapshot())
            if notify:
                self.status.set(f'DUT workspace saved: {self._active_dut}')
            return True
        except Exception as e:
            messagebox.showerror('Save DUT workspace', str(e), parent=self)
            return False

    def read_dut_workspace(self, key):
        with self.dut_path(key).open('r', encoding='utf-8') as f:
            state = json.load(f, object_hook=_workspace_decode)
        if not isinstance(state, dict) or state.get('schema') != 1 or state.get('dut') != key:
            raise ValueError('Invalid or unsupported DUT workspace.')
        return self.validate_workspace_state(state)

    @staticmethod
    def validate_workspace_state(state):
        if not isinstance(state,dict) or not isinstance(state.get('settings'), dict) or not isinstance(state.get('references'), dict):
            raise ValueError('Invalid workspace settings or references.')
        for trace in [state.get('result'), *state['references'].values()]:
            if trace is None:
                continue
            if not isinstance(trace, dict) or trace.get('port') not in ('A', 'B'):
                raise ValueError('Invalid saved trace.')
            df = trace.get('df')
            required = {'freq_MHz', 'Gamma', 'Z', 'ReturnLoss', 'SWR'} if trace['port']=='A' else {'freq_MHz', 'S21', 'S21_dB', 'S21_phase_deg'}
            if not isinstance(df, pd.DataFrame) or df.empty or not required.issubset(df.columns):
                raise ValueError('Saved trace data are incomplete.')
            trace['ham_bands'] = tuple(tuple(b) for b in trace.get('ham_bands', ()))
            if 'span' in trace:
                trace['span'] = tuple(trace['span'])
        return state

    def restore_dut_workspace(self, key, state, project=False):
        # Clear outgoing state before changing Tk variables (marker callbacks
        # can fire synchronously). No worker or hardware operation is started.
        for win in self._delay_windows:
            if win.winfo_exists(): win.destroy()
        self._delay_windows = []
        self.result = None
        self.references = {}
        self.marker_freqs = {}
        self._result_is_live = False
        self._delay_diagnostics = self._delay_diagnostics_result = None
        self.plot_key = None
        self.figure.clear()
        self.axes = []; self.plot_lines = []; self.marker_artists = []
        self.smith_axis = self.smith_line = None
        self.toolbar.update()  # discard outgoing navigation history
        settings = state.get('settings', {})
        for name, value in self._workspace_defaults.items():
            variable = self.persistent_variables()[name]
            saved = settings.get(name, value)
            variable.set(saved if type(saved) is type(value) else value)
        self.mode.set('S11 - Reflection (A)' if project else 'S21 - Transmission (B)')
        if project:
            self.s11_view.set('All + Smith')
        # New antenna workspaces start inside their own project, not in the
        # global DUT calibration directory. Preserve explicitly saved profiles.
        default_cal = (self.antenna_project / 'calibration'
                       if project and self.antenna_project else self._workspace_default_cal)
        self.cal_dir = Path(settings.get('cal_dir') or default_cal)
        if project and self.antenna_project and self.stage == 'Measure':
            self.cal_dir = self.find_antenna_calibration(self.cal_dir)
        # Validation fallbacks must be DUT-local, not outgoing DUT values.
        self._port_extension_delay_ns = self._port_extension_phase_deg = self._port_extension_loss_db = 0.0
        self._cable_vf = 0.66
        self._cable_db_per_100ft = 0.55
        self._swr_threshold = 2.0
        self.apply_port_extension(redraw=False)
        self.apply_swr_threshold(redraw=False)
        if project:
            self.label.set(key or 'Antenna')
        else:
            self._active_dut = key
            self.refresh_dut_selector()
        self.refresh_cal()
        self.result = state.get('result')
        expected_port = 'A' if project else 'B'
        if self.result and self.result.get('port') != expected_port:
            self.result = None
        self.references = {n:r for n,r in state.get('references', {}).items() if r.get('port') == expected_port}
        if project and self.stage == 'Optimize' and self.result and self.result.get('optimization'):
            self.clean_optimizer_references()
        self.marker_freqs = {k: float(v) for k,v in state.get('marker_freqs', {}).items()
                             if k in ('M1','M2','M3','M4') and np.isfinite(v)}
        self.math_trace.set(state.get('math_trace', 'None'))
        self._delay_diagnostics = state.get('delay_diagnostics')
        self._delay_diagnostics_result = self.result if self._delay_diagnostics is not None else None
        self.port_extension_status.set(state.get('delay_status', 'Auto delay uses SWR extrema and resonance crossings.'))
        self.port_extension_loss_status.set('')
        self.marker.set('Click a trace to place a marker')
        self.point_status.set('')
        self.progress['value'] = 0
        self._band_analysis_live = False
        tracking = self.track.get()
        self.track.set('Off')  # restore exact saved marker positions
        try:
            self.refresh_references()  # rebuild traces using the restored port extension
            if self.result is None:
                if project:
                    self.draw_empty_s11()
                else:
                    self.figure.text(.5,.5,'Connect the VNA or open a saved RAW sweep',
                                     ha='center',va='center',fontsize=14,color='#64748b')
            else:
                axes = self.axes + ([self.smith_axis] if self.smith_axis is not None else [])
                limits = state.get('axis_limits', [])
                if len(axes) == len(limits):
                    for ax, lim in zip(axes, limits):
                        ax.set_xlim(lim['x'], auto=lim.get('auto_x', False))
                        if not (project and self.apply_s11_fixed_ylim(ax)):
                            ax.set_ylim(lim['y'], auto=lim.get('auto_y', False))
            selected = state.get('selected_reference')
            if selected in self.references:
                self.trace_list.selection_set(list(self.references).index(selected))
            self.refresh_band_analysis()
        finally:
            self.track.set(tracking)
        self.toolbar.update()
        self.toolbar.push_current()
        self.canvas.draw_idle()
        self.status.set(f'{"Antenna project" if project else "DUT"}: {key} - ' + (self.result['status'] if self.result else 'Ready, no saved trace'))

    def restore_startup_workspace(self):
        try:
            path = self.dut_path(self._active_dut)
            if path.exists():
                self.restore_dut_workspace(self._active_dut, self.read_dut_workspace(self._active_dut))
        except Exception as e:
            self._workspace_blocked.add(self._active_dut)
            messagebox.showerror('Restore DUT workspace',
                f'{e}\nExisting workspace is protected from overwrite. Select or create another DUT.', parent=self)

    def switch_dut(self, key):
        key = key.strip()
        if self.worker is not None or key == self._active_dut:
            self.label.set(self._active_dut)
            return
        try:
            path = self.dut_path(key)
            state = self.read_dut_workspace(key) if path.exists() else {}
        except Exception as e:
            self.label.set(self._active_dut)
            messagebox.showerror('Load DUT workspace', str(e), parent=self)
            return
        if self._active_dut not in self._workspace_blocked and not self.save_dut_workspace():
            self.label.set(self._active_dut)
            return
        outgoing = self._active_dut
        previous = self.workspace_snapshot()
        try:
            self.restore_dut_workspace(key, state)
        except Exception as e:
            self.restore_dut_workspace(outgoing, previous)
            messagebox.showerror('Load DUT workspace', str(e), parent=self)
            return
        if not self.save_settings():
            messagebox.showwarning('DUT workspace', 'DUT switched, but global settings could not be saved.', parent=self)

    def new_dut(self):
        if self.worker is not None: return
        from tkinter import simpledialog
        key = simpledialog.askstring('New DUT', 'Unique DUT key:', parent=self)
        if key and key.strip():
            self.switch_dut(key)

    def reload_dut(self):
        if self.worker is not None: return
        try:
            state = self.read_dut_workspace(self._active_dut)
        except Exception as e:
            messagebox.showerror('Reload DUT workspace', str(e), parent=self)
            return
        if not messagebox.askyesno('Reload DUT workspace', 'Discard changes since the last workspace save?', parent=self):
            return
        previous = self.workspace_snapshot()
        try:
            self.restore_dut_workspace(self._active_dut, state)
            self._workspace_blocked.discard(self._active_dut)
        except Exception as e:
            self.restore_dut_workspace(self._active_dut, previous)
            messagebox.showerror('Reload DUT workspace', str(e), parent=self)

    def save_current_dut(self):
        if self.save_dut_workspace(notify=True) and not self.save_settings():
            messagebox.showwarning('Save DUT workspace', 'Workspace saved, but global settings could not be saved.', parent=self)

    def build(self):
        style = ttk.Style(self)
        style.configure('Heading.TLabel', font=('TkDefaultFont', 11, 'bold'))
        style.configure('Run.TButton', font=('TkDefaultFont', 11, 'bold'))
        header = ttk.Frame(self, padding=(14, 10)); header.pack(fill='x')
        ttk.Label(header, text='VNA2180', font=('TkDefaultFont', 20, 'bold')).pack(side='left')
        ttk.Label(header, text=f'   VECTOR NETWORK ANALYZER  /  V{__version__}').pack(side='left')
        self.mode_choice = tk.StringVar(value=self.mode.get()[:3])
        mode_bar = ttk.Frame(header); mode_bar.pack(side='left', padx=20)
        self.navigation = []
        for name in ('S11', 'S21'):
            w = ttk.Radiobutton(mode_bar, text=name, value=name, variable=self.mode_choice,
                                command=self.change_mode)
            w.pack(side='left', padx=4); self.navigation.append(w)
        workspace = ttk.Frame(self, padding=(14, 4)); workspace.pack(fill='x')
        self.dut_bar = ttk.Frame(workspace)
        ttk.Label(self.dut_bar, text='DUT').pack(side='left', padx=(0, 8))
        self.dut_selector = ttk.Combobox(self.dut_bar, textvariable=self.label, state='readonly', width=30)
        self.dut_selector.pack(side='left', padx=3); self.navigation.append(self.dut_selector)
        self.dut_selector.bind('<<ComboboxSelected>>', lambda _: self.switch_dut(self.label.get()))
        self.project_bar = ttk.Frame(workspace)
        self.project_name = tk.StringVar(value='No antenna project open')
        ttk.Label(self.project_bar, text='Antenna Project').pack(side='left', padx=(0, 8))
        ttk.Label(self.project_bar, textvariable=self.project_name, width=38).pack(side='left')
        for bar, actions in ((self.dut_bar, [('New', self.new_dut), ('Select', self.select_dut_dialog), ('Save', self.save_current_dut), ('Reload', self.reload_dut)]),
                             (self.project_bar, [('New', self.new_antenna_project), ('Select', self.open_antenna_project), ('Save', self.save_antenna_project), ('Reload', self.reload_antenna_project)])):
            for name, command in actions:
                w=ttk.Button(bar, text=name, command=command); w.pack(side='left', padx=3); self.navigation.append(w)
        self.stage_bar = ttk.Frame(self, padding=(14, 4))
        self.stage_choice = tk.StringVar(value=self.stage)
        for name in ('Design', 'Optimize', 'Build', 'Measure', 'Compare', 'Tune'):
            w=ttk.Radiobutton(self.stage_bar, text=name, value=name, variable=self.stage_choice,
                              command=self.change_stage, style='Toolbutton')
            w.pack(side='left', fill='x', expand=True, padx=3); self.navigation.append(w)
        self.header = header
        self.stop_button = ttk.Button(header, text='Stop', command=self.request_stop, state='disabled')
        self.stop_button.pack(side='right', padx=(6,0))
        self.controls = list(self.navigation)
        self.run_button = ttk.Button(header, text='Sweep', command=self.run_sweep, style='Run.TButton')
        self.run_button.pack(side='right'); self.controls.append(self.run_button)
        self.repeat=ttk.Checkbutton(header,text='Continuous',variable=self.continuous); self.repeat.pack(side='right',padx=8); self.controls.append(self.repeat)
        body = ttk.Panedwindow(self, orient='horizontal'); body.pack(fill='both', expand=True, padx=12, pady=(0,6))
        self.body = body
        sidebar = ttk.Frame(body, width=315); right = ttk.Frame(body, padding=5)
        body.add(sidebar, weight=0); body.add(right, weight=1)
        sc = tk.Canvas(sidebar, width=285, highlightthickness=0)
        sb = ttk.Scrollbar(sidebar, orient='vertical', command=sc.yview)
        sc.configure(yscrollcommand=sb.set); sb.pack(side='right',fill='y'); sc.pack(side='left',fill='both',expand=True)
        left = ttk.Frame(sc,padding=8); win=sc.create_window((0,0),window=left,anchor='nw')
        left.bind('<Configure>',lambda e:sc.configure(scrollregion=sc.bbox('all')))
        sc.bind('<Configure>',lambda e:sc.itemconfigure(win,width=e.width))
        self.left = left
        self.measure_groups = []
        self.common_groups = []
        def group(title):
            f = ttk.LabelFrame(left, text=title, padding=9); f.pack(fill='x', pady=(0,8)); self.measure_groups.append(f); return f
        def entry(parent, text, variable):
            r = ttk.Frame(parent); r.pack(fill='x', pady=3)
            ttk.Label(r, text=text, width=15).pack(side='left')
            e = ttk.Entry(r, textvariable=variable, width=15); e.pack(side='right', fill='x', expand=True); self.controls.append(e)
            return e
        def button(parent, text, command):
            b = ttk.Button(parent, text=text, command=command); b.pack(fill='x', pady=2); self.controls.append(b); return b
        f = group('Instrument')
        entry(f, 'Serial device', self.port)
        f = group('Sweep settings')
        for text, var in [('Start (MHz)',self.start),('Stop (MHz)',self.stop),('Step (MHz)',self.step),('Averages',self.avg)]: entry(f,text,var)
        r = ttk.Frame(f); r.pack(fill='x', pady=3); ttk.Label(r,text='B receiver gain').pack(side='left')
        c = ttk.Combobox(r, textvariable=self.gain, values=['Low (05)','High (06)','Auto'], state='readonly', width=11); c.pack(side='right'); self.controls.append(c)
        entry(f,'B DDS (1-1023)',self.amp)
        self.extension_group = f = group('Port A - Port extension')
        self.measure_groups.remove(f)  # Compare-only controls
        c = ttk.Checkbutton(
            f, text='Enable port extension',
            variable=self.port_extension_enabled,
            command=self.apply_port_extension
        )
        c.pack(anchor='w', pady=3)
        self.controls.append(c)
        entry(f, '1-way delay (ns)', self.port_extension_ns)
        entry(f, 'Phase offset (deg)', self.port_extension_phase_deg)
        c = ttk.Checkbutton(f, text='Remove cable loss',
                            variable=self.port_extension_loss_enabled,
                            command=self.apply_port_extension)
        c.pack(anchor='w', pady=3)
        self.controls.append(c)
        self.cable_loss_entry = entry(f, 'Loss @10MHz (dB)', self.port_extension_loss_db)
        ttk.Separator(f).pack(fill='x', pady=4)
        ttk.Label(f, text='Cable specs (RG-213/U defaults)', wraplength=245).pack(anchor='w')
        entry(f, 'VF', self.cable_vf)
        entry(f, 'dB/100ft @10M', self.cable_db_per_100ft)
        c = ttk.Checkbutton(f, text='Loss from cable specs',
                            variable=self.cable_loss_from_specs,
                            command=self.apply_port_extension)
        c.pack(anchor='w', pady=3); self.controls.append(c)
        ttk.Label(f, textvariable=self.cable_spec_status,
                  wraplength=245, justify='left').pack(anchor='w')
        self.update_cable_loss_entry()
        button(f, 'Apply port extension', self.apply_manual_delay)
        ttk.Label(f, textvariable=self.port_extension_loss_status,
                  wraplength=245, justify='left', foreground='#a15c00').pack(anchor='w')
        button(f, 'Auto delay', self.auto_port_extension)
        button(f, 'Delay details...', self.show_delay_details)
        # Auto delay is an explicit action in Compare, never part of acquisition.
        ttk.Label(f, textvariable=self.port_extension_status,
                  wraplength=245, justify='left').pack(anchor='w', pady=(3, 0))
        f = group('Calibration')
        ttk.Label(f,textvariable=self.cal_status,wraplength=245,justify='left').pack(anchor='w',pady=(0,4))
        button(f,'Select calibration folder...',self.select_cal)
        self.cal_a = button(f,'Calibrate Port A - OSL',lambda:self.calibrate('A'))
        self.cal_b = button(f,'Calibrate Port B - THRU',lambda:self.calibrate('B'))
        f = group('Measurement files')
        button(f,'Open RAW sweep...',self.open_raw)
        self.measure_file_group = f
        f = group('Export'); self.common_groups.append(f); self.measure_groups.remove(f)
        button(f,'Export CSV...',self.export_csv)
        button(f,'Save plot...',self.save_plot)
        self.trace_memory_group = f = group('Trace memory'); self.common_groups.append(f); self.measure_groups.remove(f)
        button(f,'Store named trace...',self.store_reference)
        button(f,'Clear selected trace',self.clear_reference)
        self.trace_list = tk.Listbox(f,height=4,exportselection=False)
        self.trace_list.pack(fill='x',pady=3)
        ttk.Button(f,text='Show / hide selected',command=self.toggle_reference).pack(fill='x')
        ttk.Label(f,text='Trace math (current - reference)').pack(anchor='w')
        self.math_box=ttk.Combobox(f,textvariable=self.math_trace,values=['None'],state='readonly'); self.math_box.pack(fill='x')
        self.math_box.bind('<<ComboboxSelected>>',lambda _:self.draw_result())
        f = group('Markers'); self.common_groups.append(f); self.measure_groups.remove(f)
        r=ttk.Frame(f); r.pack(fill='x')
        ttk.Combobox(r,textvariable=self.active_marker,values=['M1','M2','M3','M4'],state='readonly',width=5).pack(side='left')
        self.active_marker.trace_add('write',lambda *_:self.update_markers())
        ttk.Checkbutton(r,text='Delta to M1',variable=self.delta,command=self.update_markers).pack(side='right')
        r=ttk.Frame(f); r.pack(fill='x',pady=2)
        ttk.Label(r,text='Search').pack(side='left')
        ttk.Combobox(r,textvariable=self.marker_metric,values=['Primary','Magnitude','Phase','SWR','R','X'],state='readonly',width=12).pack(side='right')
        for entries in [[('Peak',lambda:self.search_marker('peak')),('Min',lambda:self.search_marker('min'))], [('< Peak',lambda:self.search_marker('peak',-1)),('Peak >',lambda:self.search_marker('peak',1))], [('< Min',lambda:self.search_marker('min',-1)),('Min >',lambda:self.search_marker('min',1))], [('Centre sweep',self.center_marker),('Clear marker',self.clear_marker)]]:
            r=ttk.Frame(f); r.pack(fill='x',pady=2)
            for text,command in entries: ttk.Button(r,text=text,command=command).pack(side='left',fill='x',expand=True,padx=1)
        r=ttk.Frame(f); r.pack(fill='x',pady=2)
        ttk.Label(r,text='Track active marker').pack(side='left')
        ttk.Combobox(r,textvariable=self.track,values=['Off','Peak','Min'],state='readonly',width=7).pack(side='right')
        self.figure = Figure(figsize=(9,6),dpi=100,layout='constrained')
        self.canvas = FigureCanvasTkAgg(self.figure, master=right)
        self.toolbar = NavigationToolbar2Tk(self.canvas,right,pack_toolbar=False); self.toolbar.update(); self.toolbar.pack(fill='x',side='top')
        self.build_band_analysis(right)
        self.canvas.get_tk_widget().pack(fill='both',expand=True)
        self.canvas.mpl_connect('button_press_event', self.click_marker)
        self.figure.text(.5,.5,'Connect the VNA or open a saved RAW sweep',ha='center',va='center',fontsize=14,color='#64748b')
        self.canvas.draw()
        ttk.Label(right,textvariable=self.marker,anchor='w',padding=5,wraplength=1050,justify='left').pack(fill='x')
        self.build_nec_page()
        self.build_optimizer_page()
        self.build_other_stages()
        foot = ttk.Frame(self,padding=(14,4)); foot.pack(fill='x')
        ttk.Label(foot,textvariable=self.status).pack(anchor='w')
        ttk.Label(foot,textvariable=self.point_status).pack(side='right')
        self.progress = ttk.Progressbar(foot,maximum=100); self.progress.pack(fill='x',expand=True,pady=5)

    def build_nec_page(self):
        panel = self.design_panel = ttk.LabelFrame(self.left, text='Design - NEC model', padding=8)
        self.nec_model_name = tk.StringVar()
        self.nec_selector = ttk.Combobox(panel, textvariable=self.nec_model_name, state='readonly',
                                        postcommand=self.refresh_nec_selector)
        self.nec_selector.pack(fill='x', pady=4)
        self.controls.append(self.nec_selector)
        self.nec_selector.bind('<<ComboboxSelected>>', self.select_nec_model)
        w = ttk.Button(panel, text='Import NEC model...', command=self.import_nec_model)
        w.pack(fill='x'); self.controls.append(w)
        self.design_geometry_button = ttk.Button(panel, text='View Geometry', command=self.view_nec_geometry)
        self.design_geometry_button.pack(fill='x', pady=(4,0)); self.controls.append(self.design_geometry_button)
        self.parameter_frame = ttk.Frame(panel); self.parameter_frame.pack(fill='x', pady=6)
        self.nec_entries = {}
        self.nec_start = tk.StringVar(value='6.0')
        self.nec_stop = tk.StringVar(value='17.0')
        self.nec_step = tk.StringVar(value='0.01')
        for name, var in [('Start (MHz)',self.nec_start), ('Stop (MHz)',self.nec_stop), ('Step (MHz)',self.nec_step)]:
            r=ttk.Frame(panel); r.pack(fill='x', pady=2)
            ttk.Label(r,text=name).pack(side='left')
            w=ttk.Entry(r,textvariable=var,width=12); w.pack(side='right'); self.controls.append(w)
        self.nec_status = tk.StringVar(value='Select an antenna project.')
        w=ttk.Button(panel,text='Run NEC',command=self.run_nec,style='Run.TButton')
        w.pack(fill='x',pady=5); self.controls.append(w)
        ttk.Label(panel,textvariable=self.nec_status,wraplength=245).pack(anchor='w')

    def build_optimizer_page(self):
        panel=self.optimize_panel=ttk.LabelFrame(self.left,text='Optimize - Design objectives',padding=8)
        self.opt_model_label=tk.StringVar(value='No NEC model')
        ttk.Label(panel,textvariable=self.opt_model_label,wraplength=245).pack(anchor='w')
        self.opt_targets=tk.StringVar()
        self.opt_mode=tk.StringVar(value='Place SWR minima')
        self.opt_probe=tk.StringVar(value='20')
        self.opt_tolerance=tk.StringVar(value='10')
        self.opt_maxeval=tk.StringVar(value='60')
        def entry(parent,label,var):
            ttk.Label(parent,text=label).pack(anchor='w')
            w=ttk.Entry(parent,textvariable=var); w.pack(fill='x',pady=(0,4)); self.controls.append(w)
        entry(panel,'Target frequencies (MHz, comma separated)',self.opt_targets)
        w=ttk.Combobox(panel,textvariable=self.opt_mode,state='readonly',values=('Place SWR minima','Minimize SWR at targets'))
        w.pack(fill='x',pady=4); self.controls.append(w)
        self.opt_parameter_frame=ttk.LabelFrame(panel,text='Tuning parameters',padding=4)
        self.opt_parameter_frame.pack(fill='x',pady=5)
        entry(panel,'Local probe step (kHz)',self.opt_probe)
        entry(panel,'Minimum placement tolerance (kHz)',self.opt_tolerance)
        entry(panel,'Maximum trial evaluations',self.opt_maxeval)
        ttk.Label(panel,text='Plot sweep uses Design settings. Verification step is automatically half the tolerance (min. tolerance 4 kHz). Limits are relative to current Design values.',wraplength=245).pack(anchor='w')
        self.opt_run=ttk.Button(panel,text='Run Optimizer',command=self.run_optimizer,style='Run.TButton')
        self.opt_run.pack(fill='x',pady=4); self.controls.append(self.opt_run)
        self.opt_stop=ttk.Button(panel,text='Stop Optimizer',command=self.request_stop,state='disabled')
        self.opt_stop.pack(fill='x',pady=2)
        self.opt_accept=ttk.Button(panel,text='Accept Result',command=self.accept_optimizer_result,state='disabled')
        self.opt_accept.pack(fill='x',pady=2); self.controls.append(self.opt_accept)
        self.opt_geometry_button = ttk.Button(panel, text='View Geometry', command=self.view_nec_geometry)
        self.opt_geometry_button.pack(fill='x', pady=2); self.controls.append(self.opt_geometry_button)
        self.opt_status=tk.StringVar(value='Select a model in Design.')
        ttk.Label(panel,textvariable=self.opt_status,wraplength=245,justify='left').pack(anchor='w',pady=4)

    def stash_optimizer(self):
        if self._opt_model_name is None: return
        self.optimizer_settings[self._opt_model_name]=dict(
            targets=self.opt_targets.get(),mode=self.opt_mode.get(),probe=self.opt_probe.get(),
            tolerance=self.opt_tolerance.get(),maxeval=self.opt_maxeval.get(),
            parameters={name:dict(enabled=row['enabled'].get(),percent=row['percent'].get(),
                                   absolute=row['absolute'].get(),low=row['low'].get(),high=row['high'].get())
                        for name,row in self.opt_rows.items()})

    def refresh_optimizer_rows(self):
        self.stash_optimizer()
        for child in self.opt_parameter_frame.winfo_children():
            for w in child.winfo_children():
                for sub in w.winfo_children():
                    if sub in self.controls: self.controls.remove(sub)
                if w in self.controls: self.controls.remove(w)
            if child in self.controls: self.controls.remove(child)
            child.destroy()
        self.opt_rows={}
        model=self.nec_model
        self._opt_model_name=model.necFile.name if model else None
        saved=self.optimizer_settings.get(self._opt_model_name,{})
        self.opt_model_label.set(self._opt_model_name or 'No NEC model')
        for var,key,default in [(self.opt_targets,'targets',''),(self.opt_mode,'mode','Place SWR minima'),
                                (self.opt_probe,'probe','20'),(self.opt_tolerance,'tolerance','10'),(self.opt_maxeval,'maxeval','60')]:
            var.set(saved.get(key,default))
        if model:
            for name,p in model.parameters.items():
                settings=saved.get('parameters',{}).get(name,{})
                initial=self.nec_entries[name].get()
                try: value=float(initial)
                except ValueError: value=p.initial
                row=dict(enabled=tk.BooleanVar(value=settings.get('enabled',False)),
                         percent=tk.StringVar(value=settings.get('percent','5')),
                         absolute=tk.BooleanVar(value=settings.get('absolute',value==0)),
                         low=tk.StringVar(value=settings.get('low','')),
                         high=tk.StringVar(value=settings.get('high','')))
                self.opt_rows[name]=row
                frame=ttk.Frame(self.opt_parameter_frame); frame.pack(fill='x',pady=4)
                w=ttk.Checkbutton(frame,text=f'{p.label} ({p.unit})',variable=row['enabled']); w.pack(anchor='w'); self.controls.append(w)
                ttk.Label(frame,text=f'Initial: {initial}').pack(anchor='w')
                a=ttk.Frame(frame); a.pack(fill='x')
                ttk.Label(a,text='+/- %').pack(side='left')
                w=ttk.Entry(a,textvariable=row['percent'],width=8); w.pack(side='right'); self.controls.append(w)
                w=ttk.Checkbutton(frame,text='Use explicit min/max',variable=row['absolute']); w.pack(anchor='w'); self.controls.append(w)
                a=ttk.Frame(frame); a.pack(fill='x')
                for key in ('low','high'):
                    ttk.Label(a,text='Min' if key=='low' else 'Max').pack(side='left')
                    w=ttk.Entry(a,textvariable=row[key],width=8); w.pack(side='left',fill='x',expand=True,padx=2); self.controls.append(w)
                limits=tk.StringVar()
                ttk.Label(frame,textvariable=limits,wraplength=245).pack(anchor='w')
                def update_limits(*_, row=row, value=value, unit=p.unit, label=limits):
                    try:
                        if row['absolute'].get(): lo,hi=float(row['low'].get()),float(row['high'].get())
                        else:
                            pct=float(row['percent'].get()); delta=abs(value)*pct/100
                            if pct<=0 or value==0: raise ValueError()
                            lo,hi=value-delta,value+delta
                        if not np.isfinite([lo,hi]).all() or not lo<=value<=hi or lo>=hi: raise ValueError()
                        label.set(f'Limits: {lo:.6g} to {hi:.6g} {unit}')
                    except ValueError: label.set('Limits: enter valid values')
                for key in ('percent','absolute','low','high'): row[key].trace_add('write',update_limits)
                update_limits()
        self.opt_status.set('Select parameters and enter target frequencies.' if model else 'Select a model in Design.')
        if self.stage=='Optimize' and self.result and self.result.get('optimization') and self.result.get('model')==self._opt_model_name:
            self.opt_status.set(self.optimizer_summary(self.result['optimization']))
        self.update_optimizer_controls()

    def update_optimizer_controls(self):
        if not hasattr(self,'opt_run'): return
        ready=self.worker is None and self.nec_model is not None and bool(self.opt_rows)
        self.opt_run.state(['!disabled' if ready else 'disabled'])
        self.opt_stop.state(['!disabled' if self.worker is not None and self.stage=='Optimize' else 'disabled'])
        can_accept=(ready and self.stage=='Optimize' and self.result and
                    self.result.get('optimization') and not self.result.get('accepted_model') and
                    self.result.get('model')==self.nec_model.necFile.name)
        self.opt_accept.state(['!disabled' if can_accept else 'disabled'])

    def clean_optimizer_references(self, baseline=None):
        """Migrate old auto-generated names and replace only the optimizer pair."""
        aliases = ('Optimization baseline', 'Initial Model', 'Initial model', 'Initial')
        old = [self.references.pop(name) for name in aliases
               if name in self.references and self.references[name].get('source')=='NEC']
        if baseline is None and old:
            initial = self.result.get('optimization', {}).get('initial', {}).get('values')
            baseline = next((r for r in old if r.get('parameters')==initial), old[-1])
        # Preserve user traces, but don't show unrelated traces by default.
        if baseline is not None:
            self.references = {name: dict(r, visible=False) for name,r in self.references.items()}
            self.references['Initial Model'] = dict(baseline, label='Initial Model', visible=True, color=self.S11_DESIGN_COLOR)
        if self.result and self.result.get('optimization') and not self.result.get('accepted_model'):
            self.result['label'] = 'Optimized Model'

    @staticmethod
    def optimizer_summary(fit):
        lines=[('Target tolerance met' if fit['converged'] else 'Target tolerance not met') if fit['mode']=='minima'
               else ('Target SWR improved' if fit['converged'] else 'No target SWR improvement'),
               f"{fit['evaluations']} evaluations | objective {fit['initial']['score']:.4g} -> {fit['score']:.4g}"]
        for item in fit['targets']:
            off=item['offset_kHz']; offset='minimum not bracketed' if off is None else f'{off:+.2f} kHz'
            swr=item.get('swr'); swr_text='n/a' if swr is None else f'{swr:.3f}'
            minimum=item.get('minimum_MHz')
            location='' if minimum is None else f' -> {minimum:.4f} MHz'
            lines.append(f"{item['target_MHz']:g} MHz{location}: SWR {swr_text}, {offset}")
            if 'verification_offset_kHz' in item:
                verified=item['verification_offset_kHz']
                verdict='minimum not bracketed' if verified is None else f'{verified:+.2f} kHz'
                lines.append(f"  Verified ({item['verification_step_kHz']:g} kHz step): {verdict}")
            elif 'sweep_offset_kHz' in item:
                verified=item['sweep_offset_kHz']
                lines.append('  Full sweep: '+('minimum not bracketed' if verified is None else f'{verified:+.2f} kHz'))
        if fit.get('verification_confirmed') is False:
            lines.append('Local verification did not confirm all targets. Review objectives and parameter limits.')
        elif fit.get('sweep_confirmed') is False:
            lines.append('Legacy result: rerun for automatic local verification.')
        for name,value in fit['values'].items():
            before=fit['initial']['values'][name]
            if value!=before: lines.append(f'{name[5:]}: {before:.6g} -> {value:.6g}')
        return '\n'.join(lines)

    def run_optimizer(self):
        if self.worker is not None or not self.nec_model or not self.antenna_project: return
        try:
            model=self.nec_model; project=self.antenna_project
            values={k:float(v.get()) for k,v in self.nec_entries.items()}
            model.renderModel(values)
            bounds={}
            for name,row in self.opt_rows.items():
                if not row['enabled'].get(): continue
                value=values[name]
                if row['absolute'].get(): lo,hi=float(row['low'].get()),float(row['high'].get())
                else:
                    pct=float(row['percent'].get())
                    if not np.isfinite(pct) or pct<=0 or value==0: raise ValueError(f'{name}: use positive percentage or explicit limits for zero')
                    delta=abs(value)*pct/100; lo,hi=value-delta,value+delta
                if not np.isfinite([lo,hi]).all() or not lo<=value<=hi or lo>=hi: raise ValueError(f'{name}: invalid limits')
                bounds[name]=(lo,hi)
            if not bounds: raise ValueError('Enable at least one tuning parameter')
            targets=[float(x) for x in re.split(r'[,;\s]+',self.opt_targets.get().strip()) if x]
            probe=float(self.opt_probe.get())/1000; tolerance=float(self.opt_tolerance.get()); maxeval=int(self.opt_maxeval.get())
            mode='minima' if self.opt_mode.get()=='Place SWR minima' else 'swr'
            start,stop,step=(float(v.get()) for v in (self.nec_start,self.nec_stop,self.nec_step))
            if not np.isfinite([start,stop,step,probe,tolerance,*targets]).all() or not (0<start<stop and step>0 and probe>=.002 and tolerance>0): raise ValueError('Invalid sweep or optimizer settings')
            if mode=='minima' and tolerance<4: raise ValueError('Minimum placement tolerance must be at least 4 kHz for NEC verification')
            count=int(np.floor((stop-start)/step+1e-8))+1
            if not 3<=count<=20000: raise ValueError('Design sweep needs 3 to 20,000 points')
            span=(start,start+(count-1)*step)
            if not targets or len(set(targets))!=len(targets) or any(t-2*probe<span[0]-1e-9 or t+2*probe>span[1]+1e-9 for t in targets): raise ValueError('Enter distinct targets with local probes inside the Design sweep')
            if mode=='minima' and len(bounds)>len(targets) and not messagebox.askyesno('Optimizer settings','More parameters than resonance targets. The result may not be unique. Continue?',parent=self): return
            if not 2*len(bounds)+2<=maxeval<=500: raise ValueError('Invalid evaluation limit (maximum 500)')
            candidates=[self.project_states.get('Design',{}).get('result'),self.result,self.references.get('Initial Model'),self.references.get('Optimization baseline')]
            baseline=next((r for r in candidates if r and r.get('source')=='NEC' and r.get('model')==model.necFile.name and r.get('parameters')==values and len(r['df'])==count and np.allclose(r['df'].freq_MHz,start+step*np.arange(count),atol=.0006,rtol=0)),None)
            bands=self.load_ham_bands(*span)
            self.stash_optimizer()
            if not self.save_antenna_project(): return
        except Exception as exc: messagebox.showerror('Optimizer settings',str(exc),parent=self); return
        self.opt_status.set('Starting optimizer...')
        def work():
            started=time.monotonic()
            def progress(done,total,msg):
                text=f'{msg} | {time.monotonic()-started:.1f} s'
                self.events.put(('progress',(90*done/total,text)))
                self.events.put(('optimizer_progress',text))
            def trace(df,label,params,status,kind):
                path=project/'simulations'/(kind+'_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'.csv')
                df.to_csv(path,index=False)
                return dict(df=df,port='A',source='NEC',model=model.necFile.name,parameters=params,
                            span=span,ham_bands=bands,label=label,status=status,simulation_path=str(path))
            fit=model.optimize(values,bounds,targets,mode=mode,probe_MHz=probe,tolerance_kHz=tolerance,
                               max_evaluations=maxeval,cancel=self.cancel,progress=progress,sweep_span=span)
            self.check_stop()
            if mode=='minima':
                progress(maxeval,maxeval,'Verifying target minima with local NEC sweeps')
                fit=model.verifyOptimization(fit,cancel=self.cancel)
                self.check_stop()
            ref=baseline
            if ref is None:
                progress(maxeval,maxeval,'Full sweep of initial model')
                df=model.simulate(values,start_MHz=start,step_MHz=step,count=count,cancel=self.cancel)
                self.check_stop(); ref=trace(df,'Initial model',values,'Initial model','NEC_initial')
            progress(maxeval,maxeval,'Full sweep of optimized model')
            df=model.simulate(fit['values'],start_MHz=start,step_MHz=step,count=count,cancel=self.cancel)
            self.check_stop()
            result=trace(df,'Optimized Model',fit['values'],
                         'Optimization complete - review result before accepting','NEC_optimized')
            result['optimization']=fit
            self.events.put(('optimizer_result',(ref,result)))
            self.events.put(('progress',(100,f"{fit['evaluations']} evaluations | {time.monotonic()-started:.1f} s")))
        self._optimizer_running = True
        self.launch(work, nec_operation='Optimization', nec_model=model)
        self.refresh_band_analysis()
        self.update_optimizer_controls()

    def validate_optimizer_acceptance(self, result):
        """Only accept a candidate based on the current Design model and values."""
        fit = result.get('optimization') if result else None
        if not fit or result.get('source') != 'NEC' or result.get('accepted_model'):
            raise ValueError('No unaccepted optimizer result is available.')
        if not self.antenna_project or not self.nec_model or result.get('model') != self.nec_model.necFile.name:
            raise ValueError('The Design model has changed since optimization. Run Optimize again before accepting.')
        current = {k: float(v.get()) for k, v in self.nec_entries.items()}
        if current != fit['initial']['values']:
            raise ValueError('Design parameters changed since this optimization. Run again before accepting.')
        return fit

    def accept_optimizer_result(self):
        if self.worker is not None or self.stage != 'Optimize' or not self.result:
            return
        result = self.result
        if not result.get('optimization') or result.get('accepted_model'):
            return
        try:
            fit = self.validate_optimizer_acceptance(result)
        except Exception as exc:
            messagebox.showerror('Accept result', str(exc), parent=self)
            return
        if not fit['converged'] and not messagebox.askyesno('Accept result','Target objective was not met. Accept this candidate anyway?',parent=self):
            return
        if messagebox.askyesno('Accept result','Save a new optimized NEC model? The original Design model and response will remain unchanged.',parent=self):
            self.save_accepted_optimizer_result(result)

    def save_accepted_optimizer_result(self, result):
        """Shared acceptance path for Optimize and the transition to Build."""
        dest = None
        created = False
        previous_build = self.project_states.get('Build')
        accepted = False
        try:
            fit = self.validate_optimizer_acceptance(result)
            model = self.nec_model
            dest = model.necFile.with_name(model.necFile.stem+'_optimized_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'.nec')
            with dest.open('x',encoding='utf-8') as f:
                created = True
                f.write(model.parameterizedModel(fit['values']))
            accepted_nec = VNANEC(dest)
            # Seed the accepted model's timing estimate from its original geometry;
            # subsequent runs learn its own rate. Do not duplicate cumulative counts.
            stats = self.nec_performance.get(model.performance_key, {})
            if stats.get('seconds_per_point',0)>0:
                self.nec_performance.setdefault(accepted_nec.performance_key,
                    dict(seconds_per_point=stats['seconds_per_point'],total_points=0,total_seconds=0.,sweeps=0))
            self.stash_design(); self.stash_optimizer()
            self.optimizer_settings[dest.name] = dict(self.optimizer_settings.get(model.necFile.name, {}))
            result['accepted_model'] = dest.name
            accepted = True
            # Keep Design and the selected model untouched. Build keeps a
            # separate accepted construction reference across future runs.
            build = dict(previous_build or self.project_states.get('Optimize') or self.workspace_snapshot())
            build['result'] = dict(result, model=dest.name, label='NEC: '+dest.name, status='Accepted optimized design')
            build['references'] = {}
            build['axis_limits'] = []
            self.project_states['Build'] = build
            self.refresh_nec_selector()
            self.update_optimizer_controls()
            if self.save_antenna_project():
                self.status.set('Accepted: '+dest.name)
                return True
        except Exception as exc:
            messagebox.showerror('Accept result', str(exc), parent=self)
        # Failed acceptance must not replace the construction reference or
        # prevent another acceptance attempt. Remove only our newly made file.
        if accepted:
            result.pop('accepted_model', None)
            if previous_build is None:
                self.project_states.pop('Build', None)
            else:
                self.project_states['Build'] = previous_build
            self.optimizer_settings.pop(dest.name, None)
        if created:
            try:
                dest.unlink()
            except OSError as exc:
                messagebox.showwarning('Accept result', f'Unable to remove incomplete model: {dest}\n{exc}', parent=self)
        self.refresh_nec_selector()
        self.update_optimizer_controls()
        return False

    def confirm_build_transition(self):
        """Offer acceptance of the latest pending optimization before Build."""
        candidate = self.project_states.get('Optimize', {}).get('result')
        if not (candidate and candidate.get('source') == 'NEC' and candidate.get('optimization')
                and not candidate.get('accepted_model')):
            return True
        previous = self.project_states.get('Build', {}).get('result')
        fallback = ('the previously accepted optimized model' if previous and previous.get('accepted_model')
                    else 'the original Design')
        try:
            fit = self.validate_optimizer_acceptance(candidate)
        except Exception as exc:
            return messagebox.askokcancel('Build - Unaccepted optimization',
                f'An unaccepted optimization is available, but cannot be accepted.\n\n{exc}\n\n'
                f'Continue to Build using {fallback}?', parent=self)
        warning = ('\n\nWarning: the optimizer did not meet its target objective.'
                   if not fit.get('converged') else '')
        choice = messagebox.askyesnocancel('Build - Unaccepted optimization',
            'An optimized design is available but has not been accepted.'+warning+
            '\n\nYes: Accept and save the optimized model, then open Build.'+
            f'\n\nNo: Continue to Build using {fallback}.'+
            '\n\nCancel: Stay in the current work area.', parent=self)
        if choice is None:
            return False
        if not choice:
            return True
        return self.save_accepted_optimizer_result(candidate)

    def build_other_stages(self):
        self.build_panel = ttk.LabelFrame(self.left, text='Build', padding=8)
        self.build_source = tk.StringVar(value='Run Design to prepare construction dimensions.')
        ttk.Label(self.build_panel,textvariable=self.build_source,wraplength=245,justify='left').pack(anchor='w')
        self.build_dimensions = ttk.LabelFrame(self.build_panel,text='Construction dimensions',padding=5)
        self.build_dimensions.pack(fill='x',pady=(8,4))
        self.build_geometry_button = ttk.Button(self.build_panel, text='View Geometry', command=self.view_nec_geometry)
        self.build_geometry_button.pack(fill='x', pady=(2,5)); self.controls.append(self.build_geometry_button)
        ttk.Label(self.build_panel,text='Planned values are from the displayed simulation. Confirm the actual dimensions after construction, or skip for an existing antenna.',wraplength=245,justify='left').pack(anchor='w')
        self.build_fields = {}
        self.compare_panel = ttk.LabelFrame(self.left, text='Compare', padding=8)
        self.compare_status = tk.StringVar(value='Run Design and Measure to compare the responses.')
        ttk.Label(self.compare_panel,textvariable=self.compare_status,wraplength=245,justify='left').pack(anchor='w')
        ttk.Label(self.compare_panel,text='Port extension affects the measured trace only. Use Tune for physical adjustments.',wraplength=245,justify='left').pack(anchor='w',pady=(5,0))

        self.tune_panel = ttk.LabelFrame(self.left, text='Tune - Physical adjustments', padding=8)
        self.tune_body = ttk.Frame(self.tune_panel); self.tune_body.pack(fill='x')
        self.tuning = {}
        self.tune_fields = {}

    def construction_reference(self):
        accepted = self.project_states.get('Build', {}).get('result')
        if accepted and accepted.get('accepted_model'): return accepted
        candidate = self.project_states.get('Optimize', {}).get('result')
        if candidate and candidate.get('accepted_model'): return candidate
        return self.project_states.get('Design', {}).get('result')

    @staticmethod
    def tune_trace_id(trace):
        if not trace: return None
        return [trace.get(k) for k in ('raw_path','raw_mtime','measured_at','simulation_path','accepted_model','model')]

    def build_identity(self, reference):
        return dict(trace=self.tune_trace_id(reference), values=(reference or {}).get('parameters'))

    def confirmed_build(self, reference):
        return self.as_built if self.as_built.get('identity') == self.build_identity(reference) and self.as_built.get('confirmed') else None

    def physical_dimensions(self, reference):
        record = self.confirmed_build(reference)
        values = dict(record['values'] if record else reference.get('parameters', {}))
        identity = self.tune_trace_id(reference)
        history = self.project_states.get('Tune', {}).get('tuning', {}).get('history', [])
        if self.stage == 'Tune' and self.tuning.get('reference_id') == identity:
            history = self.tuning.get('history', history)
        for item in history[(record or {}).get('history_start', 0):]:
            if item.get('reference_id') == identity:
                for name, change in item.get('actual', {}).items():
                    if name in values: values[name] += float(change)
        return values

    def confirm_as_built(self, planned=False):
        if self.worker is not None: return False
        ref = self.result if self.stage == 'Build' else self.construction_reference()
        if not ref or not ref.get('parameters'): return False
        try:
            values = dict(ref['parameters']) if planned else {n:float(v.get()) for n,v in self.build_fields.items()}
            if set(values) != set(ref['parameters']) or not np.isfinite(list(values.values())).all():
                raise ValueError('Enter a finite value for every construction parameter.')
            model = VNANEC(self.antenna_project/'models'/(ref.get('accepted_model') or ref['model']))
            model.renderModel(values)
            if not messagebox.askyesno('Confirm as-built dimensions','Confirm these are the actual physical antenna dimensions?',parent=self): return False
            history = self.project_states.get('Tune', {}).get('tuning', {}).get('history', [])
            old = self.as_built
            self.as_built = dict(identity=self.build_identity(ref), values=values, confirmed=True,
                                 confirmed_at=datetime.now().isoformat(), history_start=len(history))
            for n,v in self.build_fields.items(): v.set(repr(values[n]))
            if not self.save_antenna_project():
                self.as_built = old
                return False
            self.refresh_build_dimensions()
            return True
        except Exception as exc:
            messagebox.showerror('Confirm as-built dimensions',str(exc),parent=self)
            return False

    def confirm_build_departure(self):
        if not self.result or not self.result.get('parameters'): return True
        record = self.confirmed_build(self.result)
        try:
            current = {n:float(v.get()) for n,v in self.build_fields.items()}
        except ValueError: current = None
        if record and current == record['values']: return True
        choice = messagebox.askyesnocancel('Build - As-built dimensions',
            'Construction dimensions have not been confirmed.\n\nYes: Confirm the entered as-built dimensions.\nNo: Continue without confirming.\nCancel: Stay in Build.',parent=self)
        if choice is None: return False
        return self.confirm_as_built() if choice else True

    def tune_snapshot(self):
        out = dict(self.tuning)
        if self.tune_fields:
            if out.get('pending') and getattr(self,'tune_actual',{}):
                out['pending'] = dict(out['pending'], actual_draft={n:v.get() for n,v in self.tune_actual.items()})
            out['targets_text'] = self.tune_fields['targets'].get()
            out['tolerance_text'] = self.tune_fields['tolerance'].get()
            out['columns'] = {n: dict(enabled=r['enabled'].get(), derivatives=r['derivatives'].get(),
                                      limit=r['limit'].get()) for n,r in self.tune_fields['rows'].items()}
        return out

    def refresh_tune_panel(self, keep=False):
        # Do not reuse settings for another construction reference.
        previous = self.tune_snapshot() if keep else self.project_states.get('Tune', {}).get('tuning', {})
        reference = self.construction_reference()
        identity = self.tune_trace_id(reference)
        fit = (reference or {}).get('optimization', {})
        sensitivity = fit.get('sensitivity') or {}
        history = previous.get('history', [])
        if previous.get('reference_id') != identity or previous.get('reference_values') != (reference or {}).get('parameters'):
            previous = {'history':history, 'reference_id':identity, 'reference_values':(reference or {}).get('parameters')}
        record = self.confirmed_build(reference)
        baseline = dict(record['values'] if record else (reference or {}).get('parameters', {}))
        baseline_id = (record or {}).get('confirmed_at')
        if previous.get('build_confirmation') != baseline_id:
            previous = dict(previous)
            for key in ('sensitivity','columns','pending'): previous.pop(key,None)
        previous['build_confirmation'] = baseline_id
        self.tuning = dict(previous)
        if sensitivity.get('values') != baseline: sensitivity = {}
        for child in self.tune_body.winfo_children():
            for w in list(self.controls):
                if str(w).startswith(str(child)+'.') or w == child: self.controls.remove(w)
            child.destroy()
        self.tune_fields = {}
        parent = self.tune_body
        if not reference or not reference.get('parameters'):
            ttk.Label(parent,text='Run Design with tunable parameters first.',wraplength=245).pack(anchor='w'); return
        if not self.result or self.result.get('source') == 'NEC' or self.result.get('status','').startswith('Stopped'):
            ttk.Label(parent,text='Acquire a complete measurement and review Compare first.',wraplength=245).pack(anchor='w'); return
        values = self.physical_dimensions(reference)
        names = list(values)
        saved_opt = self.optimizer_settings.get(reference.get('model'), {})
        default_targets = ', '.join(f"{d['target_MHz']:g}" for d in fit.get('targets', [])) or saved_opt.get('targets','')
        targets = tk.StringVar(value=previous.get('targets_text',default_targets))
        tolerance = tk.StringVar(value=previous.get('tolerance_text',str(fit.get('tolerance_kHz',saved_opt.get('tolerance','10')))))
        rows = {}; self.tune_fields = dict(targets=targets,tolerance=tolerance,rows=rows)
        def label(text): ttk.Label(parent,text=text,wraplength=245,justify='left').pack(anchor='w',pady=(3,0))
        def entry(var):
            w=ttk.Entry(parent,textvariable=var); w.pack(fill='x'); self.controls.append(w)
        def button(text,command):
            w=ttk.Button(parent,text=text,command=command); w.pack(fill='x',pady=2); self.controls.append(w)
        label('Uses the reference plane from Compare. Review Compare before physical adjustments.')
        label('Physical starting dimensions: '+('confirmed as-built' if record else 'assumed construction values')+' + recorded changes.')
        label('Targets (MHz, comma separated)'); entry(targets)
        label('Placement tolerance (kHz)'); entry(tolerance)
        self.tune_resonances = tk.StringVar(); ttk.Label(parent,textvariable=self.tune_resonances,wraplength=245,justify='left').pack(anchor='w',pady=4)
        label('Sensitivity: kHz per native parameter unit. Enable only parameters to physically adjust.')
        if previous.get('sensitivity'): sensitivity=previous['sensitivity']
        label('NEC partials are calculated in Tune when needed. Saved or manually entered complete matrices are reused.')
        try:
            target_values = [float(x) for x in re.split(r'[,;\s]+',targets.get().strip()) if x]
        except ValueError: target_values=[]
        defaults = (dict(zip(sensitivity.get('parameters',[]), np.asarray(sensitivity.get('matrix',[])).T))
                    if target_values == sensitivity.get('targets_MHz') else {})
        for name in names:
            old=previous.get('columns',{}).get(name,{})
            enabled = tk.BooleanVar(value=old.get('enabled', bool(saved_opt.get('parameters',{}).get(name,{}).get('enabled',len(names)<=len(target_values)))))
            d = tk.StringVar(value=old.get('derivatives',', '.join(f'{x:.8g}' for x in defaults.get(name,[]))))
            limit = tk.StringVar(value=old.get('limit',f'{abs(values[name])*.01:.6g}'))
            rows[name]=dict(enabled=enabled,derivatives=d,limit=limit)
            w=ttk.Checkbutton(parent,text=name.removeprefix('tune_'),variable=enabled); w.pack(anchor='w',pady=(4,0)); self.controls.append(w)
            freq_frame = ttk.Frame(parent); freq_frame.pack(fill='x')
            rows[name]['frequency_frame'] = freq_frame
            label(f'Current dimension: {values[name]:.8g} {name.rsplit("_",1)[-1]}')
            label('Max adjustment (native unit)'); entry(limit)
        def render_partials():
            try: freqs = self.tune_targets()[0]
            except ValueError: freqs = []
            for row in rows.values():
                frame = row['frequency_frame']; d = row['derivatives']
                for w in list(self.controls):
                    if str(w).startswith(str(frame)+'.'): self.controls.remove(w)
                for w in frame.winfo_children(): w.destroy()
                if row.get('sync_token'): d.trace_remove('write',row['sync_token'])
                parts = [x.strip() for x in d.get().split(',')]
                items=[]; busy=[False]
                for i,f in enumerate(freqs):
                    line=ttk.Frame(frame); line.pack(fill='x',pady=1)
                    ttk.Label(line,text=f'{f:g} MHz').pack(side='left')
                    v=tk.StringVar(value=parts[i] if i<len(parts) else '')
                    items.append(v)
                    w=ttk.Entry(line,textvariable=v,width=12); w.pack(side='right',fill='x',expand=True); self.controls.append(w)
                def from_fields(*_, d=d, items=items, busy=busy):
                    if busy[0]: return
                    busy[0]=True
                    try: d.set(', '.join(v.get() for v in items))
                    finally: busy[0]=False
                def from_column(*_, d=d, items=items, busy=busy):
                    if busy[0]: return
                    busy[0]=True
                    try:
                        vals=d.get().split(',')
                        for i,v in enumerate(items): v.set(vals[i].strip() if i<len(vals) else '')
                    finally: busy[0]=False
                for v in items: v.trace_add('write',from_fields)
                row['sync_token']=d.trace_add('write',from_column)
        render_partials()
        button('Calculate NEC sensitivities', self.run_tune_sensitivity)
        button('Calculate adjustments', self.calculate_tune_adjustments)
        self.tune_guidance=tk.StringVar(value='Calculate adjustments after reviewing the measured minima.')
        ttk.Label(parent,textvariable=self.tune_guidance,wraplength=245,justify='left').pack(anchor='w',pady=5)
        self.tune_actual_frame=ttk.Frame(parent); self.tune_actual_frame.pack(fill='x')
        self.tune_actual={}
        self.refresh_tune_resonances()
        pending=self.tuning.get('pending')
        if pending and pending.get('measurement_id')==self.tune_trace_id(self.result) and pending.get('plane')==self.tune_plane() and pending.get('guidance'):
            self.show_tune_pending(pending)
        else: self.tuning.pop('pending',None)
        def changed(*_):
            for row in rows.values(): row['derivatives'].set('')
            self.tuning.pop('sensitivity',None)
            render_partials()
            self.refresh_tune_resonances()
            self.clear_tune_pending()
        targets.trace_add('write',changed)
        for row in rows.values():
            for key in ('enabled','derivatives','limit'): row[key].trace_add('write',lambda *_:self.clear_tune_pending())
        tolerance.trace_add('write',lambda *_:self.clear_tune_pending())
        if history: label(f'Recorded physical adjustments: {len(history)}')
        if history and history[-1].get('measurement_id') == self.tune_trace_id(self.result):
            self.tune_guidance.set('Adjustment recorded for this measurement. Measure again before calculating another correction.')

    def tune_plane(self):
        return [self.port_extension_enabled.get(), self._port_extension_delay_ns, self._port_extension_phase_deg, self.port_extension_loss_enabled.get(), self._port_extension_loss_db]

    def tune_targets(self):
        targets = [float(x) for x in re.split(r'[,;\s]+', self.tune_fields['targets'].get().strip()) if x]
        tol = float(self.tune_fields['tolerance'].get())
        if not targets or len(set(targets)) != len(targets) or not np.isfinite([*targets,tol]).all() or tol <= 0:
            raise ValueError('Enter distinct targets and a positive tolerance.')
        return targets, tol

    def tune_minima(self, targets):
        df=self.display_df(self.result).sort_values('freq_MHz')
        f=df.freq_MHz.to_numpy(dtype=float)
        g=df.Gamma.to_numpy(dtype=complex)
        if len(f)<3 or not np.isfinite(f).all() or np.any(np.diff(f)<=0): raise ValueError('Invalid measurement frequency grid')
        if 'cal_valid' in df and not df.cal_valid.isin([True,'True']).all(): raise ValueError('Invalid calibration points in measurement')
        if np.max(np.diff(f)) > 1.5*np.median(np.diff(f)):
            raise ValueError('Measurement contains frequency gaps; acquire a complete sweep.')
        windows=VNANEC._targetWindows(targets,(f[0],f[-1]))
        minima=[]
        for target,(lo,hi) in zip(targets,windows):
            use=(f>=lo)&(f<=hi)
            sub=df.loc[use]
            if len(sub)<3 or not np.isfinite(g[use]).all(): raise ValueError(f'Incomplete data around {target:g} MHz')
            # The same metric as Optimize: local reflected-power minimum.
            # Nonpassive points outside a dip can occur with loss correction;
            # mask them and split the data so no minimum spans invalid points.
            valid=np.abs(g[use])<1
            indices=np.flatnonzero(valid)
            pieces=np.split(indices,np.flatnonzero(np.diff(indices)>1)+1)
            dips=[VNANEC._dip(sub.iloc[ix],target) for ix in pieces if len(ix)>=3]
            dips=[d for d in dips if d is not None]
            if not dips: raise ValueError(f'No bracketed measured minimum near {target:g} MHz')
            dip=min(dips,key=lambda d:abs(d['frequency_MHz']-target))
            minima.append(dip['frequency_MHz'])
        return np.asarray(minima), float(np.max(np.diff(f))*1000)

    def refresh_tune_resonances(self):
        try:
            targets,tol=self.tune_targets(); measured,step=self.tune_minima(targets)
            lines=['Target / measured (MHz) / error (kHz)']
            lines.extend(f'{t:g} / {m:.4f} / {(m-t)*1000:+.1f}' for t,m in zip(targets,measured))
            if step>2*tol: lines.append(f'Measurement step {step:g} kHz; minima interpolated. Use a finer sweep to confirm tolerance.')
            self.tune_resonances.set('\n'.join(lines))
            return targets,tol,measured,step
        except Exception as exc:
            self.tune_resonances.set(str(exc))
            return None

    def tune_matrix_complete(self, targets):
        """A complete finite column for every tunable parameter is reusable.

        Target edits and construction/build changes already invalidate the
        corresponding entries in refresh_tune_panel. Retain manual partials
        and the local linear model across small recorded tuning adjustments.
        """
        rows = self.tune_fields.get('rows', {})
        if not rows or not targets:
            return False
        try:
            for row in rows.values():
                column = [float(v) for v in row['derivatives'].get().split(',')]
                if len(column) != len(targets) or not np.isfinite(column).all():
                    return False
        except (TypeError, ValueError):
            return False
        return True

    def schedule_tune_sensitivity(self):
        """Defer automatic NEC work until the Tune plots have been rendered.

        The idle callback also runs after transition autosave. Guard against
        a queued callback belonging to a different pane, project or restore.
        """
        fields = self.tune_fields
        project = self.antenna_project
        if not fields or project is None:
            return

        def begin():
            if (self.worker is not None or self.stage != 'Tune'
                    or not self.mode.get().startswith('S11')
                    or self.antenna_project != project or self.tune_fields is not fields):
                return
            try:
                targets, _ = self.tune_targets()
                if self.tune_matrix_complete(targets):
                    return
                ref = self.construction_reference()
                f = ref['df'].freq_MHz
                VNANEC._targetWindows(targets, (float(f.min()), float(f.max())))
            except (TypeError, ValueError, KeyError, AttributeError):
                self.tune_guidance.set('Enter valid target frequencies within the construction sweep, then calculate NEC sensitivities.')
                return
            # draw_idle was queued by restore_dut_workspace before this callback.
            # Explicitly finish the current figure before launching the worker.
            self.canvas.draw()
            self.tune_guidance.set('Calculating NEC sensitivities...')
            self.run_tune_sensitivity()

        self.after_idle(begin)

    def run_tune_sensitivity(self):
        if self.worker is not None: return
        try:
            targets,_=self.tune_targets(); ref=self.construction_reference(); values=self.physical_dimensions(ref)
            names=list(values)
            if not names: raise ValueError('No tunable parameters in the construction model.')
            model=VNANEC(self.antenna_project/'models'/(ref.get('accepted_model') or ref['model']))
            f=ref['df'].freq_MHz; span=(float(f.min()),float(f.max()))
            bounds={}
            saved=self.optimizer_settings.get(ref.get('accepted_model') or ref['model'],{}).get('parameters',{})
            for n in names:
                if values[n] != 0: continue
                row=saved.get(n,{})
                if row.get('absolute'):
                    bounds[n]=(float(row['low']),float(row['high']))
                else:
                    # Zero has no relative probe; use the explicit physical adjustment limit.
                    h=float(self.tune_fields['rows'][n]['limit'].get())
                    if not np.isfinite(h) or h<=0: raise ValueError(f'{n}: set a positive maximum adjustment for the zero-value probe.')
                    bounds[n]=(-h,h)
        except Exception as exc:
            self.tune_guidance.set('Sensitivity calculation could not start. Review settings and retry.')
            messagebox.showerror('Tune sensitivities',str(exc),parent=self); return
        def work():
            result=model.resonanceSensitivity(values,names,targets,sweep_span=span,bounds=bounds,cancel=self.cancel,
                progress=lambda i,n,msg:self.events.put(('progress',(100*i/n,f'Sensitivity {min(i+1,n)}/{n}: {msg}'))))
            self.events.put(('tune_sensitivity',result))
            self.events.put(('progress',(100,'NEC sensitivities calculated')))
        self.launch(work, nec_operation='NEC sensitivity calculation', nec_model=model)

    def clear_tune_pending(self):
        if not hasattr(self,'tune_actual_frame') or not self.tune_actual_frame.winfo_exists(): return
        for child in self.tune_actual_frame.winfo_children():
            if child in self.controls: self.controls.remove(child)
            child.destroy()
        self.tune_actual={}; self.tuning.pop('pending',None)
        self.tune_guidance.set('Calculate adjustments using the current settings.')

    def show_tune_pending(self, pending):
        self.tune_guidance.set(pending['guidance'])
        for name,d in pending['recommended'].items():
            ttk.Label(self.tune_actual_frame,text=f'Actual change: {name.removeprefix("tune_")}').pack(anchor='w')
            v=tk.StringVar(value=pending.get('actual_draft',{}).get(name,f'{d:.8g}')); self.tune_actual[name]=v
            w=ttk.Entry(self.tune_actual_frame,textvariable=v); w.pack(fill='x'); self.controls.append(w)
        w=ttk.Button(self.tune_actual_frame,text='Record actual adjustments',command=self.record_tune_adjustments); w.pack(fill='x',pady=4); self.controls.append(w)

    def calculate_tune_adjustments(self):
        if self.worker is not None: return
        from scipy.optimize import lsq_linear
        self.clear_tune_pending()
        try:
            info=self.refresh_tune_resonances()
            if info is None: raise ValueError('Review resonance detection before calculating.')
            targets,tol,measured,step=info
            if self.tuning.get('history') and self.tuning['history'][-1].get('measurement_id')==self.tune_trace_id(self.result):
                raise ValueError('Measure again after the recorded physical adjustment.')
            error=(np.asarray(targets)-measured)*1000
            if np.all(abs(error)<=tol):
                self.tune_guidance.set('Estimated minima within tolerance. No adjustment recommended.' + (' Confirm with a finer sweep.' if step>2*tol else ''))
                self.save_antenna_project()
                return
            names=[]; cols=[]; limits=[]
            for name,row in self.tune_fields['rows'].items():
                if not row['enabled'].get(): continue
                col=[float(x) for x in re.split(r'[,;\s]+',row['derivatives'].get().strip()) if x]
                limit=float(row['limit'].get())
                if len(col)!=len(targets) or not np.isfinite([*col,limit]).all() or limit<=0:
                    raise ValueError(f'{name}: enter one finite partial per target and a positive adjustment limit.')
                names.append(name); cols.append(col); limits.append(limit)
            if not names: raise ValueError('Select at least one adjustment parameter.')
            A=np.asarray(cols).T; limits=np.asarray(limits); scaled=A*limits
            if len(names)>len(targets) or np.linalg.matrix_rank(scaled)<len(names) or np.linalg.cond(scaled)>1e3:
                raise ValueError('Sensitivity matrix is poorly determined. Select independent parameters or revise partials.')
            solution=lsq_linear(scaled,error,bounds=(-1,1)); delta=solution.x*limits
            if not solution.success: raise ValueError('Adjustment solution did not converge.')
            residual=error-A@delta
            lines=['Recommended changes (local linear prediction):']
            for name,d in zip(names,delta):
                unit=name.rsplit('_',1)[-1]; imp=self.build_imperial_dimension(abs(d),unit)
                action=('Shorten' if d<0 else 'Lengthen') if imp is not None and 'length' in name.casefold() else ('Decrease' if d<0 else 'Increase')
                if abs(d)<1e-12: action='No change'
                lines.append(f'{name.removeprefix("tune_")}: {action} {abs(d):.5g} {unit}'+(f' ({imp})' if imp else ''))
            lines.append('Predicted remaining error (kHz): '+', '.join(f'{-x:+.1f}' for x in residual))
            if np.any(abs(solution.x)>.999): lines.append('Adjustment limit reached; another iteration may be needed.')
            lines.append('Verify by remeasurement. Negative changes reduce the parameter; do not assume total wire length equals per-leg cut.')
            self.tune_guidance.set('\n'.join(lines))
            self.tuning['pending']=dict(plane=self.tune_plane(),measurement_id=self.tune_trace_id(self.result),reference_id=self.tuning.get('reference_id'), targets_MHz=targets, measured_MHz=measured.tolist(),matrix=A.tolist(),parameters=names,recommended=dict(zip(names,map(float,delta))),guidance='\n'.join(lines))
            self.show_tune_pending(self.tuning['pending'])
            self.save_antenna_project()
        except Exception as exc: self.tune_guidance.set(str(exc))

    def record_tune_adjustments(self):
        try:
            pending=self.tuning.get('pending')
            if not pending: return
            actual={n:float(v.get()) for n,v in self.tune_actual.items()}
            if not np.isfinite(list(actual.values())).all(): raise ValueError('Enter finite actual changes.')
            if not messagebox.askyesno('Physical adjustment','Confirm these changes were actually made to the antenna?',parent=self): return
            self.tuning.setdefault('history',[]).append(dict(pending,actual=actual,recorded_at=datetime.now().isoformat()))
            self.tuning.pop('pending',None)
            self.refresh_tune_panel(keep=True)
            self.save_antenna_project()
        except Exception as exc: messagebox.showerror('Record adjustments',str(exc),parent=self)

    @staticmethod
    def build_imperial_dimension(value, unit):
        """Format a metric length as feet and decimal inches for construction."""
        scale = {'m': 1.0, 'cm': 0.01, 'mm': 0.001}.get(unit)
        if scale is None or not np.isfinite(value):
            return None
        # Round total inches first so 11.999 inches carries into the next foot.
        hundredths = round(abs(float(value)) * scale / 0.0254 * 100)
        feet, inches = divmod(hundredths, 1200)
        sign = '-' if value < 0 and hundredths else ''
        return f'{sign}{feet} ft {inches / 100:.2f} in'

    def refresh_build_dimensions(self):
        """Show the exact tunable parameter snapshot used by the Build trace."""
        for child in self.build_dimensions.winfo_children():
            for w in list(self.controls):
                if w == child or str(w).startswith(str(child)+'.'): self.controls.remove(w)
            child.destroy()
        self.build_fields = {}
        trace = self.result
        if not trace or trace.get('source') != 'NEC':
            self.build_source.set('Run Design to prepare construction dimensions.')
            return
        optimized = bool(trace.get('accepted_model') or trace.get('optimization'))
        source = 'Accepted optimized model' if optimized else 'Design model'
        model_name = trace.get('accepted_model') or trace.get('model') or ''
        self.build_source.set(source + ('\n' + model_name if model_name else ''))
        values = trace.get('parameters', {})
        if not values:
            ttk.Label(self.build_dimensions,text='No tunable parameters recorded.',wraplength=220).pack(anchor='w')
            return
        record = self.confirmed_build(trace)
        draft = self.project_states.get('Build',{}).get('build_draft',{})
        actual = (draft.get('values',{}) if draft.get('identity') == self.build_identity(trace) else {})
        if record: actual = dict(record['values'], **actual)
        status = tk.StringVar(value='Confirmed as built' if record else 'Not confirmed - planned values assumed')
        ttk.Label(self.build_dimensions,textvariable=status,wraplength=220).pack(anchor='w')
        # The parameter naming convention is tune_<label>_<unit>.
        # Use the saved values rather than live entries or the file defaults.
        for name, value in values.items():
            label = name.removeprefix('tune_')
            label, sep, unit = label.rpartition('_')
            if not sep:
                label, unit = unit, ''
            ttk.Label(self.build_dimensions,text=label.replace('_',' ') + (f' ({unit})' if unit else '')).pack(anchor='w',pady=(3,0))
            imperial = self.build_imperial_dimension(float(value), unit)
            ttk.Label(self.build_dimensions,text=f'Planned: {float(value):.10g}' + (f' ({imperial})' if imperial else ''),wraplength=235).pack(anchor='w')
            v = tk.StringVar(value=str(actual.get(name, f'{float(value):.10g}')))
            self.build_fields[name] = v
            ttk.Label(self.build_dimensions,text='As built').pack(anchor='w')
            field = ttk.Entry(self.build_dimensions,textvariable=v,width=20)
            field.pack(fill='x'); self.controls.append(field)
            imp = tk.StringVar()
            ttk.Label(self.build_dimensions,textvariable=imp).pack(anchor='w')
            # Bind each conversion variable explicitly (each parameter owns its readout).
            def update(*_, v=v, unit=unit, imp=imp):
                try: imp.set(self.build_imperial_dimension(float(v.get()),unit) or '')
                except ValueError: imp.set('')
                status.set('Edited - confirm dimensions')
            update(); v.trace_add('write',update)
        try: confirmed = bool(record and {n:float(v.get()) for n,v in self.build_fields.items()}==record['values'])
        except ValueError: confirmed = False
        status.set('Confirmed as built' if confirmed else 'Not confirmed - confirm entered dimensions')
        for text, command in [('Built as designed',lambda:self.confirm_as_built(planned=True)),('Confirm as-built dimensions',self.confirm_as_built)]:
            w=ttk.Button(self.build_dimensions,text=text,command=command); w.pack(fill='x',pady=2); self.controls.append(w)

    def draw_empty_s11(self):
        self.figure.clear(); self.plot_key=None; self.marker_artists=[]; self.plot_lines=[]; self.axes=[]; self.smith_line=None
        gs=self.figure.add_gridspec(4,2,width_ratios=[1.25,1])
        for i,name in enumerate(('S11 (dB)','S11 phase (deg)','SWR','Z (ohm)')):
            ax=self.figure.add_subplot(gs[i,0],sharex=self.axes[0] if self.axes else None)
            self.axes.append(ax); ax.set_ylabel(name); ax.grid(True,alpha=.35)
            self.apply_s11_fixed_ylim(ax)
        self.axes[-1].set_xlabel('Frequency (MHz)')
        self.smith_axis=self.figure.add_subplot(gs[:,1]); self.smith_grid(self.smith_axis)
        self.figure.suptitle('No trace in this work area')
        self.canvas.draw_idle()

    def update_mode_layout(self):
        is_s11=self.mode.get().startswith('S11')
        self.mode_choice.set('S11' if is_s11 else 'S21')
        self.dut_bar.pack_forget(); self.project_bar.pack_forget(); self.stage_bar.pack_forget()
        (self.project_bar if is_s11 else self.dut_bar).pack(fill='x')
        if is_s11:
            self.stage_bar.pack(fill='x', before=self.body)
        for frame in self.measure_groups+self.common_groups+[self.design_panel,self.optimize_panel,self.build_panel,self.compare_panel,self.tune_panel,self.extension_group]:
            frame.pack_forget()
        measuring=not is_s11 or self.stage=='Measure'
        self.run_button.pack_forget(); self.repeat.pack_forget()
        if measuring:
            self.run_button.pack(side='right'); self.repeat.pack(side='right',padx=8)
            for frame in self.measure_groups:
                frame.pack(fill='x',pady=(0,8))
            if is_s11: self.cal_b.pack_forget(); self.cal_a.pack(fill='x',pady=2)
            else: self.cal_a.pack_forget(); self.cal_b.pack(fill='x',pady=2)
        else:
            {'Design':self.design_panel,'Optimize':self.optimize_panel,'Build':self.build_panel,'Compare':self.compare_panel,'Tune':self.tune_panel}[self.stage].pack(fill='x',pady=(0,8))
            if self.stage=='Compare': self.extension_group.pack(fill='x',pady=(0,8))
        for frame in self.common_groups:
            if is_s11 and self.stage in ('Design', 'Measure', 'Build') and frame is self.trace_memory_group:
                continue  # Single-trace work areas; retain saved named traces.
            frame.pack(fill='x',pady=(0,8))
        self.stage_choice.set(self.stage)
        self.math_box.configure(state='disabled' if is_s11 else 'readonly')
        if is_s11 and not self.result: self.draw_empty_s11()
        self.refresh_band_analysis()
        self.update_optimizer_controls()

    def select_dut_dialog(self):
        key=simpledialog.askstring('Select DUT','Existing DUT key:',initialvalue=self._active_dut,parent=self)
        if key and key.strip(): self.switch_dut(key)

    def stash_design(self):
        if self.nec_model:
            self.model_edits[self.nec_model.necFile.name] = {k:v.get() for k,v in self.nec_entries.items()}

    def capture_stage(self):
        self.stash_design()
        self.stash_optimizer()
        state = self.workspace_snapshot()
        if self.stage == 'Measure':
            inherited = self.project_states.get('Measure', {}).get('inherited_design_sweep')
            if inherited is not None:
                state['inherited_design_sweep'] = inherited
        if self.stage == 'Build' and self.result and self.build_fields:
            state['build_draft'] = dict(identity=self.build_identity(self.result), values={n:v.get() for n,v in self.build_fields.items()})
        if self.stage == 'Tune':
            state['tuning'] = self.tune_snapshot()
        self.project_states[self.stage] = state

    def measure_workspace(self, state):
        """Seed Measure from Design once and whenever the Design grid changes.

        Persist the last inherited grid separately from the measurement settings
        so a manual Measure edit survives navigation and application restarts.
        Existing measured data and its actual frequency grid are never changed.
        """
        if self.nec_model is None:
            return state
        values = [v.get() for v in (self.nec_start, self.nec_stop, self.nec_step)]
        try:
            grid = [float(v) for v in values]
            start, stop, step = grid
            if not np.isfinite(grid).all() or not (0.005 <= start < stop <= 182 and step > 0):
                return state
        except (ValueError, TypeError):
            return state
        if state.get('inherited_design_sweep') == grid:
            return state
        settings = dict(state.get('settings', {}))
        settings.update(zip(('start', 'stop', 'step'), values))
        return dict(state, settings=settings, inherited_design_sweep=grid)

    def compare_workspace(self):
        """Compose Compare from the latest source traces, retaining Compare-local settings."""
        measure = self.project_states.get('Measure', {})
        optimized = self.construction_reference()
        reference_label = ('Optimized Model' if optimized and optimized.get('accepted_model') else 'Design Model')
        measured = measure.get('result')
        if not (measured and measured.get('port') == 'A' and measured.get('source') != 'NEC'):
            measured = None
        prior = self.project_states.get('Compare', {})
        state = dict(prior or measure)
        # Never carry unrelated Measure references into the initial Compare view.
        refs = dict(prior.get('references', {}))
        refs.pop('Optimized Model', None)
        refs.pop('Design Model', None)
        # Clean up legacy automatic optimization traces, not named user traces.
        for name in ('Optimization baseline', 'Initial Model', 'Initial model'):
            if refs.get(name, {}).get('source') == 'NEC': refs.pop(name)
        old_result = state.get('result')
        old_opt = prior.get('references', {}).get('Optimized Model') or prior.get('references', {}).get('Design Model')
        def trace_id(trace):
            if not trace: return None
            return (trace.get('raw_path'), trace.get('raw_mtime'), trace.get('measured_at'),
                    trace.get('simulation_path'), trace.get('label'), trace.get('status'))
        primary = (dict(measured,label='Measured Antenna') if measured else
                   dict(optimized,label=reference_label) if optimized else None)
        if measured and optimized:
            refs[reference_label] = dict(optimized,label=reference_label,visible=True,color=self.s11_trace_color(optimized))
        if primary and measured and optimized:
            # Both source sweeps can have different ranges. Display their union.
            frequencies = [t['df']['freq_MHz'].to_numpy(dtype=float) for t in (measured, optimized)]
            finite = np.concatenate(frequencies); finite = finite[np.isfinite(finite)]
            if finite.size:
                primary['span'] = (float(finite.min()), float(finite.max()))
                primary['ham_bands'] = self.load_ham_bands(*primary['span'])
        state['result'] = primary
        state['references'] = refs
        if trace_id(old_result) != trace_id(primary) or trace_id(old_opt) != trace_id(refs.get(reference_label)):
            state['axis_limits'] = []
        # Delay diagnostics are valid only for the measurement on which they ran.
        if not measured or trace_id(old_result) != trace_id(primary):
            state['delay_diagnostics'] = None
            state['delay_status'] = 'Auto delay uses SWR extrema and resonance crossings.'
        state['math_trace'] = 'None'
        self.compare_status.set('Latest measurement and construction reference loaded.' if measured and optimized else
                             'No construction reference. Run Design first.' if measured else
                             'No measurement. Run Measure to compare with the construction model.' if optimized else
                             'Run Design and Measure to compare the responses.')
        return state

    def restore_stage(self):
        state=self.project_states.get(self.stage, {})
        if self.stage=='Optimize' and not state:
            state=dict(self.project_states.get('Design', {}))
        if self.stage=='Build':
            design=self.project_states.get('Design', {})
            accepted=state.get('result')
            if not (accepted and accepted.get('accepted_model')):
                candidate=self.project_states.get('Optimize', {}).get('result')
                accepted=(dict(candidate, model=candidate['accepted_model'],
                               label='Optimized Model', status='Accepted optimized design')
                          if candidate and candidate.get('accepted_model') else None)
            state=dict(state,result=accepted if accepted and accepted.get('accepted_model') else design.get('result'))
        if self.stage=='Measure':
            state=self.measure_workspace(state)
            self.project_states['Measure']=state
        if self.stage in ('Compare','Tune'):
            state=self.compare_workspace()
        if self.stage=='Tune':
            state=dict(state)
            state['references']=dict(state.get('references', {}))
        self.restore_dut_workspace(self.antenna_project.name if self.antenna_project else '',state,project=True)
        self.update_mode_layout()
        if self.stage=='Optimize': self.refresh_optimizer_rows()
        if self.stage=='Build': self.refresh_build_dimensions()
        if self.stage=='Tune':
            self.refresh_tune_panel()
            self.schedule_tune_sensitivity()

    def change_stage(self):
        requested=self.stage_choice.get()
        if self.worker is not None:
            self.stage_choice.set(self.stage); return
        if requested==self.stage: return
        self.capture_stage()
        if self.stage == 'Build' and not self.confirm_build_departure():
            self.stage_choice.set(self.stage)
            return
        if requested == 'Build' and not self.confirm_build_transition():
            self.stage_choice.set(self.stage)
            return
        self.stage = requested
        self.restore_stage()
        # Persist both the outgoing snapshot and the newly selected work area.
        # Keep the in-memory state if saving fails, so the user can retry Save.
        if self.antenna_project is not None:
            if not self.save_antenna_project():
                self.status.set('Project autosave failed - changes retained in memory; retry Save')

    def change_mode(self):
        target=self.mode_choice.get()
        if self.worker is not None or self.mode.get().startswith(target):
            self.mode_choice.set(self.mode.get()[:3]); return
        if target=='S11':
            if not self.save_dut_workspace(): self.mode_choice.set('S21'); return
            self.mode.set('S11 - Reflection (A)')
            if self.antenna_project is None and self._last_antenna_project:
                if self.load_antenna_project(self._last_antenna_project,quiet=True): return
            self.raw_dir=self.antenna_project/'measurements' if self.antenna_project else self._global_raw_dir
            self.restore_stage()
        else:
            if self.antenna_project and not self.save_antenna_project(): self.mode_choice.set('S11'); return
            self.mode.set('S21 - Transmission (B)'); self.raw_dir=self._global_raw_dir
            self.restore_dut_workspace(self._active_dut,{})
            self.restore_startup_workspace(); self.update_mode_layout()
        self.save_settings()

    def new_antenna_project(self):
        if self.worker is not None:
            return

        # The last selected project is already remembered in settings.json.
        # Use its parent, not the project directory itself, for new projects.
        base = Path.home() / 'vna2180'
        previous = self.antenna_project or self._last_antenna_project
        if previous:
            candidate = Path(previous).expanduser().parent
            if candidate.is_dir():
                base = candidate

        dialog = tk.Toplevel(self)
        dialog.title('New Antenna Project')
        dialog.transient(self)
        dialog.resizable(True, False)
        dialog.minsize(540, 0)
        panel = ttk.Frame(dialog, padding=18)
        panel.pack(fill='both', expand=True)
        panel.columnconfigure(0, weight=1)

        name = tk.StringVar(master=dialog)
        location = tk.StringVar(master=dialog, value=str(base))
        preview = tk.StringVar(master=dialog)
        feedback = tk.StringVar(master=dialog)

        ttk.Label(panel, text='Create a new antenna project',
                  style='Heading.TLabel').grid(row=0, column=0, sticky='w')
        ttk.Label(panel, text='Enter a name and choose where to keep the project.\n'
                  'The application will create its folder and open Design.',
                  justify='left').grid(row=1, column=0, sticky='w', pady=(4, 14))
        ttk.Label(panel, text='Project name').grid(row=2, column=0, sticky='w')
        name_entry = ttk.Entry(panel, textvariable=name)
        name_entry.grid(row=3, column=0, sticky='ew', pady=(3, 3))
        ttk.Label(panel, text='For example: FanDipole80m40m',
                  foreground='#64748b').grid(row=4, column=0, sticky='w', pady=(0, 12))
        ttk.Label(panel, text='Project location (parent folder)').grid(row=5, column=0, sticky='w')
        folder_row = ttk.Frame(panel)
        folder_row.grid(row=6, column=0, sticky='ew', pady=(3, 12))
        folder_row.columnconfigure(0, weight=1)
        ttk.Entry(folder_row, textvariable=location).grid(row=0, column=0, sticky='ew')

        def browse():
            try:
                initial = Path(location.get().strip()).expanduser()
                while not initial.is_dir() and initial != initial.parent:
                    initial = initial.parent
                if not initial.is_dir() or not initial.is_absolute():
                    initial = Path.home()
            except (OSError, ValueError, RuntimeError):
                initial = Path.home()
            selected = filedialog.askdirectory(parent=dialog,
                title='Choose project location', initialdir=str(initial), mustexist=True)
            if selected:
                location.set(selected)

        ttk.Button(folder_row, text='Browse...', command=browse).grid(row=0, column=1, padx=(8, 0))
        ttk.Label(panel, text='New project folder').grid(row=7, column=0, sticky='w')
        ttk.Label(panel, textvariable=preview, wraplength=500, justify='left',
                  relief='sunken', padding=8).grid(row=8, column=0, sticky='ew', pady=(3, 6))
        ttk.Label(panel, textvariable=feedback, wraplength=500, justify='left').grid(
            row=9, column=0, sticky='w', pady=(0, 12))
        ttk.Separator(panel).grid(row=10, column=0, sticky='ew', pady=(0, 10))
        buttons = ttk.Frame(panel)
        buttons.grid(row=11, column=0, sticky='e')

        def destination():
            text = name.get().strip()
            parent_text = location.get().strip()
            if not text:
                raise ValueError('Enter a project name.')
            if text in ('.', '..') or '/' in text or '\\' in text or '\x00' in text:
                raise ValueError('Enter a name, not a folder path.')
            if not parent_text:
                raise ValueError('Choose a project location.')
            parent = Path(parent_text).expanduser()
            if not parent.is_absolute():
                raise ValueError('Enter an absolute folder path or use Browse.')
            parent = parent.resolve()
            path = parent / text
            if parent.exists() and not parent.is_dir():
                raise ValueError('Project location must be a folder.')
            if path.exists() or path.is_symlink():
                raise ValueError('This project folder already exists. Use Select to open it.')
            return path

        def refresh(*_):
            try:
                text = name.get().strip() or '<project name>'
                parent = Path(location.get().strip()).expanduser()
                preview.set(str(parent / text))
                path = destination()
                feedback.set('The project folder will be created automatically.' if path.parent.is_dir()
                             else 'The location and project folders will be created automatically.')
                create_button.state(['!disabled'])
            except (OSError, ValueError, RuntimeError) as exc:
                feedback.set(str(exc))
                create_button.state(['disabled'])

        def create():
            if self.worker is not None:
                return
            try:
                path = destination()
                path.parent.mkdir(parents=True, exist_ok=True)
                path.mkdir(exist_ok=False)
            except (OSError, ValueError, RuntimeError) as exc:
                feedback.set(str(exc))
                return
            if not self.load_antenna_project(path):
                # Remove only an empty folder created by this attempt. Never
                # remove existing files or partially initialized project data.
                try:
                    path.rmdir()
                except OSError:
                    pass
                refresh()
                feedback.set('Project could not be opened. Check the preceding error.')
                return
            dialog.destroy()
            if self.save_antenna_project():
                self.status.set(f'Project created: {path.name} - import a NEC model in Design')

        ttk.Button(buttons, text='Cancel', command=dialog.destroy).pack(side='left', padx=(0, 8))
        create_button = ttk.Button(buttons, text='Create Project', command=create,
                                   style='Run.TButton')
        create_button.pack(side='left')
        name.trace_add('write', refresh)
        location.trace_add('write', refresh)
        refresh()
        dialog.bind('<Escape>', lambda _: dialog.destroy())
        dialog.bind('<Return>', lambda _: create_button.invoke())
        dialog.protocol('WM_DELETE_WINDOW', dialog.destroy)
        dialog.update_idletasks()
        x = max(0, self.winfo_rootx() + (self.winfo_width() - dialog.winfo_reqwidth()) // 2)
        y = max(0, self.winfo_rooty() + (self.winfo_height() - dialog.winfo_reqheight()) // 2)
        dialog.geometry(f'+{x}+{y}')
        dialog.grab_set()
        name_entry.focus_set()
        self.wait_window(dialog)

    def open_antenna_project(self):
        initial=self.antenna_project or Path.home()/'vna2180'
        path=filedialog.askdirectory(parent=self,title='Select antenna project folder',initialdir=str(initial if initial.is_dir() else Path.home()),mustexist=True)
        if path and self.load_antenna_project(path): self.save_settings()

    def load_antenna_project(self,path,quiet=False,reload=False):
        if self.worker is not None: return False
        try:
            project=Path(path).expanduser().resolve()
            if not project.is_dir(): raise ValueError('Project folder does not exist.')
            doc_path=project/'project.json'
            document=json.loads(doc_path.read_text(encoding='utf-8'),object_hook=_workspace_decode) if doc_path.exists() else {}
            if not isinstance(document,dict): raise ValueError('Invalid project.json')
            ui=document.get('vna2180_gui',{})
            if not isinstance(ui,dict) or ui.get('version',1)!=1: raise ValueError('Unsupported project GUI state')
            states=ui.get('stages',{}); edits=ui.get('model_edits',{})
            opt_settings=ui.get('optimizer_settings',{})
            if not isinstance(opt_settings,dict) or any(not isinstance(x,dict) for x in opt_settings.values()): raise ValueError('Invalid optimizer settings')
            if not isinstance(states,dict) or not isinstance(edits,dict): raise ValueError('Invalid project state')
            for state in states.values(): self.validate_workspace_state(state)
            if any(not isinstance(values,dict) for values in edits.values()): raise ValueError('Invalid model edits')
            models=sorted(p.name for p in (project/'models').glob('*.nec') if p.is_file())
            name=ui.get('model','') or Path(document.get('activeModel') or '').name
            if name not in models: name=next((n for n in models if n.endswith('_initial.nec') or n=='initial.nec'),models[0] if models else '')
            model=VNANEC(project/'models'/name) if name else None
            if not reload and self.antenna_project==project: return True
            if not reload and self.antenna_project and not self.save_antenna_project(): return False
            for folder in ('models','measurements','simulations','calibration','documentation','history'): (project/folder).mkdir(exist_ok=True)
        except Exception as exc:
            if quiet: self.nec_status.set(f'Previous project could not be opened: {exc}')
            else: messagebox.showerror('Antenna project',str(exc),parent=self)
            return False
        self.antenna_project=project; self._last_antenna_project=str(project)
        self.antenna_calibration_root()  # common directory for sibling antenna projects
        if not ui.get('compare_tune_split') and 'Tune' in states:
            states = dict(states); states['Compare'] = states.pop('Tune')
        self.project_document=document; self.project_states=states; self.model_edits=edits
        self.nec_performance = ui.get('nec_performance', {}) if isinstance(ui.get('nec_performance', {}), dict) else {}
        self.as_built = ui.get('as_built', {}) if isinstance(ui.get('as_built', {}), dict) else {}
        self.tuning = {}
        self.optimizer_settings=opt_settings; self._opt_model_name=None
        self.raw_dir=project/'measurements'; self.project_name.set(project.name)
        self.stage=ui.get('stage','Design'); self.stage='Compare' if self.stage=='Tune' and not ui.get('compare_tune_split') else self.stage; self.stage=self.stage if self.stage in ('Design','Optimize','Build','Measure','Compare','Tune') else 'Design'
        self.nec_selector['values']=models; self.display_nec_model(model)
        sweep=ui.get('sweep')
        if isinstance(sweep,list) and len(sweep)==3:
            for var,v in zip((self.nec_start,self.nec_stop,self.nec_step),sweep): var.set(v)
        self.restore_stage(); return True

    def save_antenna_project(self):
        if self.worker is not None: return False
        if self.antenna_project is None:
            messagebox.showerror('Save project','Select or create an antenna project first.',parent=self); return False
        try:
            self.capture_stage()
            doc=dict(self.project_document)
            doc.setdefault('schemaVersion',1); doc.setdefault('name',self.antenna_project.name)
            doc['activeModel']='models/'+self.nec_model.necFile.name if self.nec_model else None
            doc['stage']=self.stage.lower()
            doc['vna2180_gui']=dict(version=1,compare_tune_split=True,nec_performance=self.nec_performance,as_built=self.as_built,stage=self.stage,stages=self.project_states,model_edits=self.model_edits,optimizer_settings=self.optimizer_settings,model=self.nec_model_name.get(),sweep=[v.get() for v in (self.nec_start,self.nec_stop,self.nec_step)])
            _write_workspace_json(self.antenna_project/'project.json',doc); self.project_document=doc
            self.save_settings(); self.status.set(f'Project saved: {self.antenna_project.name}'); return True
        except Exception as exc:
            messagebox.showerror('Save project',str(exc),parent=self); return False

    def reload_antenna_project(self):
        if self.antenna_project and messagebox.askyesno('Reload project','Discard changes since last project save?',parent=self):
            self.load_antenna_project(self.antenna_project,reload=True)

    def refresh_nec_selector(self):
        # Models may have been copied into the project outside the application.
        folder = self.antenna_project / 'models' if self.antenna_project else None
        self.nec_selector['values'] = (sorted(p.name for p in folder.glob('*.nec') if p.is_file())
                                       if folder is not None else [])

    def import_nec_model(self):
        if not self.antenna_project: messagebox.showerror('NEC model','Select or create a project first.',parent=self); return
        path=filedialog.askopenfilename(parent=self, title='Import or open NEC model',
                                        initialdir=str(self.antenna_project/'models'),
                                        filetypes=[('NEC models','*.nec')])
        if not path: return
        import shutil
        try:
            source=Path(path); VNANEC(source); dest=self.antenna_project/'models'/source.name
            if source.resolve()!=dest.resolve():
                if dest.exists(): raise ValueError('A model with that name already exists.')
                shutil.copy2(source,dest)
            self.stash_design(); self.nec_selector['values']=sorted(p.name for p in dest.parent.glob('*.nec')); self.display_nec_model(VNANEC(dest))
        except Exception as exc: messagebox.showerror('Import model',str(exc),parent=self)

    def select_nec_model(self,event=None):
        if self.antenna_project is None: return
        try: model=VNANEC(self.antenna_project/'models'/self.nec_model_name.get())
        except Exception as exc:
            self.nec_model_name.set(self.nec_model.necFile.name if self.nec_model else ''); messagebox.showerror('NEC model',str(exc),parent=self); return
        self.stash_design(); self.display_nec_model(model)

    def display_nec_model(self,model):
        for w in self.parameter_frame.winfo_children():
            if w in self.controls: self.controls.remove(w)
            w.destroy()
        self.stash_optimizer()
        self.nec_model=model; self.nec_entries={}
        self.nec_model_name.set(model.necFile.name if model else '')
        if model is None:
            self.nec_status.set('Import or select a NEC model.'); self.refresh_optimizer_rows(); return
        remembered=self.model_edits.get(model.necFile.name,{})
        for parameter in model.parameters.values():
            ttk.Label(self.parameter_frame,text=f'{parameter.label} ({parameter.unit})').pack(anchor='w')
            var=tk.StringVar(value=remembered.get(parameter.name,repr(parameter.initial)))
            w=ttk.Entry(self.parameter_frame,textvariable=var); w.pack(fill='x',pady=(0,4)); self.controls.append(w); self.nec_entries[parameter.name]=var
        for line in model.renderModel().splitlines():
            fields=line.split()
            if fields[:2]==['FR','0'] and len(fields)==7:
                n=int(fields[2]); start=float(fields[5]); step=float(fields[6]); self.nec_start.set(f'{start:g}'); self.nec_stop.set(f'{start+(n-1)*step:g}'); self.nec_step.set(f'{step:g}'); break
        self.nec_status.set(f'{len(model.parameters)} tunable parameters discovered.')
        self.refresh_optimizer_rows()

    def geometry_model_and_values(self):
        """Resolve the model and parameter snapshot appropriate to this pane."""
        if not self.antenna_project:
            raise ValueError('Select or create an antenna project first.')
        if self.stage == 'Design':
            if self.nec_model is None:
                raise ValueError('Import or select a NEC model in Design first.')
            return self.nec_model, {name: float(var.get()) for name, var in self.nec_entries.items()}
        if self.stage not in ('Optimize', 'Build'):
            raise ValueError('Geometry is available in Design, Optimize and Build.')
        trace = self.result
        if not trace or trace.get('source') != 'NEC':
            raise ValueError('Run Optimize first.' if self.stage == 'Optimize' else
                             'Run Design first to establish the construction model.')
        if self.stage == 'Optimize' and not trace.get('optimization'):
            raise ValueError('Run Optimize first to obtain an optimized model.')
        # The accepted file is preferred if one was saved. Otherwise render
        # the original model using the exact parameter values of this trace.
        name = trace.get('accepted_model') or trace.get('model')
        if not name or Path(name).name != name:
            raise ValueError('The simulation does not identify a valid NEC model file.')
        model = VNANEC(self.antenna_project / 'models' / name)
        values = trace.get('parameters')
        if not isinstance(values, dict) or set(values) != set(model.parameters):
            raise ValueError('The saved simulation does not contain the complete model parameters.')
        return model, dict(values)

    def view_nec_geometry(self):
        """Open a rendered numerical NEC deck without starting a VNA worker."""
        if self.worker is not None:
            return
        import shutil
        import subprocess
        import tempfile
        work = None
        try:
            model, values = self.geometry_model_and_values()
            executable = shutil.which('xnec2c')
            if executable is None:
                raise RuntimeError('xnec2c is not installed or is not on PATH.\n'
                                   'Install it with: sudo apt install xnec2c')
            text = model.renderModel(values)
            work = Path(tempfile.mkdtemp(prefix='vna_geometry_'))
            path = work / (model.necFile.stem + '_' + self.stage + '.nec')
            path.write_text(text, encoding='utf-8')
            viewer = subprocess.Popen([executable, '-i', str(path)], cwd=work,
                                      start_new_session=True)
        except Exception as exc:
            if work is not None:
                shutil.rmtree(work, ignore_errors=True)
            messagebox.showerror('View Geometry', str(exc), parent=self)
            return

        # Retain the deck for the lifetime of the independent viewer. Reap
        # the child and remove its temporary files without touching Tk.
        def cleanup():
            viewer.wait()
            shutil.rmtree(work, ignore_errors=True)
        threading.Thread(target=cleanup, daemon=True).start()

    def run_nec(self):
        if self.worker is not None or self.nec_model is None: return
        try:
            values={k:float(v.get()) for k,v in self.nec_entries.items()}
            start,stop,step=(float(v.get()) for v in (self.nec_start,self.nec_stop,self.nec_step))
            if not np.isfinite([start,stop,step]).all() or not (0<start<=stop and step>0): raise ValueError('Invalid NEC sweep')
            count=int(np.floor((stop-start)/step+1e-8))+1
            if count>20000: raise ValueError('NEC sweep limited to 20,000 points')
            model=self.nec_model; model.renderModel(values)
            span=(start,start+(count-1)*step); project=self.antenna_project
        except Exception as exc: messagebox.showerror('NEC settings',str(exc),parent=self); return
        def work():
            df=model.simulate(values,start_MHz=start,step_MHz=step,count=count,cancel=self.cancel)
            self.check_stop()
            path=project/'simulations'/('NEC_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'.csv')
            df.to_csv(path,index=False)
            self.events.put(('result',dict(df=df,port='A',source='NEC',model=model.necFile.name,parameters=values,span=span,ham_bands=self.load_ham_bands(*span),label='NEC: '+model.necFile.name,status='Saved '+path.name,simulation_path=str(path))))
        self.launch(work, nec_operation='NEC Design sweep', nec_model=model)

    def build_band_analysis(self, parent):
        self.band_panel = ttk.LabelFrame(parent, text='Amateur band analysis', padding=5)
        header = ttk.Frame(self.band_panel)
        header.pack(fill='x')
        ttk.Label(header, text='SWR bandwidth limit:').pack(side='left')
        threshold = ttk.Entry(header, textvariable=self.swr_threshold, width=7)
        threshold.pack(side='left', padx=4)
        threshold.bind('<Return>', lambda event: self.apply_swr_threshold())
        ttk.Button(header, text='Apply', command=self.apply_swr_threshold).pack(side='left')
        ttk.Label(header, textvariable=self.band_analysis_status,
                  wraplength=620, justify='left').pack(side='left', padx=8)
        table = ttk.Frame(self.band_panel)
        table.pack(fill='x')
        columns = ('band', 'min_f', 'min_swr', 'edge_lo', 'edge_hi',
                   'bw_lo', 'bw_hi', 'bw', 'status')
        self.band_table = ttk.Treeview(table, columns=columns, show='headings', height=4)
        headings = ('Band', 'Min MHz', 'Min SWR', 'Low edge SWR', 'High edge SWR',
                    'BW low MHz', 'BW high MHz', 'BW kHz', 'Coverage / BW')
        widths = (105, 88, 70, 95, 95, 90, 90, 87, 175)
        for col, heading, width in zip(columns, headings, widths):
            self.band_table.heading(col, text=heading)
            self.band_table.column(col, width=width, minwidth=60,
                                   anchor='w' if col in ('band', 'status') else 'e',
                                   stretch=(col == 'status'))
        ys = ttk.Scrollbar(table, orient='vertical', command=self.band_table.yview)
        xs = ttk.Scrollbar(table, orient='horizontal', command=self.band_table.xview)
        self.band_table.configure(yscrollcommand=ys.set, xscrollcommand=xs.set)
        self.band_table.grid(row=0, column=0, sticky='nsew')
        ys.grid(row=0, column=1, sticky='ns')
        xs.grid(row=1, column=0, sticky='ew')
        table.columnconfigure(0, weight=1)

    def apply_swr_threshold(self, redraw=True):
        try:
            value = float(self.swr_threshold.get())
            if not np.isfinite(value) or value <= 1.0:
                raise ValueError('SWR limit must exceed 1')
        except ValueError:
            self.swr_threshold.set(str(self._swr_threshold))
            if redraw:
                messagebox.showerror('SWR bandwidth', 'Enter a finite SWR limit greater than 1.', parent=self)
            return
        self._swr_threshold = value
        if redraw:
            self.refresh_band_analysis(live=self._result_is_live)

    @staticmethod
    def analyze_ham_bands(df, bands, threshold=2.0):
        """Analyze piecewise-linear SWR over each band, without extrapolation.

        BW is the contiguous below-limit interval containing the in-band
        minimum. It may extend beyond the band. Missing samples terminate
        intervals; incomplete bandwidths are lower bounds, not exact values.
        """
        if not np.isfinite(threshold) or threshold <= 1:
            raise ValueError('SWR threshold must exceed 1')
        f = df['freq_MHz'].to_numpy(dtype=float)
        y = df['SWR'].to_numpy(dtype=float)
        finite_f = np.isfinite(f)
        f, y = f[finite_f], y[finite_f]
        order = np.argsort(f, kind='stable')
        f, y = f[order], y[order]
        # Processed sweeps normally have one value per frequency. If duplicates
        # occur, use their median only when every value is valid.
        if len(f) and np.any(np.diff(f) == 0):
            unique, first, counts = np.unique(f, return_index=True, return_counts=True)
            y = np.array([np.median(y[i:i+n]) if np.all(np.isfinite(y[i:i+n]) & (y[i:i+n] >= 1))
                          else np.nan for i, n in zip(first, counts)])
            f = unique
        steps = np.diff(f)
        nominal = np.median(steps) if len(steps) else np.inf
        valid = np.isfinite(y) & (y >= 1.0)
        idx = np.flatnonzero(valid)
        cuts = np.flatnonzero((np.diff(idx) != 1) |
                             (np.diff(f[idx]) > 1.5 * nominal)) + 1
        segments = [(f[g], y[g]) for g in np.split(idx, cuts) if len(g)]
        rows = []
        for name, lo, hi in bands:
            row = dict(band=name, start_MHz=lo, stop_MHz=hi, min_f=None,
                       min_swr=None, edge_lo=None, edge_hi=None, bw_lo=None,
                       bw_hi=None, bw_kHz=None, lo_cross=False, hi_cross=False,
                       complete_band=False, status='No valid data')
            best = None
            for sf, sy in segments:
                if sf[0] <= lo <= sf[-1]:
                    row['edge_lo'] = float(np.interp(lo, sf, sy))
                if sf[0] <= hi <= sf[-1]:
                    row['edge_hi'] = float(np.interp(hi, sf, sy))
                if sf[0] <= lo and sf[-1] >= hi:
                    row['complete_band'] = True
                a, b = max(lo, sf[0]), min(hi, sf[-1])
                if a > b:
                    continue
                # Include interpolated band boundaries, even if no acquired
                # frequency falls inside a narrow amateur band.
                inside = (sf > a) & (sf < b)
                cf = np.r_[a, sf[inside], b]
                cy = np.r_[np.interp(a, sf, sy), sy[inside], np.interp(b, sf, sy)]
                j = int(np.argmin(cy))
                candidate = (float(cy[j]), float(cf[j]), sf, sy)
                if best is None or candidate[0] < best[0]:
                    best = candidate
            if best is None:
                rows.append(row)
                continue
            minimum, center, sf, sy = best
            row.update(min_f=center, min_swr=minimum)
            coverage = '' if row['complete_band'] else 'Partial/gapped band; '
            if minimum > threshold:
                row['status'] = coverage + 'Above limit'
                rows.append(row)
                continue
            # Locate the contiguous passing interval, including an interpolated
            # minimum at a band edge. Walk toward the first failing sample.
            def boundary(direction):
                if direction < 0:
                    indices = range(int(np.searchsorted(sf, center, side='left')) - 1, -1, -1)
                else:
                    indices = range(int(np.searchsorted(sf, center, side='right')), len(sf))
                x0, y0 = center, minimum
                for k in indices:
                    x1, y1 = float(sf[k]), float(sy[k])
                    if y1 > threshold:
                        return x0 + (x1 - x0) * (threshold - y0) / (y1 - y0), True
                    x0, y0 = x1, y1
                return x0, False
            low, lc = boundary(-1)
            high, hc = boundary(1)
            row.update(bw_lo=low, bw_hi=high, bw_kHz=max(0., (high-low)*1000),
                       lo_cross=lc, hi_cross=hc,
                       status=coverage + ('Complete BW' if lc and hc else 'BW lower bound'))
            rows.append(row)
        return rows

    def refresh_band_analysis(self, live=False):
        if self._optimizer_running and self.stage == 'Optimize':
            if not self.band_panel.winfo_manager():
                self.band_panel.pack(side='bottom', fill='x', pady=(4,0), before=self.canvas.get_tk_widget())
            self.band_table.delete(*self.band_table.get_children())
            self.band_analysis_rows = []
            self.band_analysis_status.set('Optimization in progress - awaiting final simulation.')
            return
        if not self.result or self.result['port'] != 'A':
            self.band_panel.pack_forget()
            self.band_analysis_rows = []
            self._band_analysis_live = False
            return
        if not self.band_panel.winfo_manager():
            self.band_panel.pack(side='bottom', fill='x', pady=(4, 0),
                                 before=self.canvas.get_tk_widget())
        if live and self._band_analysis_live:
            return
        self._band_analysis_live = live
        children = self.band_table.get_children()
        if children:
            self.band_table.delete(*children)
        self.band_analysis_rows = []
        if live:
            self.band_analysis_status.set('Measuring... analysis after sweep')
            return
        bands = self.result.get('ham_bands', ())
        if not bands:
            self.band_analysis_status.set('No configured bands overlap this sweep')
            return
        rows = self.analyze_ham_bands(self.display_df(self.result), bands, self._swr_threshold)
        self.band_analysis_rows = rows
        plane = (' | Loss corrected' if self.port_extension_active(self.result)
                 and self.port_extension_loss_enabled.get()
                 and self._port_extension_loss_db > 0 else '')
        self.band_analysis_status.set(f'{self._swr_threshold:g}:1 BW | Interpolated edges/crossings; - = unavailable{plane}')
        def fmt(value, digits):
            return '-' if value is None else f'{value:.{digits}f}'
        for row in rows:
            low = fmt(row['bw_lo'], 6)
            high = fmt(row['bw_hi'], 6)
            bw = fmt(row['bw_kHz'], 2)
            if row['bw_kHz'] is not None:
                if not row['lo_cross']:
                    low = '<= ' + low
                if not row['hi_cross']:
                    high = '>= ' + high
                if not (row['lo_cross'] and row['hi_cross']):
                    bw = '>= ' + bw
            self.band_table.insert('', 'end', values=(row['band'],
                fmt(row['min_f'], 6), fmt(row['min_swr'], 3),
                fmt(row['edge_lo'], 3), fmt(row['edge_hi'], 3),
                low, high, bw, row['status']))

    def antenna_calibration_root(self):
        """Shared Port A calibration store beside the antenna project folders.

        A project remains usable if its parent is not writable; in that case
        retain the existing project-local calibration store.
        """
        if not self.antenna_project:
            return self.cal_dir
        root = self.antenna_project.parent / 'calibration'
        try:
            root.mkdir(exist_ok=True)
            return root
        except OSError:
            return self.antenna_project / 'calibration'

    @classmethod
    def complete_calibration(cls, port, folder):
        return all(p.is_file() for p in cls.cal_files(port, Path(folder)))

    @classmethod
    def latest_calibration(cls, root, port='A'):
        """Find complete sets at the root or one profile directory below it.

        Never combine standards from different profiles. Rank by the oldest
        standard's modification time so a partial update cannot outrank a
        newer complete set solely because one file changed.
        """
        root = Path(root)
        try:
            folders = [root, *(p for p in root.iterdir()
                               if p.is_dir() and not p.name.startswith('.'))]
        except OSError:
            folders = [root]
        candidates = []
        for folder in folders:
            try:
                files = cls.cal_files(port, folder)
                if all(p.is_file() for p in files):
                    candidates.append((min(p.stat().st_mtime_ns for p in files),
                                       str(folder), folder))
            except OSError:
                continue
        return max(candidates)[2] if candidates else None

    def find_antenna_calibration(self, preferred=None):
        root = self.antenna_calibration_root()
        # Preserve a previously chosen complete set, including external or
        # historical profiles. Do not silently replace it when others appear.
        if preferred is not None and self.complete_calibration('A', preferred):
            return Path(preferred)
        local = self.antenna_project / 'calibration'
        return (self.latest_calibration(local) or
                self.latest_calibration(root) or root)

    def refresh_cal(self):
        a = self.complete_calibration('A', self.cal_dir)
        b = self.complete_calibration('B', self.cal_dir)
        if self.mode.get().startswith('S11') and self.antenna_project:
            root = self.antenna_calibration_root()
            kind = 'Project-local store (shared folder unavailable)' if root == self.antenna_project / 'calibration' else 'Shared calibration store'
            self.cal_status.set(f'A / OSL: {"files present" if a else "not loaded"}\n'
                                f'Selected: {self.cal_dir}\n{kind}: {root}')
        else:
            self.cal_status.set(f'A / OSL: {"files present" if a else "not loaded"}\nB / THRU: {"files present" if b else "not loaded"}\n{self.cal_dir}')

    def select_cal(self):
        initial = self.cal_dir
        antenna = self.mode.get().startswith('S11') and self.antenna_project is not None
        if antenna:
            root = self.antenna_calibration_root()
            local = self.antenna_project / 'calibration'
            if not initial.is_dir() or not any(initial.resolve().is_relative_to(p.resolve()) for p in (root, local)):
                initial = root
        d = filedialog.askdirectory(parent=self, title='Select calibration folder',
                                    initialdir=str(initial), mustexist=True)
        if d:
            chosen = Path(d)
            if antenna:
                # Selecting the store itself also works when its files are
                # in timestamped profile directories.
                found = (chosen if self.complete_calibration('A', chosen)
                         else self.latest_calibration(chosen))
                if found is None:
                    messagebox.showerror('Calibration', 'No complete Port A OPEN / SHORT / LOAD set in this folder.', parent=self)
                    return
                chosen = found
            self.cal_dir = chosen
            self.refresh_cal()
            if antenna and self.stage == 'Measure':
                self.save_antenna_project()

    def settings(self):
        if self.mode.get().startswith('S11') and not self.antenna_project:
            raise ValueError('Select or create an antenna project first.')
        a,b,d = (float(x.get()) for x in (self.start,self.stop,self.step))
        n = int(self.avg.get()); amp = int(self.amp.get())
        port = 'B' if self.mode.get().startswith('S21') else 'A'
        freq = build_frequency_grid(a,b,d,n,amp)
        if port == 'A' and self.antenna_project:
            self.cal_dir = self.find_antenna_calibration(self.cal_dir)
            self.refresh_cal()
        return dict(port=port,device=self.port.get().strip(),freq=freq,navg=n,gain=0 if self.gain.get()=='Auto' else (5 if self.gain.get().startswith('Low') else 6),amplitude=amp,label=self.label.get().strip() or 'DUT',cal_dir=self.cal_dir,continuous=self.continuous.get())

    def nec_progress_event(self, kind, data):
        self.events.put(('nec_'+kind,data))

    def update_nec_progress(self):
        active = self._nec_active_sweep
        if not active or self._nec_started is None: return
        now = time.monotonic()
        elapsed = max(0., now-active['started'])
        total_elapsed = max(0., now-self._nec_started)
        stats = self.nec_performance.get(active['model'], {})
        count = active['count']
        bucket = 'short' if count<=25 else 'medium' if count<=150 else 'long'
        rate = stats.get('rates',{}).get(bucket,stats.get('seconds_per_point',0))
        prefix = self._nec_context or self._nec_operation
        if rate > 0 and np.isfinite(rate):
            estimate = count*rate
            percent = min(99., 100*elapsed/max(estimate,.001))
            self.progress['value'] = percent
            eta = max(0., estimate-elapsed)
            self.point_status.set(f'{prefix} | Sweep {percent:.0f}% est. ({count} pts) | Elapsed {total_elapsed:.1f} s | Sweep ETA '+(f'{eta:.1f} s' if elapsed<estimate else 'over estimate'))
        else:
            self.progress['value'] = 0
            self.point_status.set(f'{prefix} | {count} points | Elapsed {total_elapsed:.1f} s | Learning NEC speed')

    def launch(self, fn, *, nec_operation=None, nec_model=None):
        if self.worker is not None: return
        self.cancel.clear(); self.progress['value']=0; self.point_status.set('')
        self._calibration_saved = False
        self._nec_operation = nec_operation
        self._nec_started = time.monotonic() if nec_operation else None
        self._nec_active_sweep = None
        self._nec_context = ''
        self._nec_last_completed = None
        if nec_model is not None: nec_model.performance_callback = self.nec_progress_event
        for c in self.controls: c.state(['disabled'])
        self.stop_button.state(['!disabled']); self.status.set(nec_operation + ' in progress...' if nec_operation else 'Working...')
        def work():
            started = time.monotonic()
            outcome = 'complete'
            try: fn()
            except (Stopped, NECStopped):
                outcome = 'stopped'
                self.events.put(('status','Stopped - no additional complete frequency points saved'))
            except Exception as e:
                outcome = 'failed'
                self.events.put(('error',f'{type(e).__name__}: {e}'))
            finally:
                if nec_model is not None: nec_model.performance_callback = None
                terminal = (nec_operation, outcome, time.monotonic()-started) if nec_operation else None
                self.events.put(('done',terminal))
        self.worker = threading.Thread(target=work,daemon=False); self.worker.start()

    def _measurement_event(self, kind, data):
        self.events.put((kind,data))

    def request_stop(self):
        self.cancel.set(); self.status.set('Stopping after current operation...')

    def poll(self):
        try:
            while True:
                kind,data=self.events.get_nowait()
                if kind=='progress':
                    p,msg=data; self.progress['value']=p; self.point_status.set(msg)
                    if self._nec_started is not None: self._nec_context=msg
                elif kind=='status':
                    self.status.set(data)
                    if self.stage=='Optimize' and data.startswith('Stopped'): self.opt_status.set(data)
                elif kind=='optimizer_progress': self.opt_status.set(data)
                elif kind=='nec_start':
                    self._nec_active_sweep=data
                elif kind=='nec_complete':
                    key=data['model']; n=data['count']; seconds=data['elapsed']
                    old=self.nec_performance.get(key,{})
                    sample=seconds/n; prior=old.get('seconds_per_point',sample)
                    # Exponential smoothing prevents a single slow sweep dominating the estimate.
                    rate=.8*prior+.2*sample if old else sample
                    bucket = 'short' if n<=25 else 'medium' if n<=150 else 'long'
                    rates = dict(old.get('rates',{}))
                    rates[bucket] = .8*rates[bucket]+.2*sample if bucket in rates else sample
                    self.nec_performance[key]=dict(last_points=n,last_seconds=seconds,seconds_per_point=rate,rates=rates,
                        total_points=old.get('total_points',0)+n,total_seconds=old.get('total_seconds',0.)+seconds,
                        sweeps=old.get('sweeps',0)+1)
                    self._nec_active_sweep=None
                    self._nec_last_completed=(n,seconds)
                    self.point_status.set(f'{self._nec_context or self._nec_operation} | {n} pts in {seconds:.2f} s | {1000*sample:.1f} ms/pt')
                elif kind=='tune_sensitivity':
                    self.tuning['sensitivity'] = data
                    for n,col in zip(data['parameters'],np.asarray(data['matrix']).T):
                        self.tune_fields['rows'][n]['derivatives'].set(', '.join(f'{v:.8g}' for v in col))
                    self.tune_guidance.set('NEC sensitivities calculated. Calculate adjustments when ready.')
                    self.status.set('NEC sensitivities calculated successfully.')
                elif kind=='optimizer_result':
                    baseline, result = data
                    self.result=result; self._result_is_live=False
                    self.clean_optimizer_references(baseline)
                    self._delay_diagnostics=self._delay_diagnostics_result=None
                    self.refresh_references(); self.refresh_band_analysis()
                    self.opt_status.set(self.optimizer_summary(result['optimization']))
                    self.status.set(result['status'])
                elif kind in ('result','live'):
                    if self._delay_diagnostics_result is not data:
                        self._delay_diagnostics = self._delay_diagnostics_result = None
                    self.result = data
                    self._result_is_live = (kind == 'live')
                    self.status.set(data['status'])
                    self.draw_result(live=self._result_is_live)
                    self.refresh_band_analysis(live=self._result_is_live)
                elif kind=='prompt':
                    label,answer,reply=data
                    if self.cancel.is_set(): reply.append(False)
                    else: reply.append(messagebox.askokcancel('Port A calibration',f'Connect {label} to Port A, then press OK.',parent=self))
                    answer.set()
                elif kind=='cal_dir':
                    self.cal_dir=data; self.refresh_cal(); self.status.set('Calibration saved - selected new profile')
                    self._calibration_saved = True
                elif kind=='error':
                    self.status.set('Error - see dialog')
                    if self.stage=='Optimize': self.opt_status.set('Optimizer failed - '+data)
                    messagebox.showerror('VNA2180',data,parent=self)
                elif kind=='done':
                    self.worker=None
                    self._nec_active_sweep=None; self._nec_started=None
                    if self._optimizer_running:
                        self._optimizer_running=False
                        self.refresh_band_analysis()
                    for c in self.controls: c.state(['!disabled'])
                    self.stop_button.state(['disabled'])
                    self.update_optimizer_controls()
                    if data is not None:
                        operation, outcome, elapsed = data
                        if outcome == 'complete':
                            # Preserve the final evaluation count from Optimize,
                            # never the last in-progress parameter or probe label.
                            detail = self.point_status.get() if operation == 'Optimization' and float(self.progress['value']) == 100 else ''
                            self.progress['value'] = 100
                            if operation == 'NEC Design sweep' and getattr(self,'_nec_last_completed',None):
                                n,seconds=self._nec_last_completed
                                detail=f'{n} pts | {elapsed:.1f} s | {1000*seconds/n:.1f} ms/pt'
                            self.point_status.set(f'Complete | {detail}' if detail else f'{operation} complete | {elapsed:.1f} s')
                        else:
                            self.progress['value'] = 0
                            self.point_status.set(f'{operation} {outcome} | {elapsed:.1f} s')
                            if operation == 'NEC sensitivity calculation':
                                self.tune_guidance.set(f'NEC sensitivity calculation {outcome}. Use Calculate NEC sensitivities to retry.')
                    if self.mode.get().startswith('S11') and self.antenna_project and (data is not None or self.stage in ('Optimize','Tune') or (self.stage=='Measure' and getattr(self, '_calibration_saved', False))):
                        last_status=self.status.get()
                        if self.save_antenna_project(): self.status.set(last_status)
        except queue.Empty: pass
        self.update_nec_progress()
        self._poll_after_id = self.after(80,self.poll)

    def load_ham_bands(self, start_MHz, stop_MHz):
        """Read a fresh band table and retain bands overlapping this sweep.

        A per-user JSON file takes precedence over the supplied file next
        to vna_app.py. Keep the actual band edges for future band analysis.
        Missing or invalid configuration must not prevent a measurement.
        """
        user_file = self.settings_file.parent / 'ham_bands.json'
        default_file = Path(__file__).resolve().parent / 'ham_bands.json'
        path = user_file if user_file.exists() else default_file
        try:
            with path.open('r', encoding='utf-8') as f:
                config = json.load(f)
            if not isinstance(config, dict) or not isinstance(config.get('bands'), list):
                raise ValueError('Expected an object containing a bands list')

            bands = []
            for band in config['bands']:
                if not isinstance(band, dict):
                    raise ValueError('Each band must be an object')
                name = band['name']
                lo, hi = band['start_MHz'], band['stop_MHz']
                if (not isinstance(name, str) or not name.strip()
                        or type(lo) not in (int, float)
                        or type(hi) not in (int, float)
                        or not np.all(np.isfinite([lo, hi]))
                        or not 0 < lo < hi):
                    raise ValueError(f'Invalid band definition: {band}')
                if lo < stop_MHz and hi > start_MHz:
                    bands.append((name, float(lo), float(hi)))

            return tuple(sorted(bands, key=lambda band: band[1]))
        except (OSError, ValueError, KeyError, TypeError, OverflowError) as e:
            print(f'Ham band shading unavailable ({path}): {e}')
            return ()

    @staticmethod
    def ham_band_spans(bands, start_MHz, stop_MHz):
        """Clip shading to the sweep range without changing true band edges."""
        return tuple((name, max(lo, start_MHz), min(hi, stop_MHz))
                     for name, lo, hi in bands
                     if max(lo, start_MHz) < min(hi, stop_MHz))

    @staticmethod
    def shade_ham_bands(ax, bands):
        """Background rectangles: x in MHz, y spans the entire axes."""
        for name, lo, hi in bands:
            ax.axvspan(lo, hi, ymin=0, ymax=1,
                       facecolor='#69A9E9', alpha=0.20,
                       edgecolor='none', zorder=0.5,
                       label='_nolegend_')

    def run_sweep(self):
        try: s=self.settings()
        except Exception as e: messagebox.showerror('Sweep settings',str(e),parent=self); return
        self.launch(lambda: self.run_measurement(s,self.raw_dir,sweep_context=self.load_ham_bands))

    def calibrate(self,port):
        try: s=self.settings()
        except Exception as e: messagebox.showerror('Calibration settings',str(e),parent=self); return
        if port=='B':
            if not messagebox.askokcancel('THRU calibration','Connect a short cable from Port A to Port B.\nBoth gain configurations will be captured.',parent=self): return
            steps=[('THRU_1',5,1023),('THRU_2',6,256)]
            freq=np.array([k/1000 for k in range(5,100,5)]+[.1,.2,.4,.6,.8]+list(range(1,183)))
            navg=1
        else:
            if not messagebox.askokcancel('OSL calibration','Use the current sweep frequency grid for OPEN, SHORT and 50 ohm LOAD.\nA dialog will prompt for each standard.',parent=self): return
            steps=[('OPEN',5,1023),('SHORT',5,1023),('LOAD',5,1023)]; freq=s['freq']; navg=s['navg']
        old_dir=s['cal_dir']
        shared = port == 'A' and self.antenna_project is not None
        store = self.antenna_calibration_root() if shared else self.raw_dir
        def work():
            import tempfile, shutil
            with self.operation_lock(s['device']), tempfile.TemporaryDirectory(dir=store,prefix='.cal_') as temp:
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
                target=store/('cal_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
                if shared:
                    # Publish only after all standards have been captured and
                    # validated. Rename within the same filesystem atomically.
                    stage.rename(target)
                else:
                    shutil.copytree(stage,target)
                self.events.put(('cal_dir',target))
        self.launch(work)

    def open_raw(self):
        if self.mode.get().startswith('S11') and not self.antenna_project:
            messagebox.showerror('Open RAW','Select or create an antenna project first.',parent=self); return
        expected_port='A' if self.mode.get().startswith('S11') else 'B'
        p=filedialog.askopenfilename(parent=self, title='Open RAW sweep',
                                     initialdir=str(self.raw_dir),
                                     filetypes=[('VNA RAW','*.raw'),('All files','*')])
        if not p: return
        if expected_port == 'A' and self.antenna_project:
            self.cal_dir = self.find_antenna_calibration(self.cal_dir)
            self.refresh_cal()
        cal_dir=self.cal_dir; default_gain=5 if self.gain.get().startswith('Low') else 6
        def work():
            raw=VNARawIO().loadRaw(p)
            if raw.empty or raw['port'].nunique()!=1: raise RuntimeError('Expected one nonempty port sweep')
            port=str(raw['port'].iloc[0]); gain=default_gain
            if port != expected_port: raise RuntimeError('RAW port does not match the selected S11/S21 mode')
            ham_bands = ()
            if port == 'A':
                # The saved RAW file, not the current GUI sweep settings,
                # determines the range of the loaded measurement.
                f_raw = raw['freq_MHz'].to_numpy(dtype=float)
                f_raw = f_raw[np.isfinite(f_raw)]
                if len(f_raw):
                    ham_bands = self.load_ham_bands(float(f_raw.min()), float(f_raw.max()))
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
            self.events.put(('result',dict(df=df,port=port,label=Path(p).stem,status=f'Loaded {Path(p).name}',raw_path=str(Path(p).resolve()),cal_dir=str(cal_dir),raw_mtime=datetime.fromtimestamp(Path(p).stat().st_mtime).isoformat(),ham_bands=ham_bands)))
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
        ax.set_title('Smith chart - 50 ohm'); ax.set_axis_off()
        ax.text(-1,-.075,'Short',ha='center',fontsize=8); ax.text(1,-.075,'Open',ha='center',fontsize=8)
        ax.text(0,-.075,'50 ohm',ha='center',fontsize=8)

    def apply_manual_delay(self):
        self.apply_port_extension()
        self.port_extension_status.set(
            f'Manual delay: {self._port_extension_delay_ns:g} ns (one-way)\n'
            f'Phase offset: {self._port_extension_phase_deg:+g} deg (experimental).'
        )

    @staticmethod
    def cable_loss_estimate(delay_ns, vf, db_per_100ft):
        """Physical cable length and nominal one-way loss at 10 MHz."""
        length_m = delay_ns * 0.299792458 * vf
        length_ft = length_m / 0.3048
        return length_m, length_ft, length_ft * db_per_100ft / 100.0

    def update_cable_loss_entry(self):
        if hasattr(self, 'cable_loss_entry'):
            self.cable_loss_entry.state(['readonly' if self.cable_loss_from_specs.get() else '!readonly'])

    def apply_port_extension(self, redraw=True):
        """Apply one-way delay, constant phase offset and optional cable loss."""
        try:
            delay_ns = float(self.port_extension_ns.get())
            if not np.isfinite(delay_ns) or delay_ns < 0:
                raise ValueError('Invalid delay')
        except ValueError:
            # Retain the last valid delay, including when toggling the checkbox.
            delay_ns = self._port_extension_delay_ns
            self.port_extension_ns.set(str(delay_ns))
            if redraw:
                messagebox.showerror(
                    'Port extension',
                    'Enter a non-negative one-way delay in ns.',
                    parent=self
                )

        self._port_extension_delay_ns = delay_ns

        try:
            phase_deg = float(self.port_extension_phase_deg.get())
            if not np.isfinite(phase_deg) or not -360.0 <= phase_deg <= 360.0:
                raise ValueError('Invalid phase offset')
        except ValueError:
            phase_deg = self._port_extension_phase_deg
            self.port_extension_phase_deg.set(str(phase_deg))
            if redraw:
                messagebox.showerror(
                    'Port extension',
                    'Enter a phase offset between -360 and +360 degrees.',
                    parent=self
                )

        self._port_extension_phase_deg = phase_deg

        # Validate and retain applied DUT-local cable specifications.
        for variable, attr, is_valid, error in (
                (self.cable_vf, '_cable_vf', lambda v: 0 < v <= 1,
                 'Enter a velocity factor greater than 0 and no greater than 1.'),
                (self.cable_db_per_100ft, '_cable_db_per_100ft', lambda v: 0 <= v <= 100,
                 'Enter attenuation from 0 to 100 dB/100 ft at 10 MHz.')):
            try:
                value = float(variable.get())
                if not np.isfinite(value) or not is_valid(value):
                    raise ValueError(error)
            except ValueError:
                value = getattr(self, attr)
                variable.set(str(value))
                if redraw:
                    messagebox.showerror('Cable specifications', error, parent=self)
            setattr(self, attr, value)
        length_m, length_ft, estimated_loss = self.cable_loss_estimate(
            delay_ns, self._cable_vf, self._cable_db_per_100ft)
        self.cable_spec_status.set(
            f'Cable: {length_m:.2f} m ({length_ft:.1f} ft)\n'
            f'Estimated loss: {estimated_loss:.3f} dB @10 MHz')
        if self.cable_loss_from_specs.get():
            if np.isfinite(estimated_loss) and 0 <= estimated_loss <= 100:
                # Use full precision internally, even though UI readout is rounded.
                self.port_extension_loss_db.set(f'{estimated_loss:.6f}')
            else:
                # Fail safe rather than leave an invalid computed loss applied.
                self.cable_loss_from_specs.set(False)
                self.port_extension_loss_enabled.set(False)
                self.cable_spec_status.set('Estimated loss exceeds 100 dB or is invalid; correction disabled.')
                if redraw:
                    messagebox.showerror('Cable specifications', self.cable_spec_status.get(), parent=self)
        self.update_cable_loss_entry()

        try:
            loss_db = float(self.port_extension_loss_db.get())
            # A generous sanity bound also prevents numerical overflow.
            if not np.isfinite(loss_db) or not 0 <= loss_db <= 100:
                raise ValueError('Invalid cable loss')
        except ValueError:
            loss_db = self._port_extension_loss_db
            self.port_extension_loss_db.set(str(loss_db))
            if redraw:
                messagebox.showerror('Port extension',
                    'Enter a one-way cable loss from 0 to 100 dB at 10 MHz.', parent=self)
        self._port_extension_loss_db = (estimated_loss if self.cable_loss_from_specs.get() else loss_db)

        if redraw and self.result is not None and self.result['port'] == 'A':
            # Rebuild so stored reference traces are also transformed.
            self.plot_key = None
            self.draw_result(live=self._result_is_live)
            self.refresh_band_analysis(live=self._result_is_live)

    @staticmethod
    def estimate_port_extension(df, max_delay_ns=1000.0):
        return estimate_antenna_delay(df, max_delay_ns=max_delay_ns)

    def auto_port_extension(self, automatic=False):
        """Estimate delay from original S11; refresh loss if cable-spec mode is active."""
        self._delay_diagnostics = None
        self._delay_diagnostics_result = None
        try:
            if (self.stage != 'Compare' or self.result is None or self.result['port'] != 'A'
                    or self.result.get('source') == 'NEC' or self._result_is_live
                    or self.result.get('status', '').startswith('Stopped')):
                raise ValueError('Load or acquire a complete S11 sweep first.')
            diagnostic = self.estimate_port_extension(self.result['df'])
        except ValueError as e:
            self.port_extension_status.set(f'Auto delay: {e} Previous delay retained.')
            if not automatic:
                messagebox.showwarning('Auto delay', str(e), parent=self)
            return

        self._delay_diagnostics = diagnostic
        self._delay_diagnostics_result = self.result
        best = diagnostic['best']
        delay_ns = diagnostic['delay_ns']
        alternatives = [c for c in diagnostic['candidates'][1:] if c['misses']==0]
        single = diagnostic.get('mode') == 'single'
        close = [] if single else [c for c in alternatives if c['score'] <= best['score']+0.025]
        if single and diagnostic['ambiguous']:
            text = (f'Single-resonance delay ambiguous: {delay_ns:.3f} ns candidate; '
                    f'{diagnostic["ambiguity_reason"]}. Previous delay retained; see Delay details.')
            self.port_extension_status.set(text)
            if not automatic:
                messagebox.showwarning('Auto delay', text, parent=self)
            return
        if close:
            text = (f'Ambiguous delay: {delay_ns:.3f} ns or {close[0]["delay_ns"]:.3f} ns. '
                    'Previous delay retained; see Delay details and apply manually.')
            self.port_extension_status.set(text)
            if not automatic:
                messagebox.showwarning('Auto delay', text, parent=self)
            return

        self.port_extension_enabled.set(True)
        self.port_extension_ns.set(f'{delay_ns:.3f}')
        self.apply_port_extension(redraw=False)
        quality = 'Provisional' if diagnostic['provisional'] else 'Preferred'
        phase_note = ('\nWarning: nonzero phase offset retained; estimator assumes 0 deg.'
                      if self._port_extension_phase_deg != 0 else '')
        self.port_extension_status.set(
            f'{quality}: {delay_ns:.3f} ns (one-way)\n'
            f'{len(diagnostic["minima_MHz"])} minima | {len(best["crossings"])} crossings '
            f'({best["extras"]} extra)\n'
            + (f'Single-resonance fit RMS: {best["fit_rms"]:.4g}\n' if single else
               f'Landmark error: {best["objective"]:.4g}\n') +
            f'Search: 0-{diagnostic["search_limit_ns"]:g} ns; see Delay details.'
            + phase_note
        )
        self.plot_key = None
        if not automatic:
            self.draw_result()
            self.refresh_band_analysis(live=self._result_is_live)

    def show_delay_details(self):
        d = self._delay_diagnostics
        if d is None or self._delay_diagnostics_result is not self.result:
            messagebox.showinfo('Delay details', 'Run Auto delay on the current complete S11 sweep first.', parent=self)
            return
        win = tk.Toplevel(self)
        self._delay_windows = [w for w in self._delay_windows if w.winfo_exists()]
        self._delay_windows.append(win)
        win.title('Antenna-aware delay estimation')
        win.geometry('850x680')
        win.minsize(650, 500)
        best = d['best']
        txt = (f'Preferred: {best["delay_ns"]:.3f} ns  |  '
               f'Landmark-only best: {d["landmark_best"]["delay_ns"]:.3f} ns\n'
               'SWR minima (MHz): ' + ', '.join(f'{x:.3f}' for x in d['minima_MHz']) + '\n'
               'SWR maxima (MHz): ' + ', '.join(f'{x:.3f}' for x in d['maxima_MHz']) + '\n'
               'Heuristic ranking: missed transitions first, then phase error, extra crossings and crossing distance. '
               'Not an independent cable measurement.')
        single = d.get('mode') == 'single'
        if single:
            txt = (f'Candidate: {best["delay_ns"]:.3f} ns | Narrower window: {d["inner_delay_ns"]:.3f} ns\n'
                   f'SWR minimum: {d["minima_MHz"][0]:.3f} MHz | Complex fit RMS: {best["fit_rms"]:.5f}\n'
                   'Single-resonance series-RLC approximation; unknown attenuation fitted locally. '
                   'Phase objective below shows aliases, not fit scores. Estimate is provisional.\n'
                   + (('Ambiguous: '+d['ambiguity_reason']+'. Previous delay retained.') if d['ambiguous'] else 'Window consistency and separation checks passed.'))
        ttk.Label(win, text=txt, wraplength=780, justify='left', padding=8).pack(fill='x')
        fig = Figure(figsize=(7, 2.6), dpi=100, layout='tight')
        ax = fig.add_subplot(111)
        ax.plot(d['grid_ns'], d['objective_grid'], label='Landmark objective')
        ax.axvline(best['delay_ns'], color='tab:green', ls='--', label='Preferred')
        ax.axvline(d['landmark_best']['delay_ns'], color='tab:orange', ls=':', label='Landmark-only best')
        ax.set(xlabel='One-way delay (ns)', ylabel='Weighted phase error')
        ax.grid(alpha=.3); ax.legend(loc='best')
        canvas = FigureCanvasTkAgg(fig, master=win)
        canvas.draw(); canvas.get_tk_widget().pack(fill='both', expand=True)
        frame = ttk.Frame(win, padding=8); frame.pack(fill='both', expand=True)
        columns = ('delay', 'objective', 'misses', 'crossings', 'extra', 'score')
        table = ttk.Treeview(frame, columns=columns, show='headings', height=8)
        for key, title in zip(columns, ('Delay (ns)', 'Phase error', 'Missed', 'Crossings', 'Extra', 'Fit RMS' if single else 'Score')):
            table.heading(key, text=title); table.column(key, width=100, anchor='center')
        scroll = ttk.Scrollbar(frame, orient='vertical', command=table.yview)
        table.configure(yscrollcommand=scroll.set)
        scroll.pack(side='right', fill='y'); table.pack(side='left', fill='both', expand=True)
        for c in d['candidates']:
            table.insert('', 'end', values=(f'{c["delay_ns"]:.3f}', f'{c["objective"]:.5f}',
                         c['misses'], len(c['crossings']), c['extras'], f'{c["score"]:.5f}'))
        ttk.Label(win, text=('Ranked candidates - lower complex fit RMS is better. ' if single else
                  'Ranked candidates - lower score is better after matching the expected transitions. ') +
                  'To choose a different candidate, enter its delay manually.', wraplength=780,
                  justify='left', padding=8).pack(fill='x')
        ttk.Button(win, text='Close', command=win.destroy).pack(pady=(0,8))

    def port_extension_active(self, result):
        return (self.stage in ('Compare', 'Tune') and result.get('port') == 'A'
                and result.get('source') != 'NEC' and self.port_extension_enabled.get())

    def display_df(self, result):
        """Return S11 at the selected reference plane without altering source data."""
        df = result['df']
        if not self.port_extension_active(result):
            return df

        delay_sec = self._port_extension_delay_ns * 1e-9
        phase_rad = np.deg2rad(self._port_extension_phase_deg)
        loss_db = (self._port_extension_loss_db
                   if self.port_extension_loss_enabled.get() else 0.0)
        if delay_sec == 0 and phase_rad == 0 and loss_db == 0:
            return df

        df = df.copy()
        f_Hz = df['freq_MHz'].to_numpy(dtype=float) * 1e6
        gamma = df['Gamma'].to_numpy(dtype=complex)

        # A reflected signal travels the feedline twice.
        # The independent constant rotation is an experimental diagnostic,
        # not a modification of the underlying OSL calibration.
        gamma = gamma * np.exp(1j * (4.0 * np.pi * f_Hz * delay_sec + phase_rad))

        # L(f) is one-way loss in dB; reflection makes a round trip.
        if loss_db:
            with np.errstate(invalid='ignore', over='ignore'):
                loss_f = loss_db * np.sqrt(f_Hz / 10e6)
                gamma = gamma * np.power(10.0, loss_f / 10.0)

        # Recalculate impedance for the new reference plane (Z0 = 50 ohms).
        with np.errstate(divide='ignore', invalid='ignore'):
            Z = 50.0 * (1.0 + gamma) / (1.0 - gamma)

        df['Gamma'] = gamma
        df['S11'] = gamma
        df['S11_phase_deg'] = np.angle(gamma, deg=True)
        df['Z'] = Z
        # Delay/phase alone preserve magnitude. Loss correction does not.
        if loss_db:
            mag = np.abs(gamma)
            with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
                db = 20.0 * np.log10(mag)
                swr = np.where(mag < 1.0, (1.0 + mag) / (1.0 - mag),
                               np.where(mag == 1.0, np.inf, np.nan))
            df['S11_mag'] = mag
            df['S11_dB'] = db
            df['ReturnLoss'] = -db
            df['SWR'] = swr
        return df

    @staticmethod
    def apply_s11_fixed_ylim(ax):
        """Use fixed display limits without clipping the underlying data."""
        ylabel = ax.get_ylabel()
        if ylabel == 'SWR':
            ax.set_yticks(np.arange(1, 11))
            ax.set_ylim(1, 10)
        elif ylabel == 'Z (ohm)':
            ax.set_yticks(np.arange(-500, 501, 250))
            ax.set_ylim(-500, 500)
        else:
            return False
        return True

    def scale_s11_axes(self):

        def nice_step(value):
            value = max(1.0, value)
            decade = 10.0 ** np.floor(np.log10(value))

            for multiplier in (1, 2, 5, 10):
                step = multiplier * decade
                if step >= value:
                    return step

        for ax in self.axes:

            if self.apply_s11_fixed_ylim(ax):
                continue

            ymin, ymax = ax.dataLim.intervaly

            if not np.all(np.isfinite([ymin, ymax])):
                continue

            ylabel = ax.get_ylabel()

            ############################################################
            # S11 magnitude
            ############################################################

            if ylabel == 'S11 (dB)':

                span = max(5.0, -ymin)

                step = nice_step(span / 6)
                ndiv = int(np.ceil(span / step))
                lower = -ndiv * step

                ax.set_yticks(np.linspace(lower, 0, ndiv + 1))
                ax.set_ylim(lower, 0)

    def visible_s11_references(self):
        """Use the same reference selection for plotting and CSV export."""
        if self.stage not in ('Optimize', 'Compare', 'Tune'):
            return []
        return [(name, ref) for name, ref in self.references.items()
                if ref['port'] == 'A' and ref['visible']]

    def s11_trace_color(self, trace):
        if trace.get('source') != 'NEC':
            return self.S11_MEASURED_COLOR
        if trace.get('optimization') or trace.get('accepted_model'):
            return self.S11_OPTIMIZED_COLOR
        return self.S11_DESIGN_COLOR

    def draw_s11(self,live=False):
        r = self.result
        df = self.display_df(r).sort_values('freq_MHz')
        f = df['freq_MHz'].to_numpy(dtype=float)
        vals=self.values(df,'A'); g=df['Gamma'].to_numpy(dtype=complex)
        if self.port_extension_active(r) and self.port_extension_loss_enabled.get():
            invalid = int(np.count_nonzero(np.abs(g) > 1.0))
            self.port_extension_loss_status.set(
                f'Warning: {invalid} points have |Gamma| > 1; SWR unavailable there. Reduce loss or check calibration.'
                if invalid else '')
        else:
            self.port_extension_loss_status.set('')
        refs = self.visible_s11_references()
        comparison = self.stage in ('Compare', 'Tune') or (self.stage == 'Optimize' and bool(r.get('optimization') and r.get('source')=='NEC'))
        primary_label = ('Optimized Model' if r.get('source')=='NEC' and (r.get('optimization') or r.get('accepted_model')) else r['label'])
        primary_color = self.s11_trace_color(r)
        view=self.s11_view.get(); math_name=self.math_trace.get(); math_ref=self.references.get(math_name)
        math_on=False  # Keep the five S11 panels constant across work areas.
        # Use the full requested range for live sweeps; for RAW files use
        # the actual measured range. Cache the spans in the plot key so
        # live updates cannot accumulate duplicate background rectangles.
        finite_f = f[np.isfinite(f)]
        span = r.get('span')
        if span is None and len(finite_f):
            span = (float(finite_f.min()), float(finite_f.max()))
        span = tuple(map(float, span)) if span is not None else None
        bands = self.ham_band_spans(r.get('ham_bands', ()), *span) if span is not None else ()
        # A new frequency span must rebuild the axes even when the model,
        # traces and band shading are unchanged. Old x-limits disable autoscale.
        key=('A',view,tuple((n,self.s11_trace_color(q)) for n,q in refs),math_name if math_on else '',primary_label,primary_color,bands,comparison,span)
        rebuild=key!=self.plot_key
        if rebuild:
            self.figure.clear(); self.marker_artists=[]; self.plot_key=key; self.axes=[]; self.plot_lines=[]; self.smith_axis=None; self.smith_line=None
            title = self.antenna_project.name if self.antenna_project else r['label']
            if self.port_extension_active(r):
                if self._port_extension_delay_ns != 0:
                    title += f'  |  Port extension: {self._port_extension_delay_ns:g} ns (one-way)'
                if self._port_extension_phase_deg != 0:
                    title += f'  |  Phase offset: {self._port_extension_phase_deg:+g} deg'
                if self.port_extension_loss_enabled.get():
                    title += f'  |  Loss: {self._port_extension_loss_db:g} dB @ 10 MHz'
            self.figure.suptitle(title)
            # Frequency panels share the horizontal scale; Smith has independent axes.
            panels={'All + Smith':[(0,), (1,), (2,), (3,4)],'Magnitude / Phase':[(0,),(1,)],'SWR':[(2,)],'Impedance':[(3,4)],'Smith chart':[]}[view]
            has_smith=view in ('All + Smith','Smith chart')
            nrows=len(panels)+int(math_on)
            if view=='All + Smith':
                gs=self.figure.add_gridspec(nrows,2,width_ratios=[1.25,1])
                self.smith_axis=self.figure.add_subplot(gs[:,1])
            elif view=='Smith chart': self.smith_axis=self.figure.add_subplot(111)
            else: gs=self.figure.add_gridspec(nrows,1)
            names=['S11 (dB)','S11 phase (deg)','SWR','Z (ohm)','Z (ohm)']
            for i,indices in enumerate(panels):
                ax=self.figure.add_subplot(gs[i,0],sharex=self.axes[0] if self.axes else None); self.axes.append(ax)
                ax.set_ylabel(names[indices[0]]); ax.grid(True,alpha=.35)
                if indices[0]==0: ax.axhline(0,color='red',lw=.7)
                if indices[0]==2: ax.axhline(1,color='red',lw=.7)
                if indices[0]==3: ax.axhline(0,color='red',lw=.7)
                for j in indices:
                    label = ('R' if j==3 else 'X' if j==4 else primary_label) if not comparison else primary_label + (' R' if j==3 else ' X' if j==4 else '')
                    line,=ax.plot([],[],color=primary_color,ls='--' if j==4 else '-',label=label)
                    self.plot_lines.append((j,line))
                    for name,q in refs:
                        rd = self.display_df(q).sort_values('freq_MHz')
                        rv = self.values(rd, 'A')
                        y = np.where(np.isfinite(rv[j]), rv[j], np.nan)
                        ax.plot(rd['freq_MHz'],y,ls='--' if j==4 else '-',color=self.s11_trace_color(q),label=name+(' R' if j==3 else ' X' if j==4 else ''))
                if comparison and len(indices)>1:
                    ax.text(.99,.03,'R: solid; X: dashed',transform=ax.transAxes,ha='right',va='bottom',fontsize=8,backgroundcolor='white')
                if not comparison and (len(indices)>1 or refs): ax.legend(loc='best',fontsize=8)
            if math_on:
                ax=self.figure.add_subplot(gs[len(panels),0],sharex=self.axes[0]); self.axes.append(ax)
                self.math_line,=ax.plot([],[],color='#8b5cf6'); ax.set_ylabel('Delta S11 (dB)'); ax.axhline(0,color='gray',lw=.7); ax.grid(True,alpha=.35)
            for ax in self.axes:
                self.shade_ham_bands(ax, bands)
            if self.axes: self.axes[-1].set_xlabel('Frequency (MHz)')
            if has_smith:
                self.smith_grid(self.smith_axis)
                self.smith_line,=self.smith_axis.plot([],[],color=primary_color,lw=1.5,label=primary_label)
                for name,q in refs:
                    rg = self.display_df(q).sort_values('freq_MHz')['Gamma'].to_numpy(dtype=complex)
                    self.smith_axis.plot(rg.real,rg.imag,ls='-',color=self.s11_trace_color(q),label=name)
                self.smith_axis.legend(loc='upper right',fontsize=8)
            elif comparison and refs and self.axes:
                # One legend only, even if a single frequency panel is used.
                handles, labels = self.axes[0].get_legend_handles_labels()
                unique = {}
                for handle,label in zip(handles,labels):
                    unique.setdefault(label.removesuffix(' R').removesuffix(' X'),handle)
                self.axes[0].legend(unique.values(),unique.keys(),loc='best',fontsize=8)
        for j,line in self.plot_lines: line.set_data(f,np.where(np.isfinite(vals[j]),vals[j],np.nan))
        if self.smith_line is not None:
            self.smith_line.set_data(g.real,g.imag)
            if self.port_extension_active(r) and self.port_extension_loss_enabled.get():
                # Allow modest excursions outside the unit circle to be seen.
                magnitude = np.abs(g[np.isfinite(g)])
                limit = max(1.08, min(2.0, 1.05 * float(magnitude.max()))) if len(magnitude) else 1.08
                self.smith_axis.set_xlim(-limit, limit)
                self.smith_axis.set_ylim(-limit, limit)
        if math_on:
            rd=self.display_df(math_ref).sort_values('freq_MHz'); ref=np.interp(f,rd['freq_MHz'],-rd['ReturnLoss'],left=np.nan,right=np.nan)
            self.math_line.set_data(f,np.where(np.isfinite(vals[0]-ref),vals[0]-ref,np.nan))

        for ax in self.axes:
            ax.relim()
            ax.autoscale_view()

        self.scale_s11_axes()

        if (rebuild or live) and self.axes and span is not None:
            lo,hi=span; pad=max((hi-lo)*.015,.000001); self.axes[0].set_xlim(lo-pad,hi+pad)
        if rebuild:
            # Navigation history belongs to the new axes, not the discarded ones.
            self.toolbar.update()
            self.toolbar.push_current()
        if self.track.get()!='Off': self.search_marker(self.track.get().lower(),redraw=False)
        self.update_markers(); self.canvas.draw_idle()

    def draw_result(self,live=False):
        if not self.result: return
        r=self.result; port=r['port']
        if port=='A': return self.draw_s11(live=live)
        self.port_extension_loss_status.set('')
        df=r['df'].sort_values('freq_MHz'); f=df['freq_MHz'].to_numpy(); vals=self.values(df,port)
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
            labels=['S21 (dB)','Phase (deg)'] if port=='B' else ['SWR','S11 (dB)','Z (ohm)']
            for ax,label in zip(self.axes,labels): ax.set_ylabel(label)
            self.axes[0].axhline(0 if port=='B' else 1,color='red',lw=.7)
            if port=='B': self.axes[1].axhline(0,color='red',lw=.7)
            for k,(name,q) in enumerate(refs):
                rd=q['df'].sort_values('freq_MHz'); rv=self.values(rd,port)
                for j,axidx in enumerate(mapping): self.axes[axidx].plot(rd['freq_MHz'],rv[j],ls='--' if j!=3 else ':',alpha=.8,color=q['color'],label=name if j==0 else '_nolegend_')
            if math_on:
                self.math_line,=self.axes[-1].plot([],[],color='#8b5cf6'); self.axes[-1].set_ylabel('Delta S21 (dB)'); self.axes[-1].axhline(0,color='gray',lw=.7)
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
        for n,r in self.references.items(): self.trace_list.insert('end',('[x] ' if r['visible'] else '[ ] ')+n)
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
        df = self.display_df(self.result).sort_values('freq_MHz')
        f = df['freq_MHz'].to_numpy()
        y = self.marker_values(df)
        good = np.isfinite(y)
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
            df = self.display_df(self.result)
            g = df['Gamma'].to_numpy(dtype=complex)
            dist=np.abs(g-complex(event.xdata,event.ydata)); good=np.isfinite(dist)
            if good.any(): self.set_marker(float(df['freq_MHz'].iloc[np.argmin(np.where(good,dist,np.inf))]))
    def marker_key(self, event, direction):
        # Do not intercept editing or selection navigation.
        if isinstance(event.widget, (tk.Entry, ttk.Entry, ttk.Combobox,
                                     tk.Listbox, tk.Text, tk.Spinbox, ttk.Spinbox,
                                     ttk.Treeview)):
            return
        if self.result is None:
            return
        self.move_marker(direction)
        return 'break'

    def move_marker(self, direction):
        if not self.result:
            return
        fs = self.result['df']['freq_MHz'].to_numpy(dtype=float)
        fs = np.unique(fs[np.isfinite(fs)])
        if not len(fs):
            return
        name = self.active_marker.get()
        if name in self.marker_freqs:
            idx = int(np.argmin(np.abs(fs - self.marker_freqs[name])))
            idx = int(np.clip(idx + direction, 0, len(fs) - 1))
        else:
            idx = len(fs) // 2
        self.track.set('Off')
        self.set_marker(float(fs[idx]))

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
        df = self.display_df(self.result)
        fs = df['freq_MHz'].to_numpy()
        rows = {}
        lines = []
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
            if self.result['port']=='B': lines.append(f'{name}: {row.freq_MHz:.6f} MHz | {row.S21_dB:.3f} dB | {row.S21_phase_deg:.3f} deg')
            else:
                swr_text = f'{row.SWR:.3f}' if not np.isnan(row.SWR) else '- (invalid)'
                lines.append(f'{name}: {row.freq_MHz:.6f} MHz | S11 {-row.ReturnLoss:.3f} dB | angle Gamma {np.angle(row.Gamma,deg=True):.2f} deg | SWR {swr_text} | R {row.Z.real:.2f} ohm | X {row.Z.imag:+.2f} ohm')
        name=self.active_marker.get()
        if self.delta.get() and name!='M1' and name in rows and 'M1' in rows:
            a,b=rows[name],rows['M1']; text=f'Delta {name}-M1: {a.freq_MHz-b.freq_MHz:+.6f} MHz'
            if self.result['port']=='B': text+=f' | {a.S21_dB-b.S21_dB:+.3f} dB | {np.angle(a.S21/b.S21,deg=True) if abs(b.S21)>0 else np.nan:+.3f} deg'
            else: text+=f' | Delta S11 {b.ReturnLoss-a.ReturnLoss:+.3f} dB | Delta phase {np.angle(a.Gamma/b.Gamma,deg=True) if abs(b.Gamma)>0 else np.nan:+.3f} deg | Delta SWR {a.SWR-b.SWR:+.3f} | Delta Z {a.Z-b.Z:.3f} ohm'
            lines.append(text)
        self.marker.set('\n'.join(lines) or 'Click a trace to place a marker'); self.canvas.draw_idle()
    def result_directory(self):
        if self.mode.get().startswith('S11') and self.antenna_project:
            return self.antenna_project/('simulations' if self.result and self.result.get('source')=='NEC' else 'measurements')
        return self.raw_dir

    def displayed_s11_csv(self):
        """Export full-resolution displayed traces on their own frequency grids.

        Long format avoids interpolating measurement and simulation onto a
        common grid. Keep existing data columns and include the plotted phase
        and impedance components explicitly. Never modify source data.
        """
        r = self.result
        label = ('Optimized Model' if r.get('source') == 'NEC' and (r.get('optimization') or r.get('accepted_model')) else r['label'])
        traces = [(label, r, 'primary')] + [(name, ref, 'reference')
                  for name, ref in self.visible_s11_references()]
        frames = []
        for name, trace, role in traces:
            df = self.display_df(trace).sort_values('freq_MHz').copy()
            db, phase, swr, resistance, reactance = self.values(df, 'A')
            df['S11_dB'] = db
            df['S11_phase_unwrapped_deg'] = phase
            df['R_ohm'] = resistance
            df['X_ohm'] = reactance
            df['S11'] = df['Gamma']
            df['S11_mag'] = np.abs(df['Gamma'].to_numpy(dtype=complex))
            df['S11_phase_deg'] = np.angle(df['Gamma'].to_numpy(dtype=complex), deg=True)
            df.insert(0, 'trace_role', role)
            df.insert(0, 'trace_name', name)
            frames.append(df)
        return pd.concat(frames, ignore_index=True, sort=False)

    def export_csv(self):
        if not self.result: return
        p=filedialog.asksaveasfilename(parent=self, title='Export CSV', initialdir=str(self.result_directory()),defaultextension='.csv',filetypes=[('CSV','*.csv')])
        if p:
            try:
                df = self.displayed_s11_csv() if self.result['port'] == 'A' else self.result['df']
                df.to_csv(p, index=False)
            except Exception as exc:
                messagebox.showerror('Export CSV', str(exc), parent=self)

    def save_plot(self):
        if not self.result: return
        folder = (self.antenna_project / 'documentation'
                  if self.mode.get().startswith('S11') and self.antenna_project
                  else self.result_directory())
        p=filedialog.asksaveasfilename(parent=self, title='Save plot', initialdir=str(folder),defaultextension='.png',filetypes=[('PNG','*.png')])
        if p:
            try:
                self.figure.savefig(p,dpi=150)
            except Exception as exc:
                messagebox.showerror('Save plot', str(exc), parent=self)

    def close_window(self):
        if self.worker is not None:
            self.request_stop()
            messagebox.showinfo(
                'VNA2180',
                'Stop requested. Close the window again after shutdown completes.',
                parent=self
            )
        else:
            saved = (self.save_antenna_project() if self.antenna_project else True) if self.mode.get().startswith('S11') else self.save_dut_workspace()
            if saved and self.save_settings():
                self.shutdown_window()
            elif messagebox.askyesno('Close VNA2180', 'State could not be saved. Close without saving?', parent=self):
                self.shutdown_window()

    def shutdown_window(self):
        if self._poll_after_id is not None:
            self.after_cancel(self._poll_after_id)
            self._poll_after_id = None
        self.update_idletasks()  # finish pending Matplotlib idle draws before teardown
        self.destroy()

if __name__=='__main__':
    VNAApp().mainloop()