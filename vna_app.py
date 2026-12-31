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
from contextlib import contextmanager
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from vna2180 import VNA2180, VNARawIO, VNAMeasurementProcessor, VNACalibration, __version__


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
        self.marker_artists = []
        self.raw_dir = Path('raw').resolve()
        self.raw_dir.mkdir(exist_ok=True)
        self.cal_dir = self.raw_dir
        self.mode = tk.StringVar(value='S21 — Transmission (B)')
        self.port = tk.StringVar(value='/dev/vna2180')
        self.baud = tk.StringVar(value='115200')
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
        self.load_settings()
        self._active_dut = self.label.get().strip() or 'DUT'
        self.label.set(self._active_dut)
        self.apply_port_extension(redraw=False)
        self.apply_swr_threshold(redraw=False)

        self.build()
        self.bind('<Left>', lambda event: self.marker_key(event, -1))
        self.bind('<Right>', lambda event: self.marker_key(event, 1))
        self.refresh_cal()
        self.refresh_dut_selector()
        self.restore_startup_workspace()
        self.protocol('WM_DELETE_WINDOW', self.close_window)
        self._poll_after_id = self.after(80, self.poll)

    def persistent_variables(self):
        return {
            'port': self.port,
            'baud': self.baud,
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
            'mode': ['S21 — Transmission (B)', 'S11 — Reflection (A)'],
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

            if type(value) is not type(variable.get()):
                continue

            if name in choices and value not in choices[name]:
                continue

            variable.set(value)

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
            raise ValueError('DUT key must contain 1–70 UTF-8 bytes.')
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
            result = dict(result, status='Stopped — partial trace snapshot: ' + result['status'])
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
        if not isinstance(state.get('settings'), dict) or not isinstance(state.get('references'), dict):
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

    def restore_dut_workspace(self, key, state):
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
        self.cal_dir = Path(settings.get('cal_dir') or self._workspace_default_cal)
        # Validation fallbacks must be DUT-local, not outgoing DUT values.
        self._port_extension_delay_ns = self._port_extension_phase_deg = self._port_extension_loss_db = 0.0
        self._cable_vf = 0.66
        self._cable_db_per_100ft = 0.55
        self._swr_threshold = 2.0
        self.apply_port_extension(redraw=False)
        self.apply_swr_threshold(redraw=False)
        self._active_dut = key
        self.refresh_dut_selector()
        self.refresh_cal()
        self.result = state.get('result')
        self.references = state.get('references', {})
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
                self.figure.text(.5,.5,'Connect the VNA or open a saved RAW sweep',
                                 ha='center',va='center',fontsize=14,color='#64748b')
            else:
                axes = self.axes + ([self.smith_axis] if self.smith_axis is not None else [])
                limits = state.get('axis_limits', [])
                if len(axes) == len(limits):
                    for ax, lim in zip(axes, limits):
                        ax.set_xlim(lim['x'], auto=lim.get('auto_x', False))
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
        self.status.set(f'DUT: {key} — ' + (self.result['status'] if self.result else 'Ready, no saved measurement'))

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
            return e
        def button(parent, text, command):
            b = ttk.Button(parent, text=text, command=command); b.pack(fill='x', pady=2); self.controls.append(b); return b
        f = group('Instrument')
        entry(f, 'Serial device', self.port)
        entry(f, 'Baud rate', self.baud)
        c = ttk.Combobox(f, textvariable=self.mode, values=['S21 — Transmission (B)', 'S11 — Reflection (A)'], state='readonly', width=25)
        c.pack(fill='x', pady=4); self.controls.append(c)
        c.bind('<<ComboboxSelected>>', lambda _: self.refresh_cal())
        ttk.Label(f,text='S11 display').pack(anchor='w')
        view=ttk.Combobox(f,textvariable=self.s11_view,values=['All + Smith','Magnitude / Phase','SWR','Impedance','Smith chart'],state='readonly',width=25)
        view.pack(fill='x',pady=3)
        view.bind('<<ComboboxSelected>>',lambda _: self.draw_result())
        f = group('DUT workspace')
        self.dut_selector = ttk.Combobox(f, textvariable=self.label, state='readonly')
        self.dut_selector.pack(fill='x', pady=3); self.controls.append(self.dut_selector)
        self.dut_selector.bind('<<ComboboxSelected>>', lambda _: self.switch_dut(self.label.get()))
        button(f, 'New / select DUT…', self.new_dut)
        button(f, 'Save DUT state', self.save_current_dut)
        button(f, 'Reload DUT state…', self.reload_dut)
        f = group('Sweep settings')
        for text, var in [('Start (MHz)',self.start),('Stop (MHz)',self.stop),('Step (MHz)',self.step),('Averages',self.avg)]: entry(f,text,var)
        r = ttk.Frame(f); r.pack(fill='x', pady=3); ttk.Label(r,text='B receiver gain').pack(side='left')
        c = ttk.Combobox(r, textvariable=self.gain, values=['Low (05)','High (06)','Auto'], state='readonly', width=11); c.pack(side='right'); self.controls.append(c)
        entry(f,'B DDS (1–1023)',self.amp)
        f = group('Port A — Port extension')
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
        button(f, 'Delay details…', self.show_delay_details)
        c = ttk.Checkbutton(
            f, text='Auto after sweep',
            variable=self.port_extension_auto
        )
        c.pack(anchor='w', pady=3)
        self.controls.append(c)
        ttk.Label(f, textvariable=self.port_extension_status,
                  wraplength=245, justify='left').pack(anchor='w', pady=(3, 0))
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
        self.build_band_analysis(right)
        self.canvas.get_tk_widget().pack(fill='both',expand=True)
        self.canvas.mpl_connect('button_press_event', self.click_marker)
        self.figure.text(.5,.5,'Connect the VNA or open a saved RAW sweep',ha='center',va='center',fontsize=14,color='#64748b')
        self.canvas.draw()
        ttk.Label(right,textvariable=self.marker,anchor='w',padding=5,wraplength=1050,justify='left').pack(fill='x')
        foot = ttk.Frame(self,padding=(14,4)); foot.pack(fill='x')
        ttk.Label(foot,textvariable=self.status).pack(anchor='w')
        ttk.Label(foot,textvariable=self.point_status).pack(side='right')
        self.progress = ttk.Progressbar(foot,maximum=100); self.progress.pack(fill='x',expand=True,pady=5)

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
            self.band_analysis_status.set('Measuring… analysis after sweep')
            return
        bands = self.result.get('ham_bands', ())
        if not bands:
            self.band_analysis_status.set('No configured bands overlap this sweep')
            return
        rows = self.analyze_ham_bands(self.display_df(self.result), bands, self._swr_threshold)
        self.band_analysis_rows = rows
        plane = (' | Loss corrected' if self.port_extension_enabled.get()
                 and self.port_extension_loss_enabled.get()
                 and self._port_extension_loss_db > 0 else '')
        self.band_analysis_status.set(f'{self._swr_threshold:g}:1 BW | Interpolated edges/crossings; — = unavailable{plane}')
        def fmt(value, digits):
            return '—' if value is None else f'{value:.{digits}f}'
        for row in rows:
            low = fmt(row['bw_lo'], 6)
            high = fmt(row['bw_hi'], 6)
            bw = fmt(row['bw_kHz'], 2)
            if row['bw_kHz'] is not None:
                if not row['lo_cross']:
                    low = '≤ ' + low
                if not row['hi_cross']:
                    high = '≥ ' + high
                if not (row['lo_cross'] and row['hi_cross']):
                    bw = '≥ ' + bw
            self.band_table.insert('', 'end', values=(row['band'],
                fmt(row['min_f'], 6), fmt(row['min_swr'], 3),
                fmt(row['edge_lo'], 3), fmt(row['edge_hi'], 3),
                low, high, bw, row['status']))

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
        baud = int(self.baud.get())
        if baud not in (9600, 57600, 115200, 230400, 460800, 921600):
            raise ValueError('Baud rate must be one of 9600, 57600, 115200, 230400, 460800, 921600')
        port = 'B' if self.mode.get().startswith('S21') else 'A'
        if not all(np.isfinite([a,b,d])) or not (0.005 <= a <= b <= 182 and d > 0):
            raise ValueError('Require 0.005 ≤ start ≤ stop ≤ 182 MHz, and step > 0')
        if not 1 <= n <= 128 or not 1 <= amp <= 1023: raise ValueError('Averages: 1–128; DDS: 1–1023')
        count = int(np.floor((b-a)/d + 1e-8))+1
        if count*n > 200000: raise ValueError('Limit: 200,000 frames per acquisition')
        freq = a + np.arange(count)*d
        freq = np.round(freq, 12)
        return dict(port=port,device=self.port.get().strip(),baud=baud,freq=freq,navg=n,gain=0 if self.gain.get()=='Auto' else (5 if self.gain.get().startswith('Low') else 6),amplitude=amp,label=self.label.get().strip() or 'DUT',cal_dir=self.cal_dir,continuous=self.continuous.get())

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
                    if self._delay_diagnostics_result is not data:
                        self._delay_diagnostics = self._delay_diagnostics_result = None
                    self.result = data
                    self._result_is_live = (kind == 'live')
                    self.status.set(data['status'])
                    if (kind == 'result' and data['port'] == 'A'
                            and not data['status'].startswith('Stopped')
                            and self.port_extension_auto.get()
                            and self.port_extension_enabled.get()):
                        self.auto_port_extension(automatic=True)
                    self.draw_result(live=self._result_is_live)
                    self.refresh_band_analysis(live=self._result_is_live)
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
        self._poll_after_id = self.after(80,self.poll)

    @contextmanager
    def session(self, device, port, baud=115200):
        v=VNA2180(port=device, baud=baud, verbose=False)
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
        def work():
            cal,info=self.load_cal(s['port'],s['cal_dir'])
            grids=[info['tables'][g]['freq_MHz'] for g in ([5,6] if s['gain']==0 else [s['gain']])] if s['port']=='B' else [info['df']['freq_MHz']]
            if any(s['freq'][0]<cf.min()-1e-8 or s['freq'][-1]>cf.max()+1e-8 for cf in grids): raise RuntimeError('Sweep outside calibration range')
            sweep=0
            with self.session(s['device'],s['port'],s['baud']) as v:
                while not self.cancel.is_set():
                    sweep+=1; points=[]; last=0
                    span = (s['freq'][0], s['freq'][-1])
                    # Read once per sweep, including each continuous sweep.
                    ham_bands = self.load_ham_bands(*span) if s['port']=='A' else ()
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
                            self.events.put(('live',dict(df=pd.concat(points,ignore_index=True),port=s['port'],label=s['label'],status=f'Sweep {sweep}: {idx}/{total}',span=span,ham_bands=ham_bands)))
                    raw,clipped=self.capture(v,s['port'],s['freq'],s['navg'],s['gain'],s['amplitude'],s['label'],on_point=on_point)
                    safe=re.sub(r'[^A-Za-z0-9_.-]+','_',s['label']); stamp=datetime.now().strftime('%Y%m%d_%H%M%S_%f')
                    path=self.raw_dir/f'Meas_{s["port"]}_{safe}_{stamp}.raw'
                    VNARawIO().saveRaw(str(path),raw)
                    self.events.put(('result',dict(df=pd.concat(points,ignore_index=True),port=s['port'],label=s['label'],span=span,ham_bands=ham_bands,raw_path=str(path),cal_dir=str(s['cal_dir']),measured_at=datetime.now().isoformat(),status=('Stopped — partial sweep saved: ' if self.cancel.is_set() else 'Saved ')+path.name+(f' | WARNING: {clipped} frames near ADC rails' if clipped else ''))))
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
                    with self.session(s['device'],port, s['baud']) as v:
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
                        with self.session(s['device'],port, s['baud']) as v:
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
        ax.set_title('Smith chart • 50 Ω'); ax.set_axis_off()
        ax.text(-1,-.075,'Short',ha='center',fontsize=8); ax.text(1,-.075,'Open',ha='center',fontsize=8)
        ax.text(0,-.075,'50 Ω',ha='center',fontsize=8)

    def apply_manual_delay(self):
        self.apply_port_extension()
        self.port_extension_status.set(
            f'Manual delay: {self._port_extension_delay_ns:g} ns (one-way)\n'
            f'Phase offset: {self._port_extension_phase_deg:+g}° (experimental).'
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
            if (self.result is None or self.result['port'] != 'A'
                    or self._result_is_live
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
        phase_note = ('\nWarning: nonzero phase offset retained; estimator assumes 0°.'
                      if self._port_extension_phase_deg != 0 else '')
        self.port_extension_status.set(
            f'{quality}: {delay_ns:.3f} ns (one-way)\n'
            f'{len(diagnostic["minima_MHz"])} minima | {len(best["crossings"])} crossings '
            f'({best["extras"]} extra)\n'
            + (f'Single-resonance fit RMS: {best["fit_rms"]:.4g}\n' if single else
               f'Landmark error: {best["objective"]:.4g}\n') +
            f'Search: 0–{diagnostic["search_limit_ns"]:g} ns; see Delay details.'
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
        ttk.Label(win, text=('Ranked candidates — lower complex fit RMS is better. ' if single else
                  'Ranked candidates — lower score is better after matching the expected transitions. ') +
                  'To choose a different candidate, enter its delay manually.', wraplength=780,
                  justify='left', padding=8).pack(fill='x')
        ttk.Button(win, text='Close', command=win.destroy).pack(pady=(0,8))

    def display_df(self, result):
        """Return S11 at the selected reference plane without altering source data."""
        df = result['df']
        if result['port'] != 'A' or not self.port_extension_enabled.get():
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

    def scale_s11_axes(self):

        def nice_step(value):
            value = max(1.0, value)
            decade = 10.0 ** np.floor(np.log10(value))

            for multiplier in (1, 2, 5, 10):
                step = multiplier * decade
                if step >= value:
                    return step

        for ax in self.axes:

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

            ############################################################
            # SWR
            ############################################################

            elif ylabel == 'SWR':

                span = max(4.0, ymax - 1)

                step = int(nice_step(span / 10))
                ndiv = int(np.ceil(span / step))
                upper = 1 + ndiv * step

                ax.set_yticks(1 + np.arange(ndiv + 1) * step)
                ax.set_ylim(1, upper)

            ############################################################
            # Impedance
            ############################################################

            elif ylabel == 'Z (Ω)':

                span = max(abs(ymin), abs(ymax), 1.0)

                step = nice_step(span / 4)
                upper = 4 * step

                ax.set_yticks(np.linspace(-upper, upper, 9))
                ax.set_ylim(-upper, upper)
                
    def draw_s11(self,live=False):
        r = self.result
        df = self.display_df(r).sort_values('freq_MHz')
        f = df['freq_MHz'].to_numpy(dtype=float)
        vals=self.values(df,'A'); g=df['Gamma'].to_numpy(dtype=complex)
        if self.port_extension_enabled.get() and self.port_extension_loss_enabled.get():
            invalid = int(np.count_nonzero(np.abs(g) > 1.0))
            self.port_extension_loss_status.set(
                f'Warning: {invalid} points have |Γ| > 1; SWR unavailable there. Reduce loss or check calibration.'
                if invalid else '')
        else:
            self.port_extension_loss_status.set('')
        refs=[(n,q) for n,q in self.references.items() if q['port']=='A' and q['visible']]
        view=self.s11_view.get(); math_name=self.math_trace.get(); math_ref=self.references.get(math_name)
        math_on=math_ref is not None and math_ref['port']=='A' and view!='Smith chart'
        # Use the full requested range for live sweeps; for RAW files use
        # the actual measured range. Cache the spans in the plot key so
        # live updates cannot accumulate duplicate background rectangles.
        finite_f = f[np.isfinite(f)]
        span = r.get('span')
        if span is None and len(finite_f):
            span = (float(finite_f.min()), float(finite_f.max()))
        bands = self.ham_band_spans(r.get('ham_bands', ()), *span) if span is not None else ()
        key=('A',view,tuple(n for n,_ in refs),math_name if math_on else '',r['label'],bands)
        rebuild=key!=self.plot_key
        if rebuild:
            self.figure.clear(); self.marker_artists=[]; self.plot_key=key; self.axes=[]; self.plot_lines=[]; self.smith_axis=None; self.smith_line=None
            title = r['label']
            if self.port_extension_enabled.get():
                if self._port_extension_delay_ns != 0:
                    title += f'  |  Port extension: {self._port_extension_delay_ns:g} ns (one-way)'
                if self._port_extension_phase_deg != 0:
                    title += f'  |  Phase offset: {self._port_extension_phase_deg:+g}°'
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
            names=['S11 (dB)','S11 phase (deg)','SWR','Z (Ω)','Z (Ω)']
            for i,indices in enumerate(panels):
                ax=self.figure.add_subplot(gs[i,0],sharex=self.axes[0] if self.axes else None); self.axes.append(ax)
                ax.set_ylabel(names[indices[0]]); ax.grid(True,alpha=.35)
                if indices[0]==0: ax.axhline(0,color='red',lw=.7)
                if indices[0]==2: ax.axhline(1,color='red',lw=.7)
                if indices[0]==3: ax.axhline(0,color='red',lw=.7)
                for j in indices:
                    line,=ax.plot([],[],label='R' if j==3 else 'X' if j==4 else r['label']); self.plot_lines.append((j,line))
                    for name,q in refs:
                        rd = self.display_df(q).sort_values('freq_MHz')
                        rv = self.values(rd, 'A')
                        y = np.where(np.isfinite(rv[j]), rv[j], np.nan)
                        ax.plot(rd['freq_MHz'],y,ls=':' if j==4 else '--',color=q['color'],alpha=.8,label=name+(' R' if j==3 else ' X' if j==4 else ''))
                if len(indices)>1 or refs: ax.legend(loc='best',fontsize=8)
            if math_on:
                ax=self.figure.add_subplot(gs[len(panels),0],sharex=self.axes[0]); self.axes.append(ax)
                self.math_line,=ax.plot([],[],color='#8b5cf6'); ax.set_ylabel('Δ S11 (dB)'); ax.axhline(0,color='gray',lw=.7); ax.grid(True,alpha=.35)
            for ax in self.axes:
                self.shade_ham_bands(ax, bands)
            if self.axes: self.axes[-1].set_xlabel('Frequency (MHz)')
            if has_smith:
                self.smith_grid(self.smith_axis)
                self.smith_line,=self.smith_axis.plot([],[],color='#1f77b4',lw=1.5,label=r['label'])
                for name,q in refs:
                    rg = self.display_df(q).sort_values('freq_MHz')['Gamma'].to_numpy(dtype=complex)
                    self.smith_axis.plot(rg.real,rg.imag,ls='--',color=q['color'],label=name)
                if refs: self.smith_axis.legend(loc='upper right',fontsize=8)
        for j,line in self.plot_lines: line.set_data(f,np.where(np.isfinite(vals[j]),vals[j],np.nan))
        if self.smith_line is not None:
            self.smith_line.set_data(g.real,g.imag)
            if self.port_extension_enabled.get() and self.port_extension_loss_enabled.get():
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

        if (rebuild or live) and self.axes and 'span' in r:
            lo,hi=r['span']; pad=max((hi-lo)*.015,.000001); self.axes[0].set_xlim(lo-pad,hi+pad)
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
            if self.result['port']=='B': lines.append(f'{name}: {row.freq_MHz:.6f} MHz | {row.S21_dB:.3f} dB | {row.S21_phase_deg:.3f}°')
            else:
                swr_text = f'{row.SWR:.3f}' if not np.isnan(row.SWR) else '— (invalid)'
                lines.append(f'{name}: {row.freq_MHz:.6f} MHz | S11 {-row.ReturnLoss:.3f} dB | ∠Γ {np.angle(row.Gamma,deg=True):.2f}° | SWR {swr_text} | R {row.Z.real:.2f} Ω | X {row.Z.imag:+.2f} Ω')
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
            self.request_stop()
            messagebox.showinfo(
                'VNA2180',
                'Stop requested. Close the window again after shutdown completes.',
                parent=self
            )
        else:
            if self.save_dut_workspace() and self.save_settings():
                self.shutdown_window()
            elif messagebox.askyesno('Close VNA2180', 'State could not be saved. Close without saving?', parent=self):
                self.shutdown_window()

    def shutdown_window(self):
        if self._poll_after_id is not None:
            self.after_cancel(self._poll_after_id)
            self._poll_after_id = None
        self.destroy()

if __name__=='__main__':
    VNAApp().mainloop()