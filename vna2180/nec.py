#!/usr/bin/env python3
"""VNA2180 NEC model interface, first implementation.

Supports a deliberately small numeric subset of 4nec2-style SY expressions.
No antenna-specific geometry or GUI dependencies.
"""
from dataclasses import dataclass
from pathlib import Path
import ast
import math
import operator
import re
import shutil
import subprocess
import tempfile
import time
import hashlib
import platform

import numpy as np
import pandas as pd


_NUMBER = re.compile(r'[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eEdD][+-]?\d+)?\Z')
_NAME = re.compile(r'[A-Za-z][A-Za-z0-9_]*\Z')
_TUNE = re.compile(r'tune_([A-Za-z0-9_]+)_([A-Za-z][A-Za-z0-9]*)\Z')
_UNITS = frozenset('m cm mm deg rad ohm H uH nH F uF nF pF S ratio'.split())
_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
        ast.Div: operator.truediv, ast.Pow: operator.pow}


@dataclass(frozen=True)
class NECParameter:
    name: str
    label: str
    unit: str
    initial: float


def _number(value):
    value = float(value)
    if not math.isfinite(value):
        raise ValueError('Non-finite numeric value')
    return value


def _expression(expr, symbols):
    if len(expr) > 512:
        raise ValueError('Expression too long')
    if _NUMBER.fullmatch(expr):
        return _number(expr.replace('D', 'e').replace('d', 'e'))
    tree = ast.parse(expr.replace('^', '**'), mode='eval')

    def visit(node):
        if isinstance(node, ast.Constant) and type(node.value) in (float, int):
            return _number(node.value)
        if isinstance(node, ast.Name):
            if node.id.casefold() == 'pi':
                return math.pi
            if node.id.casefold() not in symbols:
                raise ValueError(f'Undefined symbol: {node.id}')
            return symbols[node.id.casefold()]
        if isinstance(node, ast.UnaryOp) and type(node.op) in (ast.UAdd, ast.USub):
            val = visit(node.operand)
            return val if isinstance(node.op, ast.UAdd) else -val
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            left, right = visit(node.left), visit(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 100:
                raise ValueError('Exponent too large')
            return _number(_OPS[type(node.op)](left, right))
        # Deliberately no arbitrary calls, attributes, or Python eval().
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and len(node.args) == 1 and not node.keywords:
            arg = visit(node.args[0])
            funcs = {'sqrt': math.sqrt, 'abs': abs}
            if node.func.id.casefold() in funcs:
                return _number(funcs[node.func.id.casefold()](arg))
        raise ValueError(f'Unsupported expression: {expr}')

    return visit(tree.body)


class NECStopped(Exception):
    """A requested cancellation, not a failed NEC model."""


class VNANEC:
    """Load, discover, render and simulate a single-feed NEC model."""

    def __init__(self, necFile, executable='nec2c'):
        self.necFile = Path(necFile).expanduser().resolve()
        self.executable = executable
        self._source = self.necFile.read_text(encoding='utf-8-sig')
        self.parameters, _ = self._compile({})
        self.performance_callback = None
        self.performance_key = (platform.node() + ':' + self.necFile.name + ':' +
                                hashlib.sha256(self._source.encode('utf-8')).hexdigest())

    def _report_performance(self, kind, **data):
        if self.performance_callback is not None:
            self.performance_callback(kind, dict(model=self.performance_key, **data))

    def _compile(self, overrides):
        symbols, params, cards, used = {}, {}, [], set()
        for lineno, line in enumerate(self._source.splitlines(), 1):
            stripped = line.strip()
            if not stripped or stripped.startswith("'"):
                continue
            card = stripped[:2].upper()
            try:
                if card in ('CM', 'CE'):
                    cards.append(line)
                    continue
                fields = stripped.split("'", 1)[0].strip()
                if card == 'SY':
                    for assignment in fields[2:].split(','):
                        name, sep, expr = assignment.partition('=')
                        name, expr = name.strip(), expr.strip()
                        key = name.casefold()
                        if not sep or not _NAME.fullmatch(name) or key in symbols or key == 'pi':
                            raise ValueError(f'Invalid or duplicate symbol: {name}')
                        if key.startswith('tune_'):
                            match = _TUNE.fullmatch(name)
                            if not match or match[2] not in _UNITS or not _NUMBER.fullmatch(expr):
                                raise ValueError(f'{name}: expected tune_<name>_<unit> with a supported unit and numeric initial value')
                            params[name] = NECParameter(name, match[1], match[2], _expression(expr, symbols))
                            if name in overrides:
                                expr = str(_number(overrides[name]))
                                used.add(name)
                        symbols[key] = _expression(expr, symbols)
                    continue
                # Fields must be whitespace/comma separated; expressions in
                # numerical cards cannot contain spaces or embedded commas.
                tokens = re.split(r'[\s,]+', fields)
                if not re.fullmatch('[A-Za-z]{2}', tokens[0]):
                    raise ValueError('Expected a two-letter NEC card')
                values = [_expression(tok, symbols) for tok in tokens[1:]]
                cards.append(tokens[0].upper() + (' ' + ' '.join(format(v, '.15g') for v in values) if values else ''))
            except (ValueError, TypeError, SyntaxError, ArithmeticError) as exc:
                raise ValueError(f'{self.necFile.name}:{lineno}: {exc}') from exc
        if set(overrides) != used:
            raise ValueError(f'Unknown tuning variable(s): {sorted(set(overrides)-used)}')
        return params, '\n'.join(cards) + '\n'

    def renderModel(self, values=None):
        """Return numerical NEC text, without changing the source file."""
        return self._compile({} if values is None else values)[1]

    def simulate(self, values=None, *, start_MHz=None, step_MHz=None,
                 count=None, timeout=300, z0=50.0, cancel=None):
        """Run nec2c on a numerical single-feed model; return a sweep DataFrame.

        Optional sweep override replaces the single FR card. Without an
        override the original linear sweep is used. Never writes user files.
        """
        if cancel is not None and cancel.is_set():
            raise NECStopped()
        text = self.renderModel(values)
        cards = text.splitlines()
        fr = [i for i, line in enumerate(cards) if line.split()[:1] == ['FR']]
        ex = [line.split() for line in cards if line.split()[:1] == ['EX']]
        if len(fr) != 1 or len(ex) != 1 or len(ex[0]) < 4 or ex[0][1] != '0':
            raise ValueError('First implementation requires one FR and one EX 0 voltage feed')
        if any(v is not None for v in (start_MHz, step_MHz, count)):
            if any(v is None for v in (start_MHz, step_MHz, count)):
                raise ValueError('Supply all three sweep parameters')
            if int(count) != count:
                raise ValueError('Sweep count must be an integer')
            cards[fr[0]] = f'FR 0 {int(count)} 0 0 {_number(start_MHz):.15g} {_number(step_MHz):.15g}'
        fields = cards[fr[0]].split()
        if len(fields) != 7 or fields[1] != '0':
            raise ValueError('Expected a linear FR sweep')
        n, start, step = int(fields[2]), float(fields[5]), float(fields[6])
        if n < 1 or start <= 0 or step < 0 or (n > 1 and step == 0):
            raise ValueError('Invalid sweep')
        executable = shutil.which(self.executable)
        if executable is None:
            raise RuntimeError(f'{self.executable} is not installed or not on PATH')
        with tempfile.TemporaryDirectory(prefix='vna_nec_') as tmp:
            work = Path(tmp)
            inp, out = work/'trial.nec', work/'trial.out'
            inp.write_text('\n'.join(cards)+'\n')
            command = [executable, '-i', str(inp), '-o', str(out)]
            started = time.monotonic()
            self._report_performance('start', count=n, start_MHz=start, step_MHz=step, started=started)
            if cancel is None:
                proc = subprocess.run(command, cwd=work, capture_output=True,
                                      text=True, timeout=timeout)
                returncode, stderr = proc.returncode, proc.stderr
            else:
                deadline = time.monotonic() + timeout
                with subprocess.Popen(command, cwd=work, stdout=subprocess.PIPE,
                                      stderr=subprocess.PIPE, text=True) as proc:
                    try:
                        while True:
                            if cancel.is_set():
                                raise NECStopped()
                            remaining = deadline - time.monotonic()
                            if remaining <= 0:
                                raise subprocess.TimeoutExpired(command, timeout)
                            try:
                                _, stderr = proc.communicate(timeout=min(.2, remaining))
                                break
                            except subprocess.TimeoutExpired:
                                continue
                    finally:
                        if proc.poll() is None:
                            proc.terminate()
                            try:
                                proc.communicate(timeout=1)
                            except subprocess.TimeoutExpired:
                                proc.kill(); proc.communicate()
                    returncode = proc.returncode
            if returncode or not out.exists():
                raise RuntimeError(f'nec2c failed ({returncode}): {stderr[-2000:]}')
            df = self.readNecImpedance(out, int(ex[0][2]), int(ex[0][3]), z0=z0)
        expected = start + step*np.arange(n)
        if len(df) != n or not np.allclose(df.freq_MHz, expected, atol=.0006, rtol=0):
            raise RuntimeError('Incomplete or unexpected NEC frequency grid')
        self._report_performance('complete', count=n, elapsed=time.monotonic()-started)
        return df

    def parameterizedModel(self, values):
        """Return symbolic source with only selected independent values changed."""
        self.renderModel(values)  # validate before modifying the source
        result = []
        for line in self._source.splitlines():
            if re.match(r'^\s*SY\s+', line, re.I):
                code, sep, comment = line.partition("'")
                for name, value in values.items():
                    pattern = r'(?<![A-Za-z0-9_])(' + re.escape(name) + r'\s*=\s*)[^,\s]+'
                    code = re.sub(pattern, lambda m: m[1] + format(float(value), '.16g'), code)
                line = code + sep + comment
            result.append(line)
        return '\n'.join(result) + '\n'

    @staticmethod
    def _targetWindows(targets, sweep_span=None):
        """Disjoint frequency windows: one independently tracked dip per target."""
        t = np.asarray(targets, dtype=float)
        order = np.argsort(t)
        ordered = t[order]
        if sweep_span is None:
            lo, hi = max(.001, ordered[0]*.7), ordered[-1]*1.3
        else:
            lo, hi = map(float, sweep_span)
        if not np.isfinite([lo, hi]).all() or not 0 < lo < ordered[0] <= ordered[-1] < hi:
            raise ValueError('Targets must lie strictly inside the Design sweep')
        edges = np.r_[lo, (ordered[:-1]+ordered[1:])/2, hi]
        windows = [None]*len(t)
        for i, j in enumerate(order):
            windows[j] = (float(edges[i]), float(edges[i+1]))
        return windows

    @staticmethod
    def _dip(df, target):
        """Return a bracketed power minimum nearest the target, not a flat slope."""
        from scipy.signal import find_peaks
        f = df.freq_MHz.to_numpy(dtype=float)
        power = np.abs(df.Gamma.to_numpy(dtype=complex))**2
        if not np.isfinite(power).all() or np.any(power > 1.001):
            raise ValueError('Invalid or non-passive simulated S11')
        # Ignore changes below the numerical precision of the NEC output.
        peaks, _ = find_peaks(-power, prominence=1e-6)
        if not len(peaks):
            return None
        j = int(min(peaks, key=lambda k: (abs(f[k]-target), power[k])))
        # Fit to actual frequencies (NEC rounds its printed frequency grid).
        x = f[j-1:j+2]-f[j]
        if np.any(np.diff(x) <= 0):
            return None
        a,b,c = np.polyfit(x, power[j-1:j+2], 2)
        if a <= 0:
            return None
        delta = float(np.clip(-b/(2*a), x[0], x[-1]))
        minimum = float(f[j]+delta)
        pmin = float(np.clip(a*delta**2+b*delta+c, 0., 1.))
        mag = math.sqrt(pmin)
        return dict(frequency_MHz=minimum, minimum_swr=(1+mag)/(1-mag) if mag<1 else float('inf'),
                    bracket=(float(f[j-1]), float(f[j+1])))

    def verifyOptimization(self, fit, df=None, *, cancel=None):
        """Independently confirm each minimum with an automatic local NEC sweep.

        The optional broadband DataFrame is for plotting, not acceptance.
        A fresh local sweep avoids rejecting a good fit on a coarse plot grid.
        """
        if fit['mode'] != 'minima':
            return fit
        result = dict(fit)
        tolerance = float(fit['tolerance_kHz'])
        if tolerance < 4.0:
            raise ValueError('Minimum placement tolerance must be at least 4 kHz for NEC verification')
        step = tolerance / 2000.0  # MHz, half the requested tolerance
        details = []
        for item, (lo, hi) in zip(fit['targets'], fit['windows']):
            if cancel is not None and cancel.is_set():
                raise NECStopped()
            target = item['target_MHz']
            # Nine points centered at target, clipped to its assigned window.
            # Covers +/- twice the tolerance, bracketing any acceptable dip.
            left = min(4, max(0, int(math.floor((target-lo)/step+1e-9))))
            right = min(4, max(0, int(math.floor((hi-target)/step+1e-9))))
            entry = dict(item)
            dip = None
            if left >= 1 and right >= 1:
                local = self.simulate(fit['values'], start_MHz=target-left*step,
                                      step_MHz=step, count=left+right+1,
                                      cancel=cancel)
                dip = self._dip(local, target)
            entry['verification_step_kHz'] = step*1000
            entry['verification_minimum_MHz'] = None if dip is None else dip['frequency_MHz']
            entry['verification_offset_kHz'] = None if dip is None else (dip['frequency_MHz']-target)*1000
            entry['verification_swr'] = None if dip is None else dip['minimum_swr']
            entry['verification_confirmed'] = bool(dip is not None and
                abs(entry['verification_offset_kHz']) <= tolerance+1e-6)
            details.append(entry)
        result['targets'] = details
        result['search_converged'] = bool(fit['converged'])
        result['verification_confirmed'] = all(d['verification_confirmed'] for d in details)
        result['converged'] = result['verification_confirmed']
        result['reason'] = ('Independent local NEC sweeps confirm target tolerance'
                            if result['converged'] else
                            'Independent local NEC sweeps did not confirm all targets')
        return result

    def resonanceSensitivity(self, values, names, targets, *, sweep_span,
                             bounds=None, cancel=None, progress=None):
        """Finite-difference SWR-minimum frequencies, in kHz per native unit.

        Independent probes at final dimensions, not the optimizer Jacobian.
        Use a central difference when possible, otherwise a one-sided probe
        inside the supplied bounds. Missing minima invalidate the matrix.
        """
        values = {k: _number(v) for k, v in values.items()}
        names = list(names); targets = list(map(float, targets))
        if not names or len(set(names)) != len(names) or any(n not in values for n in names):
            raise ValueError('Select valid tuning parameters')
        if not targets or len(set(targets)) != len(targets):
            raise ValueError('Enter distinct resonance targets')
        windows = self._targetWindows(targets, sweep_span)
        completed = 0
        total = 1 + 2*len(names)
        def locate(trial, centers, context):
            nonlocal completed
            out = []
            for target, (lo, hi) in zip(centers, windows):
                if progress: progress(completed, total, f'{context} | {target:g} MHz')
                if cancel is not None and cancel.is_set(): raise NECStopped()
                def sweep(a, b, n):
                    return self.simulate(trial, start_MHz=a, step_MHz=(b-a)/(n-1),
                                         count=n, cancel=cancel)
                if hi-lo < .004: raise ValueError('Resonance window too narrow')
                n = min(101, max(3, int((hi-lo)/.002)+1))
                dip = self._dip(sweep(lo, hi, n), target)
                if dip is None:
                    # Retry a finer broad grid before declaring a missing mode.
                    n = min(401, max(3, int((hi-lo)/.002)+1))
                    dip = self._dip(sweep(lo, hi, n), target)
                if dip is None:
                    raise ValueError(f'{context}: no bracketed SWR minimum near {target:g} MHz in {lo:g}-{hi:g} MHz')
                # Refine frequency spacing, not the prominence search extent.
                # A shallow but real dip can have <1e-6 power prominence in a
                # three-point bracket. Keep shoulders on both sides during
                # refinement and expand them if the dip becomes indistinct.
                for _ in range(8):
                    a,b = dip['bracket']
                    old_step = (b-a)/2
                    if old_step <= .00251: break
                    center = dip['frequency_MHz']
                    step = max(.002, old_step/4)
                    refined = None
                    for half_points in (8, 16, 32, 64):
                        left = max(lo, center-half_points*step)
                        right = min(hi, center+half_points*step)
                        count = max(3, int(math.floor((right-left)/step+1e-9))+1)
                        candidate = self._dip(sweep(left, right, count), center)
                        # Track the same minimum; do not substitute a different
                        # mode if the original bracket is lost.
                        if candidate is not None and a-old_step <= candidate['frequency_MHz'] <= b+old_step:
                            refined = candidate
                            break
                    if refined is None:
                        raise ValueError(f'{context}: SWR minimum near {center:.6f} MHz could not be refined (last bracket {a:.6f}-{b:.6f} MHz)')
                    dip = refined
                else:
                    raise ValueError(f'{context}: resonance refinement did not converge near {target:g} MHz')
                out.append(dip['frequency_MHz'])
            completed += 1
            return np.asarray(out)
        base = locate(values, targets, 'Construction model')
        columns, probes = [], []
        for i, name in enumerate(names):
            v = values[name]
            lo, hi = (bounds or {}).get(name, (-np.inf, np.inf))
            h = .005*abs(v) if v else (hi-lo)*.05
            if np.isfinite(hi-lo): h = min(h, .05*(hi-lo))
            if not np.isfinite(h) or h <= 0:
                raise ValueError(f'{name}: zero value needs explicit finite probe bounds')
            a, b = max(lo,v-h), min(hi,v+h)
            if not a <= v <= b or b <= a: raise ValueError(f'{name}: invalid sensitivity probe bounds')
            lower = base if a == v else locate(dict(values, **{name:a}), base, f'{name} = {a:.8g} (lower probe)')
            if a == v: completed += 1
            upper = base if b == v else locate(dict(values, **{name:b}), base, f'{name} = {b:.8g} (upper probe)')
            if b == v: completed += 1
            columns.append(1000*(upper-lower)/(b-a))
            probes.append([float(a),float(b)])
        if progress: progress(total, total, 'NEC sensitivities calculated')
        return dict(source='NEC', parameters=names, targets_MHz=targets,
                    values=values, minima_MHz=base.tolist(),
                    matrix=np.column_stack(columns).tolist(), probes=probes)

    def optimize(self, values, bounds, targets, *, mode='minima',
                 probe_MHz=.02, tolerance_kHz=10., max_evaluations=60,
                 cancel=None, progress=None, sweep_span=None):
        """Find real SWR minima, then fit their frequency errors.

        Every trial searches disjoint frequency windows before refining each
        dip. No antenna-specific parameter-to-resonance assignment is used.
        The alternate SWR objective still minimizes reflection at targets.
        """
        from scipy.optimize import least_squares
        values = {k: _number(v) for k, v in values.items()}
        self.renderModel(values)
        names = list(bounds)
        if not names or any(n not in values for n in names):
            raise ValueError('Select at least one valid tuning parameter')
        low = np.array([bounds[n][0] for n in names], dtype=float)
        high = np.array([bounds[n][1] for n in names], dtype=float)
        initial = np.array([values[n] for n in names])
        if not np.isfinite([low, high, initial]).all() or np.any(low >= high) or np.any(initial < low) or np.any(initial > high):
            raise ValueError('Each enabled parameter needs min <= initial <= max and min < max')
        targets = np.asarray(targets, dtype=float)
        if (targets.ndim != 1 or not len(targets) or not np.isfinite(targets).all()
                or len(np.unique(targets)) != len(targets)):
            raise ValueError('Enter distinct finite target frequencies')
        if mode not in ('minima','swr') or not np.isfinite([probe_MHz,tolerance_kHz]).all() or probe_MHz < .002 or tolerance_kHz <= 0 or np.any(targets <= 2*probe_MHz):
            raise ValueError('Invalid optimizer settings (probe step must be at least 2 kHz)')
        if mode == 'minima' and tolerance_kHz < 4.0:
            raise ValueError('Minimum placement tolerance must be at least 4 kHz for NEC verification')
        if int(max_evaluations) != max_evaluations or max_evaluations < 2*len(names)+2:
            raise ValueError('Evaluation limit is too small for the enabled parameters')
        max_evaluations = int(max_evaluations)
        windows = self._targetWindows(targets, sweep_span)
        if any(hi-lo < .008 for lo,hi in windows):
            raise ValueError('Targets or sweep edges are too close for NEC frequency precision')
        width = high-low
        x0 = (initial-low)/width
        history = []
        best = baseline = None
        cache = {}
        class Budget(Exception): pass
        class TargetMet(Exception): pass
        def check():
            if cancel is not None and cancel.is_set(): raise NECStopped()
        def unpack(x):
            return dict(values, **dict(zip(names, map(float, low+width*x))))
        def report(msg):
            if progress: progress(len(history), max_evaluations, msg)
        def sweep(trial, lo, hi, count):
            check()
            return self.simulate(trial, start_MHz=lo, step_MHz=(hi-lo)/(count-1), count=count, cancel=cancel)
        def find_dip(trial, target, window):
            lo, hi = window
            # Scan the whole assigned window first. If a narrow dip is missed,
            # retry with a finer grid. This is intentionally not a target-only
            # slope test: a dip can start hundreds of kHz away from the target.
            dip = None
            for n in (13, 25, 49):
                n = min(n, max(3, int((hi-lo)/.002)+1))
                df = sweep(trial, lo, hi, n)
                dip = self._dip(df, target)
                if dip is not None: break
            if dip is None: return None
            # Shrink a genuine three-point bracket until the local grid is
            # finer than the requested probe/tolerance (within NEC precision).
            desired = max(.002, min(probe_MHz, tolerance_kHz/2000))
            for _ in range(8):
                a,b = dip['bracket']
                if (b-a)/2 <= desired+1e-9: break
                n = min(7, max(3, int((b-a)/.002)+1))
                local = sweep(trial, a, b, n)
                refined = self._dip(local, dip['frequency_MHz'])
                if refined is None: return None
                dip = refined
            return dip
        def evaluate(x):
            nonlocal best, baseline
            check()
            key = tuple(x)
            if key in cache: return cache[key]
            if len(history) >= max_evaluations: raise Budget()
            trial = unpack(x)
            residual, details = [], []
            for i, (target, window) in enumerate(zip(targets, windows)):
                check(); report(f'Eval {len(history)+1}: target {i+1}/{len(targets)} ({target:g} MHz)')
                if mode == 'minima':
                    dip = find_dip(trial, target, window)
                    if dip is None:
                        # Missing dips are never valid solutions. Keep the
                        # least-squares residual finite for a rejected trial.
                        residual.append((window[1]-window[0])*1000/tolerance_kHz+10.)
                        details.append(dict(target_MHz=float(target), offset_kHz=None, swr=None, minimum_MHz=None))
                    else:
                        offset = (dip['frequency_MHz']-target)*1000
                        residual.append(offset/tolerance_kHz)
                        details.append(dict(target_MHz=float(target), offset_kHz=float(offset),
                                            swr=dip['minimum_swr'], minimum_MHz=dip['frequency_MHz']))
                else:
                    df = sweep(trial, target-2*probe_MHz, target+2*probe_MHz, 5)
                    g = df.Gamma.to_numpy(dtype=complex)
                    if not np.isfinite(g).all() or np.any(np.abs(g)**2>1.001):
                        raise ValueError('Invalid or non-passive simulated S11')
                    residual.extend([g[2].real,g[2].imag])
                    details.append(dict(target_MHz=float(target), offset_kHz=None, swr=float(df.SWR.iloc[2])))
            if mode=='minima' and len(names)>len(targets):
                residual.extend(.01*(x-x0))
            r = np.array(residual)
            score = float(r@r)
            item = dict(values=trial, score=score, targets=details)
            valid = mode!='minima' or all(t['offset_kHz'] is not None for t in details)
            history.append(item)
            if baseline is None:
                baseline=item
                if not valid:
                    missing=', '.join(f"{t['target_MHz']:g}" for t in details if t['offset_kHz'] is None)
                    raise ValueError('Initial model has no bracketed SWR minimum for target(s) '+missing+' MHz. Check model and Design sweep.')
            if valid and (best is None or score < best['score']): best=item
            cache[key] = r
            if mode=='minima':
                summary=', '.join(f"{t['minimum_MHz']:.4f}" if t['minimum_MHz'] is not None else 'missing' for t in details)
                report(f'Eval {len(history)}: minima {summary} MHz; error {score:.5g}')
                if valid and all(abs(t['offset_kHz']) <= tolerance_kHz for t in details):
                    # A feasible candidate, even if evaluated in a Jacobian
                    # probe, is sufficient. Do not waste a full sweep per trial.
                    best=item
                    raise TargetMet()
            else:
                report(f'Eval {len(history)}: objective {score:.5g}')
            return r
        def jac(x):
            base = evaluate(x); columns=[]
            for i in range(len(names)):
                # A 1% step of the allowed interval is usually enough to
                # overcome the rounded NEC output, without relying on units.
                h=.01 if x[i] <= .99 else -.01
                trial=x.copy(); trial[i]+=h
                columns.append((evaluate(trial)-base)/h)
            return np.column_stack(columns)
        reason = 'Evaluation limit reached'
        try:
            fit=least_squares(evaluate,x0,jac=jac,bounds=(0.,1.),
                              ftol=1e-6,xtol=1e-6,gtol=1e-6,
                              max_nfev=max_evaluations)
            reason=str(fit.message)
        except Budget:
            pass
        except TargetMet:
            reason='All tracked minima within frequency tolerance'
        check()
        if best is None: raise RuntimeError('No valid optimizer evaluation')
        converged = (all(t['offset_kHz'] is not None and abs(t['offset_kHz']) <= tolerance_kHz
                         for t in best['targets']) if mode=='minima' else best['score'] < baseline['score'])
        return dict(best, initial=baseline, evaluations=len(history), converged=bool(converged),
                    reason=reason, mode=mode, tolerance_kHz=float(tolerance_kHz), windows=windows)

    @staticmethod
    def readNecImpedance(path, feedTag, feedSegment, *, z0=50.0):
        """Parse the existing nec2c text format for the requested feedpoint."""
        z0 = _number(z0)
        if z0 <= 0:
            raise ValueError('Reference impedance must be positive')
        text = Path(path).read_text(errors='replace')
        sections = re.split(r'FREQUENCY\s*:\s*([\d.Ee+\-]+)\s*MHz', text, flags=re.I)
        rows = []
        for i in range(1, len(sections), 2):
            f = float(sections[i])
            body = sections[i+1].upper()
            if 'ANTENNA INPUT PARAMETERS' not in body:
                raise ValueError(f'No antenna input parameters at {f} MHz')
            block = body.split('ANTENNA INPUT PARAMETERS', 1)[1].splitlines()
            candidates = []
            for line in block[1:12]:
                fields = line.split()
                if len(fields) == 11 and fields[:2] == [str(feedTag), str(feedSegment)]:
                    candidates.append((_number(fields[6]), _number(fields[7])))
            if len(candidates) != 1:
                raise ValueError(f'Expected one feedpoint row at {f} MHz; found {len(candidates)}')
            rows.append((f, *candidates[0]))
        if not rows:
            raise ValueError('No NEC impedance data found')
        df = pd.DataFrame(rows, columns=['freq_MHz', 'R_ohm', 'X_ohm'])
        z = df.R_ohm.to_numpy() + 1j*df.X_ohm.to_numpy()
        if np.any(z == -z0):
            raise ValueError('Reflection coefficient is singular')
        gamma = (z-z0)/(z+z0)
        mag = np.abs(gamma)
        df['Z'], df['Gamma'], df['S11_mag'] = z, gamma, mag
        with np.errstate(divide='ignore', invalid='ignore'):
            df['S11_dB'] = 20*np.log10(mag)
            df['SWR'] = np.where(mag < 1, (1+mag)/(1-mag), np.inf)
        df['S11_phase_deg'] = np.angle(gamma, deg=True)
        df['ReturnLoss'] = -df.S11_dB
        return df