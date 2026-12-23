"""Dry or pressure-coupled limit equilibrium. Arrays run from the toe side towards the crest."""
from dataclasses import dataclass
from math import radians, tan
from collections import Counter
import numpy as np
from geometry import grid, discretize

METHODS = ('Bishop', 'Friction circle', 'Morgenstern-Price')
TOL = 1e-9


@dataclass
class Solution:
    fos: np.ndarray
    residual: np.ndarray
    iterations: np.ndarray
    status: np.ndarray
    correction: np.ndarray = None
    lam: np.ndarray = None
    method: np.ndarray = None

    def best(self):
        return int(np.nanargmin(self.fos)) if np.any(np.isfinite(self.fos)) else None

    def counts(self):
        return dict(Counter(self.status.tolist()))


def row_sum(array):
    return np.sum(array, axis=1)


def intercept(s, soil):
    return soil.cohesion if s.intercept is None else s.intercept


def simplified(s, soil, max_steps=64):
    """Bracket the positive root above all slice denominator poles."""
    p = tan(radians(soil.phi))
    q = intercept(s, soil)*s.width + s.weight*p
    drive = s.weight*s.sin
    drive = row_sum(drive)
    lower = np.maximum(0., np.max(-p*s.sin/s.cos, axis=1))
    ok = drive > 1e-12*row_sum(s.weight)
    safe_drive = np.where(ok, drive, 1.)
    upper = lower + row_sum(q/s.cos)/safe_drive
    status = np.where(ok, 'iteration limit', 'nonpositive driving sum').astype('<U48')
    # Bisection requires a monotone resistance function above the poles.
    negative = (q.min(axis=1) < 0) | (q.max(axis=1) <= 0)
    status[negative] = 'nonpositive resistance or mixed signs'
    ok &= ~negative
    steps = np.zeros(len(drive), dtype=int)
    error = np.full(len(drive), np.nan)
    result = np.full(len(drive), np.nan)
    for step in range(1, max_steps+1):
        if not ok.any():
            break
        f = (lower+upper)/2
        denom = f[:, None]*s.cos + p*s.sin
        with np.errstate(divide='ignore', invalid='ignore'):
            g = row_sum(q/denom)/safe_drive - 1
        bad = ok & ((denom.min(axis=1) <= 0) | ~np.isfinite(g))
        status[bad] = 'singular denominator'
        ok &= ~bad
        steps[ok] = step
        error[ok] = abs(g[ok])
        done = ok & (error <= TOL)
        result[done] = f[done]
        status[done] = 'converged'
        ok &= ~done
        lower = np.where(ok & (g > 0), f, lower)
        upper = np.where(ok & (g <= 0), f, upper)
    return Solution(result, error, steps, status)


def mp_balance(s, soil, fos, lam):
    """Return normalized closure equations, contact forces and regularity."""
    f = np.asarray(fos)[:, None]
    p = tan(radians(soil.phi))
    shape = np.sin(np.linspace(0., np.pi, s.weight.shape[1]+1))
    shape[[0, -1]] = 0.
    k = np.asarray(lam)[:, None]*shape
    m = s.cos + (p/f)*s.sin
    v = s.sin - (p/f)*s.cos
    h = (intercept(s, soil)*s.width/s.cos)/f
    dl = m + k[:, :-1]*v
    dr = m + k[:, 1:]*v
    regular = (np.minimum(dl, dr).min(axis=1) > 1e-8) & (f[:, 0] > 0)
    # E_i = a_i E_(i-1) + b_i. A cumulative product evaluates the march
    # for every slice of every trial circle without a Python slice loop.
    product = np.cumprod(dl/dr, axis=1)
    right = product*np.cumsum((h-s.weight*v)/(dr*product), axis=1)
    e = np.column_stack((np.zeros(len(right)), right))
    normal = (s.weight + np.diff(k*e, axis=1) - h*s.sin)/m
    shear = h + p*normal/f
    scale = row_sum(s.weight)
    horizontal = right[:, -1]/scale
    moment = row_sum(shear-s.weight*s.sin)/scale
    regular &= (m.min(axis=1) > 1e-8) & np.isfinite(horizontal) & np.isfinite(moment)
    return horizontal, moment, normal, shear, e, regular


def morgenstern_price(s, soil, initial, max_steps=35):
    """Solve horizontal and moment closure simultaneously using damped Newton."""
    f = np.where(np.isfinite(initial), initial, 1.)
    lam = np.zeros_like(f)
    steps = np.zeros(len(f), dtype=int)
    status = np.full(len(f), 'iteration limit', dtype='<U48')
    error = np.full(len(f), np.nan)
    active = np.ones(len(f), dtype=bool)
    with np.errstate(over='ignore', invalid='ignore', divide='ignore', under='ignore'):
        for i in range(1, max_steps+1):
            h, m, _, _, _, regular = mp_balance(s, soil, f, lam)
            steps[active] = i
            error[active] = np.maximum(abs(h[active]), abs(m[active]))
            status[active & ~regular] = 'singular or irregular force system'
            active &= regular
            done = active & (error <= TOL)
            status[done] = 'converged'
            active &= ~done
            if not active.any():
                break
            df, dk = 1e-6*f, 1e-6
            hf, mf = mp_balance(s, soil, f+df, lam)[:2]
            hk, mk = mp_balance(s, soil, f, lam+dk)[:2]
            a, b = (hf-h)/df, (hk-h)/dk
            c, d = (mf-m)/df, (mk-m)/dk
            det = a*d-b*c
            delta_f = (b*m-d*h)/det
            delta_k = (c*h-a*m)/det
            valid = np.isfinite(delta_f) & np.isfinite(delta_k) & (abs(det) > 1e-15)
            status[active & ~valid] = 'singular Newton Jacobian'
            active &= valid
            damping = np.maximum(1., np.maximum(abs(delta_f)/(0.4*f), abs(delta_k)/0.4))
            f[active] += (delta_f/damping)[active]
            lam[active] += (delta_k/damping)[active]
    success = status == 'converged'
    return Solution(np.where(success, f, np.nan), error, steps, status,
                    lam=np.where(success, lam, np.nan))


def solve(s, soil, max_steps=64, mp_steps=35):
    bishop = simplified(s, soil, max_steps=max_steps)
    fc = friction_circle(s, soil, max_steps=max_steps)
    mp = morgenstern_price(s, soil, bishop.fos, max_steps=mp_steps)
    return dict(zip(METHODS, (bishop, fc, mp)))


def search(soil, slices=80, centers=21, radii=11, bounds=None, **options):
    trials, arcs = grid(soil, centers, radii, bounds)
    if not arcs:
        raise ValueError('No eligible arc in search domain. Change the search bounds.')
    batches = []
    chunk = min(1024, 100000//max(1, slices))
    for j in range(0, len(arcs), chunk):
        s = discretize(soil, arcs[j:j+chunk], slices)
        batches.append(solve(s, soil, **options))
    results = {}
    for method in METHODS:
        columns = {}
        for name in Solution.__dataclass_fields__:
            data = [getattr(batch[method], name) for batch in batches]
            columns[name] = None if data[0] is None else np.concatenate(data)
        results[method] = Solution(**columns)
    return trials, arcs, results


def critical_slices(soil, arc, count, answer, index, adjusted=None):
    """Reconstruct slice forces at the solved F (for Bishop or Morgenstern-Price)."""
    if answer.method is not None and answer.method[index] == 'Friction circle':
        raise ValueError('Friction circle is a whole-mass method; slice forces are unavailable')
    s = discretize(soil, [arc], count)
    s.intercept = adjusted
    f = answer.fos[index]
    if not np.isfinite(f):
        raise ValueError('No forces available for a failed solution')
    if answer.lam is not None:
        _, _, normal, shear, e, _ = mp_balance(s, soil, [f], [answer.lam[index]])
        right = e[0, 1:]
    else:
        p = tan(radians(soil.phi))
        cl = intercept(s, soil)*s.width/s.cos
        normal = (s.weight - cl*s.sin/f)/(s.cos + p*s.sin/f)
        shear = (cl+normal*p)/f
        right = None
    return s, normal[0], shear[0], right


def friction_circle(s, soil, max_steps=64):
    """Modified friction circle. Use a half-sine effective contact distribution.

    For arc angle A and traction proportional to sin(pi*t/A), K is the
    scalar integral divided by the magnitude of the vector integral.
    K=(1-(A/pi)**2)/cos(A/2). Use sinc to avoid cancellation near pi.
    The cohesion/suction moment and pore force are integrated separately.
    """
    angle = 4*np.arctan(2*s.ratio)  # sagitta/chord = tan(A/4)/2
    fraction = angle/np.pi
    k = (2/np.pi)*(1+fraction)/np.sinc((1-fraction)/2)
    kp = k*tan(radians(soil.phi))
    length = s.width/s.cos
    u = getattr(s, 'pore_pressure', 0.)
    c = getattr(s, 'cohesive', intercept(s, soil))
    weight = row_sum(s.weight)
    drive = row_sum(s.weight*s.sin)
    ux = row_sum(-u*length*s.sin)
    uy = row_sum(u*length*s.cos)
    cx = row_sum(c*length*s.cos)
    cy = row_sum(c*length*s.sin)
    cm = row_sum(c*length)
    p = tan(radians(soil.phi))
    safe = np.maximum(drive, 1e-12)
    lo = np.full_like(drive, 1e-9)
    hi = 1. + (cm + kp*(weight + np.hypot(ux,uy) + np.hypot(cx,cy)))/safe
    glo = cm/lo + kp/np.hypot(lo,p)*np.hypot(ux+cx/lo, uy-weight+cy/lo) - drive
    ghi = cm/hi + kp/np.hypot(hi,p)*np.hypot(ux+cx/hi, uy-weight+cy/hi) - drive
    bracketed = (drive > 1e-12*weight) & np.isfinite(glo) & np.isfinite(ghi) & (glo >= 0) & (ghi <= 0)
    for step in range(max_steps):
        f = (lo+hi)/2
        reaction = np.hypot(ux+cx/f, uy-weight+cy/f)
        g = cm/f + (kp/np.hypot(f,p))*reaction - drive
        lo = np.where(g>0, f, lo)
        hi = np.where(g>0, hi, f)
    f = (lo+hi)/2
    reaction = np.hypot(ux+cx/f, uy-weight+cy/f)
    g = cm/f + (kp/np.hypot(f,p))*reaction - drive
    error = np.abs(g)/safe
    valid = bracketed & (weight-uy-cy/f > 0) & np.isfinite(error) & (error < TOL)
    status = np.where(valid, 'converged', np.where(bracketed & np.isfinite(error) & (error >= TOL), 'iteration limit', 'no admissible friction-circle root'))
    return Solution(np.where(valid, f, np.nan), error, np.full(len(f), max_steps), status, correction=k, method=np.full(len(f), 'Friction circle'))
