"""Vertical, mixed-form Richards flow. Internally use m, hours and kPa."""
from dataclasses import dataclass
from math import ceil, isfinite
import numpy as np
from geometry import Slope

try:
    from scipy.linalg import solve_banded
except ModuleNotFoundError:
    solve_banded = None

GAMMA_W = 9.81
BALANCE_LIMIT_MM = 0.001


class ConvergenceError(RuntimeError):
    """A rejected or unresolved step must never appear as a solved profile."""


@dataclass(frozen=True)
class Hydraulic:
    ks: float = 10.0  # mm/h
    theta_s: float = 0.43
    theta_r: float = 0.08
    alpha: float = 1.5  # 1/m
    n: float = 1.6

    def __post_init__(self):
        if not (0 < self.ks <= 1e4 and 0 <= self.theta_r < self.theta_s <= 1
                and 0 < self.alpha <= 100 and 1.05 <= self.n <= 6):
            raise ValueError('Require 0 < Ks <= 10000 mm/h, 0 <= theta_r < theta_s <= 1, '
                             '0 < alpha <= 100 /m, 1.05 <= n <= 6')

    def properties(self, head):
        """Return water content, d(theta)/dh, and unsaturated K in m/h."""
        m = 1 - 1/self.n
        x = self.alpha*np.maximum(-np.asarray(head, dtype=float), 0.)
        a = x**self.n
        se = (1+a)**(-m)
        theta = self.theta_r + (self.theta_s-self.theta_r)*se
        capacity = ((self.theta_s-self.theta_r)*(self.n-1)*self.alpha
                    * x**(self.n-1)*se/(1+a))
        # Avoid cancellation of 1-(a/(1+a))**m in very dry soil.
        with np.errstate(divide='ignore'):
            term = -np.expm1(-m*np.log1p(1/a))
        k = self.ks*0.001*np.sqrt(se)*term**2
        return theta, capacity, k


@dataclass(frozen=True)
class Storm:
    intensity: float = 30.0  # mm/h
    duration: float = 6.0
    post: float = 12.0
    dt: float = 0.25

    def __post_init__(self):
        if not (0 <= self.intensity <= 5000 and 0 <= self.duration <= 8760
                and 0 <= self.post <= 8760 and self.duration+self.post > 0
                and 0 < self.dt <= 24):
            raise ValueError('Check rainfall intensity [0, 5000] mm/h, duration and post '
                             '[0, 8760] h, positive total time and 0 < step <= 24 h')
        if (self.duration+self.post)/self.dt > 50000:
            raise ValueError('More than 50,000 output intervals. Increase dt.')

    def times(self):
        # Restart the reporting grid exactly at rainfall cessation.
        times = [0.]
        for length in (self.duration, self.post):
            start = times[-1]
            if length:
                times.extend(start+i*self.dt for i in range(1,ceil(length/self.dt))
                             if i*self.dt < length-1e-12)
                times.append(start+length)
        return np.array(times)


@dataclass(frozen=True)
class Controls:
    dz: float = 0.00625
    max_step: float = 0.03125
    max_iter: int = 60
    min_step: float = 1e-6
    backend: str = 'auto'

    def __post_init__(self):
        if not (0.001 <= self.dz <= 1 and isinstance(self.max_iter,int)
                and 1 <= self.max_iter <= 500 and 0 < self.min_step <= 1):
            raise ValueError('Use dz in [0.001, 1] m, 1 to 500 iterations and 0 < min step <= 1 h')
        if not self.min_step <= self.max_step <= 24:
            raise ValueError('Require min_step <= max_step <= 24 h')
        if self.backend not in ('auto','numpy','scipy'):
            raise ValueError('Unknown linear solver')
        if self.backend == 'scipy' and solve_banded is None:
            raise ValueError('SciPy was requested but is unavailable. Use auto or numpy.')

    @property
    def solver(self):
        if self.backend != 'auto':
            return self.backend
        return 'scipy' if solve_banded is not None else 'numpy'


def tridiagonal(diag, lower, upper, rhs, backend):
    """Tridiagonal system, no dense matrix."""
    if backend == 'scipy':
        ab = np.zeros((3,len(diag)))
        ab[0,1:], ab[1], ab[2,:-1] = upper, diag, lower
        return solve_banded((1,1),ab,rhs)
    # Thomas elimination, converting to lists avoids NumPy scalar overhead.
    d, e, l, x = diag.tolist(), upper.tolist(), lower.tolist(), rhs.tolist()
    for i in range(1,len(d)):
        factor = l[i-1]/d[i-1]
        d[i] -= factor*e[i-1]
        x[i] -= factor*x[i-1]
    x[-1] /= d[-1]
    for i in range(len(d)-2,-1,-1):
        x[i] = (x[i]-e[i]*x[i+1])/d[i]
    return np.asarray(x)


@dataclass
class Step:
    head: np.ndarray
    infiltration: float  # m over step
    drainage: float
    iterations: int
    residual: float


def advance(old, dz, dt, rain, soil, controls):
    """Single backward Euler step. rain in m/h, depth positive down."""
    h = old.copy()
    theta_old = soil.properties(old)[0]
    volumes = np.full(len(h)-1, dz, dtype=float)
    volumes[0] *= 0.5
    last_delta = 0.
    for it in range(1,controls.max_iter+1):
        theta, capacity, k = soil.properties(h)
        face = 0.5*(k[:-1]+k[1:])
        q = face*(1-np.diff(h)/dz)
        # Residual per node as equivalent metres of water.
        res = volumes*(theta[:-1]-theta_old[:-1]) + dt*q
        res[1:] -= dt*q[:-1]
        intake = res[0]
        res[0] -= rain*dt
        ponded = h[0] == 0. and res[0] <= 0.
        if ponded:
            res[0] = 0.
        error = np.abs(res).sum()
        if error <= 1e-11 and last_delta <= 1e-6 and (h[0] < 0. or ponded or res[0] <= 1e-14):
            infiltration = intake if ponded else rain*dt
            if infiltration < -1e-11:
                raise ConvergenceError('Surface exfiltration outside rainfall-only model')
            return Step(h, max(0.,infiltration), q[-1]*dt, it, error)
        # Quasi-Newton: include the K derivative in the flux Jacobian.
        # Limit adverse signs to preserve a diagonally dominant M-matrix.
        dk = (soil.properties(h+1e-7)[2]-k)/1e-7
        grav = 0.5*dt*(1-np.diff(h)/dz)
        a = dt*face/dz
        above = np.maximum(a*0.05, a+grav*dk[:-1])
        below = np.maximum(a*0.05, a-grav*dk[1:])
        diag = volumes*capacity[:-1] + above
        diag[1:] += below[:-1]
        upper, lower = -below[:-1], -above[:-1]
        if ponded:
            diag[0], upper[0], lower[0] = 1., 0., 0.
        delta = tridiagonal(diag, lower, upper, -res, controls.solver)
        if not np.isfinite(delta).all():
            raise ConvergenceError('Nonfinite linear solve')
        # Project onto h_surface <= 0. If a flux trial crosses zero, solve
        # the constrained system again so its neighbours remain consistent.
        if h[0]+delta[0] > 0.:
            res[1] -= lower[0]*h[0]
            res[0] = h[0]
            diag[0], upper[0], lower[0] = 1., 0., 0.
            delta = tridiagonal(diag, lower, upper, -res, controls.solver)
        if not np.isfinite(delta).all():
            raise ConvergenceError('Nonfinite constrained solve')
        change = np.max(np.abs(delta))
        damping = min(1., 0.75*max(1.,np.max(np.abs(h)))/max(change,1e-30))
        h[:-1] += damping*delta
        h[0] = min(h[0],0.)
        last_delta = change*damping
    raise ConvergenceError(f'iteration limit {controls.max_iter}, last residual {error:.3g} m')


@dataclass
class Column:
    x: float
    ground: float
    z: np.ndarray
    times: np.ndarray
    head: np.ndarray
    theta: np.ndarray
    rain: np.ndarray
    infiltration: np.ndarray
    runoff: np.ndarray
    drainage: np.ndarray
    storage: np.ndarray
    balance: np.ndarray
    accepted: int
    retries: int
    max_iterations: int
    max_residual: float

    @property
    def pressure(self):
        return GAMMA_W*self.head


def simulate_column(x, slope, water_table, soil, storm, controls):
    """Hydrostatic initial head, prescribed bottom head and atmospheric top."""
    if not 0 <= water_table <= slope.depth:
        raise ValueError('Water table depth below toe must be in [0, soil depth]')
    if not isfinite(x) or not -slope.height <= x <= slope.run+2*slope.height:
        raise ValueError('Column x outside slope domain')
    ground = float(slope.ground(x))
    length = slope.depth+ground
    n = max(4,ceil(length/controls.dz))
    times = storm.times()
    if (n+1)*len(times) > 5_000_000:
        raise ValueError('Column grid too large. Increase dz or dt.')
    z = np.linspace(0,length,n+1)
    dz = length/n
    heads = np.empty((len(times),n+1))
    h = z-(ground+water_table)
    heads[0] = h
    infiltration = np.zeros(len(times))
    drainage = np.zeros(len(times))
    runoff = np.zeros(len(times))
    accepted = retries = max_iterations = 0
    max_residual = 0.
    ceiling = min(storm.dt,controls.max_step)
    suggested = ceiling
    for j, end in enumerate(times[1:],1):
        t = times[j-1]
        rate = 0.001*storm.intensity if t < storm.duration else 0.
        infiltration[j], drainage[j] = infiltration[j-1], drainage[j-1]
        runoff[j] = runoff[j-1]
        while t < end:
            dt = min(end-t, suggested)
            if t+dt <= t:
                raise ConvergenceError(f'x={x:g} m, t={t:g} h: time step underflow')
            try:
                with np.errstate(over='raise',invalid='raise',divide='raise'):
                    step = advance(h,dz,dt,rate,soil,controls)
            except (ConvergenceError,ArithmeticError,np.linalg.LinAlgError) as exc:
                retries += 1
                suggested = dt/2
                if suggested < controls.min_step:
                    raise ConvergenceError(f'x={x:g} m, t={t:.8g} h, dt={dt:.3g} h: {exc}') from exc
                continue
            h = step.head
            infiltration[j] += step.infiltration*1000
            drainage[j] += step.drainage*1000
            runoff[j] += max(0., rate*dt-step.infiltration)*1000
            accepted += 1
            max_iterations = max(max_iterations,step.iterations)
            max_residual = max(max_residual,step.residual)
            t = end if end-(t+dt) <= 1e-13*max(1.,abs(end)) else t+dt
            # Regrow after a successful retry, never exceed requested step.
            suggested = min(ceiling, suggested*1.5)
        heads[j] = h
    theta = soil.properties(heads)[0]
    weights = np.full(n+1,dz)
    weights[[0,-1]] *= 0.5
    storage = ((theta-theta[0])*weights).sum(axis=1)*1000
    rainfall = storm.intensity*np.minimum(times,storm.duration)
    if np.max(abs(rainfall-runoff-infiltration)) > BALANCE_LIMIT_MM:
        raise ConvergenceError(f'x={x:g} m: surface partition check failed')
    balance = rainfall-runoff-drainage-storage
    if not np.isfinite(balance).all() or np.abs(balance).max() > BALANCE_LIMIT_MM:
        raise ConvergenceError(f'x={x:g} m: balance check failed, max error {np.abs(balance).max():g} mm')
    return Column(x,ground,z,times,heads,theta,rainfall,infiltration,runoff,drainage,
                  storage,balance,accepted,retries,max_iterations,max_residual)


def simulate(slope=Slope(), water_table=2., soil=Hydraulic(), storm=Storm(),
             controls=Controls(), columns=5):
    """Face stations including toe and crest, plus one on each bench."""
    if not isinstance(columns,int) or not 2 <= columns <= 101:
        raise ValueError('Choose 2 to 101 slope-face columns')
    positions = np.r_[-slope.height,np.linspace(0,slope.run,columns),slope.run+2*slope.height]
    if sum(max(4,ceil((slope.depth+slope.ground(x))/controls.dz))+1 for x in positions
           )*len(storm.times()) > 10_000_000:
        raise ValueError('Grid too large. Reduce columns or increase dz or dt.')
    return [simulate_column(x,slope,water_table,soil,storm,controls) for x in positions]
