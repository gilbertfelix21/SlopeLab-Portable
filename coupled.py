"""One-way transfer of Richards pressures to circular limit equilibrium."""
from collections import Counter
from dataclasses import dataclass, replace
from math import radians, tan
import math
import numpy as np
from geometry import Slope, grid, discretize
from seepage import Hydraulic, Storm, Controls, GAMMA_W, simulate, ConvergenceError
from stability import METHODS, solve, critical_slices


@dataclass(frozen=True)
class Case:
    slope: Slope = Slope()
    soil: Hydraulic = Hydraulic()
    storm: Storm = Storm()
    controls: Controls = Controls()
    water_table: float = 2.
    phi_b: float = 10.
    columns: int = 5
    centers: int = 13
    radii: int = 9
    slices: int = 48
    bounds: tuple = None

    @property
    def box(self):
        h = self.slope.height
        return self.bounds or (-.9*h,.75*self.slope.run,1.1*h,3.8*h)

    def __post_init__(self):
        if not 0 <= self.phi_b <= self.slope.phi:
            raise ValueError('Suction angle must be between 0 and the friction angle.')
        if not 0 <= self.water_table <= self.slope.depth:
            raise ValueError('Water table must lie between toe and lower boundary.')
        for name, low, high in [('columns',2,101),('centers',2,41),('radii',2,31),('slices',10,240)]:
            v = getattr(self,name)
            if not isinstance(v,int) or not low <= v <= high:
                raise ValueError(f'{name} must be an integer between {low} and {high}.')


def strength_intercept(u, slope, phi_b):
    """Net intercept (kPa) in T = [intercept*base_length + N tan(phi)] / F."""
    return (slope.cohesion - np.maximum(u,0)*tan(radians(slope.phi))
            + np.maximum(-u,0)*tan(radians(phi_b)))


class Transfer:
    """Precompute x/depth interpolation stencils for a batch of slip circles."""
    def __init__(self, s, case, cols):
        # Compute the local depth directly from the slice volume.
        depth = s.weight/(case.slope.gamma*s.width)
        self.start = depth-case.slope.ground(s.x)-case.water_table
        xs = np.asarray([c.x for c in cols])
        j = np.searchsorted(xs,s.x,side='right').clip(1,len(cols)-1)
        fraction = (s.x-xs[j-1])/(xs[j]-xs[j-1])
        dz = np.array([c.z[1] for c in cols])
        lengths = np.array([len(c.z) for c in cols])
        offsets = np.cumsum(lengths)-lengths
        self.weights = []
        for station,w in ((j-1,1-fraction),(j,fraction)):
            # The change in head is zero at and below the fixed base.
            a = np.minimum(depth/dz[station], lengths[station]-1)
            index = np.minimum(a.astype(int),lengths[station]-2)
            self.weights.append((offsets[station]+index, a-index, w))

    def pressure(self, delta):
        h = self.start.copy()
        for idx,frac,w in self.weights:
            h += w*((1-frac)*delta[idx]+frac*delta[idx+1])
        return GAMMA_W*h


@dataclass
class Run:
    case: Case
    columns: list
    trials: int
    eligible: int
    rows: list

    def comparison(self):
        result = []
        for method in METHODS:
            values = [r for r in self.rows if r['method']==method]
            valid = [r for r in values if r['fos'] is not None]
            minimum = min(valid,key=lambda r:r['fos']) if valid else {}
            ref = values[0]['fos']
            low = minimum.get('fos')
            end = next(r for r in values if r['time_h']==self.case.storm.duration)
            result.append(dict(method=method,no_rain=ref,rain_end=end['fos'],
                               final=values[-1]['fos'],minimum=low,time_h=minimum.get('time_h'),
                               change=None if ref is None or low is None else low-ref,
                               failed_arcs=sum(r['failed_arcs'] for r in values),
                               missing_times=len(values)-len(valid)))
        return result


def report(case, s, arcs, solution, method, index, pressure):
    a = arcs[index]
    effective_min = inter_min = tension = None
    if method != 'Friction circle':
        adjusted = s.intercept[index:index+1]
        one,n,_,e = critical_slices(case.slope,a,case.slices,solution,index,adjusted)
        effective = n-np.maximum(pressure[index],0)*one.width[0,0]/one.cos[0]
        limit = -1e-8*one.weight.sum()
        effective_min = float(effective.min())
        inter_min = None if e is None else float(e.min())
        tension = bool(effective.min()<limit or (e is not None and e.min()<limit))
    box = case.box
    return dict(friction_k=None if solution.correction is None else float(solution.correction[index]),
                fos=float(solution.fos[index]),xc_m=float(a.xc),yc_m=float(a.yc),radius_m=float(a.radius),left_m=float(a.left),right_m=float(a.right),residual=float(solution.residual[index]),iterations=int(solution.iterations[index]),lambda_mp=None if solution.lam is None else float(solution.lam[index]),min_effective_normal_kN_m=effective_min,min_interslice_kN_m=inter_min,tension=tension,edge=bool(a.xc in box[:2] or a.yc in box[2:]))


def analyze(case=Case(), progress=None, columns=None, **options):
    """Search all eligible circles at every output time, independently per method."""
    if progress:
        progress('Solving vertical infiltration',0.)
    cols = columns if columns is not None else simulate(case.slope,case.water_table,
                          case.soil,case.storm,case.controls,case.columns)
    times = cols[0].times
    if len(cols)!=case.columns+2 or not np.array_equal(times,case.storm.times()):
        raise ValueError('Inconsistent column count or time axis')
    trials, arcs = grid(case.slope,case.centers,case.radii,case.box)
    if not arcs:
        raise ValueError('No eligible arc. Change the centre search bounds or geometry.')
    rows = {(j,m):dict(time_h=float(t),method=m,fos=None,failed_arcs=0,failures=Counter())
            for j,t in enumerate(times) for m in METHODS}
    size = min(1500,100000//case.slices)
    for start in range(0,len(arcs),size):
        batch = arcs[start:start+size]
        s = discretize(case.slope,batch,case.slices)
        stencil = Transfer(s,case,cols)
        for j,t in enumerate(times):
            if progress and j % max(1,len(times)//10)==0:
                progress(f'Searching circles at {t:g} h',.45+.55*(start+len(batch)*j/len(times))/len(arcs))
            delta = np.concatenate([c.head[j]-c.head[0] for c in cols])
            u = stencil.pressure(delta)
            s.intercept = strength_intercept(u,case.slope,case.phi_b)
            s.pore_pressure = np.maximum(u, 0.)
            s.cohesive = case.slope.cohesion + np.maximum(-u, 0.)*tan(radians(case.phi_b))
            for method, solution in solve(s,case.slope,**options).items():
                row = rows[j,method]
                failed = ~np.isfinite(solution.fos)
                row['failed_arcs'] += int(failed.sum())
                row['failures'].update(solution.status[failed].tolist())
                i = solution.best()
                if i is not None and (row['fos'] is None or solution.fos[i]<row['fos']):
                    row.update(report(case,s,batch,solution,method,i,u))
    for row in rows.values():
        row['failures'] = ' | '.join(f'{reason} ({n})' for reason,n in row['failures'].items())
    if progress:
        progress('Complete',1.)
    return Run(case,cols,trials,len(arcs),list(rows.values()))


def study_values(case):
    """Three distinct, bounded variants per variable, including the baseline."""
    def around(x,d,a,b):
        y = max(a,min(b,x-d))
        z = max(a,min(b,x+d))
        vals = {x,y,z}
        if len(vals)<3:
            vals.add((y+z)/2)
        return sorted(vals)
    return dict(intensity=around(case.storm.intensity, max(10,case.storm.intensity/2),0,5000),
                duration=around(case.storm.duration,max(1,case.storm.duration/2),
                                0 if case.storm.post else 0.01,8760),
                angle=around(case.slope.angle,5,5,80))


def study(base, values=None, progress=None):
    """One-at-a-time sweeps. Reuse identical hydraulic profiles for angle changes."""
    case = base.case
    variants = values or study_values(case)
    samples = [(name,float(v)) for name,vals in variants.items() for v in sorted(set(vals))]
    rows = []
    for i,(name,v) in enumerate(samples):
        if name not in ('intensity','duration','angle') or not math.isfinite(v):
            raise ValueError('Invalid study variable or value')
        if progress:
            progress(f'{name.capitalize()} · {v:g}',i/len(samples))
        try:
            if name=='angle':
                alt = replace(case,slope=replace(case.slope,angle=v))
            else:
                alt = replace(case,storm=replace(case.storm,**{name:v}))
            if alt==case:
                result=base
            elif name=='angle':
                positions=np.r_[-alt.slope.height,np.linspace(0,alt.slope.run,alt.columns),
                                alt.slope.run+2*alt.slope.height]
                mapped=[replace(c,x=float(x)) for c,x in zip(base.columns,positions)]
                result=analyze(alt,columns=mapped)
            else:
                result=analyze(alt)
            for r in result.comparison():
                best = [q for q in result.rows if q['method']==r['method'] and q['time_h']==r['time_h']]
                rows.append(dict(parameter=name,value=v,method=r['method'],minimum=r['minimum'],
                    time_h=r['time_h'],failed_arcs=r['failed_arcs'],missing_times=r['missing_times'],
                    edge=best[0].get('edge') if best else None,
                    tension=best[0].get('tension') if best else None,
                    error='No converged arc' if not best else ''))
        except (ValueError,ConvergenceError) as exc:
            for m in METHODS:
                rows.append(dict(parameter=name,value=v,method=m,minimum=None,time_h=None,
                                 failed_arcs=None,missing_times=None,edge=None,tension=None,error=str(exc)))
    if progress:
        progress('Study complete',1.)
    return rows
