"""Run independent transient Richards columns on a dry-stage slope geometry."""
import argparse
import csv
from dataclasses import asdict
import json
from pathlib import Path
import sys
import numpy as np
from geometry import Slope
from seepage import Hydraulic, Storm, Controls, simulate, ConvergenceError, GAMMA_W


def write_csv(folder, columns, metadata):
    folder.mkdir(parents=True, exist_ok=True)
    with (folder/'inputs.json').open('w', encoding='utf8') as f:
        json.dump(metadata, f, indent=2, allow_nan=False)
    with (folder/'balance.csv').open('w', newline='') as f:
        out = csv.writer(f)
        out.writerow(['x_m','ground_m','time_h','rain_mm','infiltration_mm','runoff_mm',
                      'base_outflow_mm','change_in_storage_mm','balance_error_mm'])
        for c in columns:
            for j, time in enumerate(c.times):
                out.writerow([c.x,c.ground,time,c.rain[j],c.infiltration[j],c.runoff[j],
                              c.drainage[j],c.storage[j],c.balance[j]])
    with (folder/'profiles.csv').open('w', newline='') as f:
        out = csv.writer(f)
        out.writerow(['x_m','ground_m','time_h','depth_m','head_m','pressure_kPa','theta_m3_m3'])
        for c in columns:
            for j,time in enumerate(c.times):
                out.writerows((f'{c.x:.12g}',f'{c.ground:.12g}',f'{time:.12g}',f'{z:.12g}',
                               f'{h:.12g}',f'{GAMMA_W*h:.12g}',f'{theta:.12g}')
                              for z,h,theta in zip(c.z,c.head[j],c.theta[j]))


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    for defaults, fields in [
        (Slope(),[('height','slope height, m'),('angle','angle from horizontal, degrees'),
                  ('depth','base depth below toe, m')]),
        (Hydraulic(),[('ks','saturated conductivity, mm/h'),('theta_s','saturated volume fraction'),
                      ('theta_r','residual volume fraction'),('alpha','van Genuchten alpha, 1/m'),
                      ('n','van Genuchten exponent')]),
        (Storm(),[('intensity','rainfall, mm/h'),('duration','rain duration, h'),
                  ('post','post-rain time, h'),('dt','output step and upper time step, h')]),
        (Controls(),[('dz','maximum vertical node spacing, m'),
                     ('max_step','internal time step cap, h')])]:
        for key, label in fields:
            parser.add_argument('--'+key.replace('_','-'),type=float,
                                default=getattr(defaults,key),help=label)
    parser.add_argument('--water-table',type=float,default=2.,help='depth below toe, m')
    parser.add_argument('--columns',type=int,default=5,help='number on face including toe and crest')
    parser.add_argument('--backend',choices=['auto','numpy','scipy'],default='auto',
                        help='tridiagonal solver')
    parser.add_argument('--csv',type=Path,help='write full profiles and water balance here')
    args = parser.parse_args()
    try:
        slope = Slope(args.height,args.angle,args.depth)
        soil = Hydraulic(args.ks,args.theta_s,args.theta_r,args.alpha,args.n)
        storm = Storm(args.intensity,args.duration,args.post,args.dt)
        controls = Controls(dz=args.dz,max_step=args.max_step,backend=args.backend)
        results = simulate(slope,args.water_table,soil,storm,controls,args.columns)
    except ValueError as e:
        parser.error(str(e))
    except ConvergenceError as e:
        print(f'FAILED | {e}. No new results exported.',file=sys.stderr)
        return 2
    print(f'Richards 1D | {controls.solver} | {storm.intensity:g} mm/h for {storm.duration:g} h '
          f'+ {storm.post:g} h after rain | {results[0].rain[-1]:g} mm total')
    print('Cumulative depths in mm per unit horizontal area at final time')
    print('  x (m)    intake      runoff   base outflow   storage Δ   max |error|   steps  retries  max it')
    for c in results:
        print(f'{c.x:7.2f} {c.infiltration[-1]:10.5f} {c.runoff[-1]:10.5f} '
              f'{c.drainage[-1]:14.5g} {c.storage[-1]:11.5f} {abs(c.balance).max():13.4g}'
              f'{c.accepted:8d} {c.retries:8d} {c.max_iterations:7d}')
    print('Retries are rejected steps recovered by substepping.')
    print('Pressure at 0.10 m depth (kPa), interpolated where needed')
    print('  x (m)       start     rain end       final')
    for c in results[1:-1]:
        values = [np.interp(0.1,c.z,c.head[j])*GAMMA_W if c.z[-1]>=.1 else np.nan
                  for j in (0, np.searchsorted(c.times,storm.duration), -1)]
        print(f'{c.x:7.2f} '+''.join(f'{v:12.5f}' if np.isfinite(v) else '         n/a' for v in values))
    if args.csv:
        metadata = dict(height_m=slope.height,angle_deg=slope.angle,depth_below_toe_m=slope.depth,
                        water_table_below_toe_m=args.water_table,face_columns=args.columns,
                        hydraulic=asdict(soil),storm=asdict(storm),controls=asdict(controls),
                        actual_backend=controls.solver)
        write_csv(args.csv,results,metadata)
        print(f'Wrote inputs.json, balance.csv and profiles.csv in {args.csv}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
