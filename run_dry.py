"""Run the dry benchmark or a custom dry slope offline."""
import argparse
import csv
from pathlib import Path
import sys
import numpy as np
from geometry import Slope, default_bounds
from stability import search, critical_slices


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    for name, unit in [('height', 'slope height, m'), ('angle', 'slope angle, degrees'),
                       ('depth', 'soil depth below toe, m'), ('gamma', 'unit weight, kN/m³'),
                       ('cohesion', 'effective cohesion, kPa'), ('phi', 'friction angle, degrees')]:
        parser.add_argument('--'+name, type=float, default=getattr(Slope(), name), help=unit)
    parser.add_argument('--slices', type=int, default=80, help='slices per arc')
    parser.add_argument('--centers', type=int, default=21, help='centre points along each axis')
    parser.add_argument('--radii', type=int, default=11, help='radius steps, plus feasible toe circle')
    parser.add_argument('--bounds', nargs=4, type=float, metavar=('XMIN','XMAX','YMIN','YMAX'),
                        help='centre limits in m, relative to toe')
    parser.add_argument('--csv', type=Path, help='output directory for two CSV files')
    args = parser.parse_args()
    try:
        soil = Slope(**{name: getattr(args, name) for name in Slope.__dataclass_fields__})
    except ValueError as exc:
        parser.error(str(exc))
    return args, soil


def optional(value):
    return value if np.isfinite(value) else ''


def export(folder, arcs, results, critical):
    folder.mkdir(parents=True, exist_ok=True)
    with (folder/'circles.csv').open('w', newline='', encoding='utf-8') as handle:
        out = csv.writer(handle)
        out.writerow(['arc_id','xc_m','yc_m','radius_m','left_m','right_m','method','status',
                      'fos','iterations','residual','friction_k','lambda','critical'])
        for method, answer in results.items():
            best = answer.best()
            for i, arc in enumerate(arcs):
                out.writerow([i+1,arc.xc,arc.yc,arc.radius,arc.left,arc.right,method,
                              answer.status[i],optional(answer.fos[i]),answer.iterations[i],
                              optional(answer.residual[i]),
                              answer.correction[i] if answer.correction is not None else '',
                              optional(answer.lam[i]) if answer.lam is not None else '',i==best])
    with (folder/'critical_slices.csv').open('w', newline='', encoding='utf-8') as handle:
        out = csv.writer(handle)
        out.writerow(['method','arc_id','slice_id','x_m','base_y_m','width_m','weight_kN_per_m',
                      'normal_kN_per_m','shear_kN_per_m','MP_right_E_kN_per_m'])
        for method, (i,s,normal,shear,right) in critical.items():
            for j, x in enumerate(s.x[0]):
                out.writerow([method,i+1,j+1,x,arcs[i].base(x),s.width[0,0],s.weight[0,j],
                              normal[j],shear[j],right[j] if right is not None else ''])


def main():
    args, soil = parse_args()
    print(f'Dry slope | {soil}')
    try:
        trials, arcs, results = search(soil, args.slices, args.centers, args.radii, args.bounds)
    except ValueError as exc:
        sys.exit(str(exc))
    print(f'{args.centers} x {args.centers} centres | {args.radii} radius steps + toe '
          f'| {trials} circles | {len(arcs)} eligible arcs | {args.slices} slices')
    critical = {}
    for method, answer in results.items():
        i = answer.best()
        print(f'\n{method} | {answer.counts()}')
        if i is None:
            print('FAILED: no converged candidate. No FOS available.')
            continue
        if not np.all(np.isfinite(answer.fos)):
            print('WARNING: incomplete search. Minimum uses converged arcs only.')
        arc = arcs[i]
        bounds = args.bounds or default_bounds(soil)
        if arc.xc in bounds[:2] or arc.yc in bounds[2:]:
            print('WARNING: critical centre on grid boundary. Expand --bounds and retest.')
        print(f'  FOS = {answer.fos[i]:.7f} | arc {i+1} | iterations {answer.iterations[i]} '
              f'| residual {answer.residual[i]:.3g}')
        print(f'  Centre ({arc.xc:.4f}, {arc.yc:.4f}) m | R {arc.radius:.4f} m '
              f'| endpoints x = {arc.left:.4f}, {arc.right:.4f} m')
        if answer.correction is not None:
            factor = answer.correction[i]
            print(f'  Friction-circle lever arm factor K = {factor:.7f}')
            continue
        if answer.lam is not None:
            print(f'  Half-sine lambda {answer.lam[i]:.7f}')
        s, normal, shear, right = critical_slices(soil, arc, args.slices, answer, i)
        critical[method] = i,s,normal,shear,right
        for label, values in [('base normal',normal), ('interslice normal',right)]:
            if values is not None and values.min() < -1e-8*s.weight.sum():
                print(f'  WARNING: tensile {label} force, minimum {values.min():.5f} kN/m.'
                      ' No tension crack model.')
    if args.csv:
        export(args.csv, arcs, results, critical)
    return 0 if all(r.best() is not None for r in results.values()) else 2


if __name__ == '__main__':
    sys.exit(main())
