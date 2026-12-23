"""Data shared by the Streamlit app, offline viewer and local fallback."""
from dataclasses import asdict
from io import BytesIO, StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import csv
import json
import zipfile
import numpy as np
from coupled import Case, Storm, Slope, Controls, Hydraulic, analyze, study
from run_seepage import write_csv

ROOT=Path(__file__).resolve().parent
FIELDS={
    'Geometry': [
        ('height','Slope height (m)',10.,.1,500.,.5),
        ('angle','Slope angle (°)',Slope().angle,5.,80.,1.),
        ('depth','Soil below toe (m)',5.,.01,1000.,.5),
        ('water_table','Water table below toe (m)',2.,0.,1000.,.25)],
    'Soil strength': [
        ('gamma','Unit weight (kN/m³)',20.,1.,40.,.5),
        ('cohesion','Cohesion c′ (kPa)',3.,0.,5000.,.5),
        ('phi','Friction angle φ′ (°)',19.6,0.,60.,.5),
        ('phi_b','Suction angle φᵇ (°)',10.,0.,60.,.5)],
    'Hydraulics': [
        ('ks','Saturated Ks (mm/h)',10.,.000001,10000.,1.),
        ('theta_s','Saturated θs (m³/m³)',.43,.0001,1.,.01),
        ('theta_r','Residual θr (m³/m³)',.08,0.,.9999,.01),
        ('alpha','van Genuchten α (1/m)',1.5,.0001,100.,.1),
        ('n','van Genuchten n',1.6,1.05,6.,.1)],
    'Rainfall': [
        ('intensity','Intensity (mm/h)',30.,0.,5000.,5.),
        ('duration','Rain duration (h)',6.,0.,8760.,1.),
        ('post','Post-rain period (h)',12.,0.,8760.,1.),
        ('dt','Time step (h)',.25,.001,24.,.05)],
    'Numerical settings': [
        ('columns','Face columns',5,2,101,1),('slices','Slices per arc',48,10,240,8),
        ('centers','Grid points per axis',13,2,41,2),('radii','Radius steps',9,2,31,1),
        ('dz','Vertical spacing (m)',.00625,.001,1.,.001),
        ('max_step','Internal step cap (h)',.03125,.000001,24.,.01)]
}
DEFAULTS={f[0]:f[2] for fields in FIELDS.values() for f in fields}


def make_case(values):
    if not isinstance(values,dict) or set(values)-set(DEFAULTS):
        raise ValueError('Invalid parameter names')
    p={**DEFAULTS,**values}
    for fields in FIELDS.values():
        for k,label,v,lo,hi,step in fields:
            a=p[k]
            if type(a) not in (int,float) or not lo<=a<=hi:
                raise ValueError(f'{label} must be between {lo} and {hi}.')
            if type(v) is int:
                if int(a)!=a:
                    raise ValueError(label+' must be an integer.')
                p[k]=int(a)
    def build(cls):
        return cls(**{k:p[k] for k in cls.__dataclass_fields__ if k in p})
    return Case(slope=build(Slope),soil=build(Hydraulic),storm=build(Storm),
                controls=build(Controls),**{k:p[k] for k in ('water_table','phi_b',
                'columns','centers','radii','slices')})


def flat_inputs(case):
    data=asdict(case)
    for key in ('slope','storm','soil','controls'):
        data.update(data.pop(key))
    return {k:data[k] for k in DEFAULTS}


def csv_bytes(rows):
    file=StringIO()
    if rows:
        keys=list(dict.fromkeys(k for row in rows for k in row))
        out=csv.DictWriter(file,fieldnames=keys)
        out.writeheader()
        out.writerows(rows)
    return file.getvalue().encode('utf-8')


def bundle(run, sweep):
    """Export full node data even when browser plots are subsampled."""
    mem=BytesIO()
    with TemporaryDirectory() as directory, zipfile.ZipFile(mem,'w',zipfile.ZIP_DEFLATED) as archive:
        folder=Path(directory)
        write_csv(folder,run.columns,flat_inputs(run.case))
        for path in sorted(folder.iterdir()):
            archive.write(path,path.name)
        for name,rows in [('fos',run.rows),('comparison',run.comparison()),('study',sweep)]:
            if rows:
                archive.writestr(name+'.csv',csv_bytes(rows))
        archive.writestr('solver.json',json.dumps(dict(solver=run.case.controls.solver,
                eligible=run.eligible,trials=run.trials,centre_bounds=run.case.box,
                retries=[c.retries for c in run.columns])))
    return mem.getvalue()


def package(run, sweep=None):
    c0=run.columns[0]
    stations=[]
    for c in run.columns:
        # Keep native nodes near the surface and representative deep nodes.
        near=np.flatnonzero(c.z<=1)
        indices=np.unique(np.r_[np.linspace(0,near[-1],min(180,len(near)),dtype=int),
                   np.linspace(0,len(c.z)-1,min(110,len(c.z)),dtype=int)])
        stations.append(dict(x=float(c.x),z=c.z[indices].round(8).tolist(),
                  u=(c.head[:,indices]*9.81).round(7).tolist(),
                  intake=c.infiltration.tolist(),runoff=c.runoff.tolist(),
                  storage=c.storage.tolist(),outflow=c.drainage.tolist(),
                  balance=c.balance.tolist(),retries=c.retries))
    return dict(inputs=flat_inputs(run.case),times=c0.times.tolist(),rain=c0.rain.tolist(),
                stations=stations,rows=run.rows,comparison=run.comparison(),study=sweep or [],
                trials=run.trials,eligible=run.eligible,backend=run.case.controls.solver,
                maxerr=float(max(abs(c.balance).max() for c in run.columns)))


def html(data,live=False):
    template=(ROOT/'viewer.html').read_text(encoding='utf8')
    return (template.replace('/*FIELDS*/null',json.dumps(FIELDS))
            .replace('/*LIVE*/false',json.dumps(live))
            .replace('/*DATA*/null',json.dumps(data,allow_nan=False,separators=(',',':')).replace('<','\\u003c')))


def snapshot(folder,values=None,include_study=True):
    folder.mkdir(parents=True,exist_ok=True)
    run=analyze(make_case(values or {}))
    sweep=study(run) if include_study else []
    (folder/'SlopeLab_Results.html').write_text(html(package(run,sweep)),encoding='utf8')
    (folder/'SlopeLab_CSV.zip').write_bytes(bundle(run,sweep))
    for row in run.comparison():
        print(row)


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description='Run SlopeLab without a web server')
    parser.add_argument('--inputs',type=Path,help='Flat inputs.json from a results export')
    parser.add_argument('--out',type=Path,default=Path('results'))
    parser.add_argument('--skip-study',action='store_true')
    args=parser.parse_args()
    values=json.loads(args.inputs.read_text()) if args.inputs else {}
    snapshot(args.out,values,not args.skip_study)
