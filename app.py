"""Streamlit entry point. Run with sh run.command, or python -m streamlit run app.py."""
import numpy as np
import plotly.graph_objects as go
import streamlit as st
from present import DEFAULTS, FIELDS, make_case, bundle, csv_bytes
from coupled import analyze, study, study_values, METHODS, ConvergenceError
PARAMETER_HELP = {}
PARAMETER_HELP.update(height="Vertical distance from toe to crest; sets the slope size.", angle="Slope face angle measured from the horizontal.", depth="Soil thickness below the toe; sets the model base.", water_table="Initial water table depth below the toe; sets initial pore pressures.")
PARAMETER_HELP.update(gamma="Soil weight per unit volume; sets the driving weight.", cohesion="Effective cohesion: the soil's shear strength at zero effective normal stress.", phi="Effective friction angle: controls strength gained from effective normal stress.", phi_b="Suction angle: controls additional shear strength from matric suction.")
PARAMETER_HELP.update(ks="Saturated hydraulic conductivity; controls how quickly water moves through saturated soil.", theta_s="Saturated volumetric water content: water volume per soil volume at saturation.", theta_r="Residual volumetric water content retained at high suction.", alpha="Van Genuchten parameter controlling the suction scale of the water retention curve.", n="Van Genuchten parameter controlling the shape of the retention curve.")
PARAMETER_HELP.update(intensity="Rainfall rate applied to the slope surface.", duration="Length of the rainfall event.", post="Time simulated after rainfall stops.", dt="Time interval used for the rainfall and stability results.")


PALETTE=['#45D1BE','#FFB56B','#A497FF']
BLUE='#7AB7FF'
st.set_page_config(page_title='SlopeLab | Rainfall analysis',page_icon='🏔️',layout='wide')
st.html("""<style>
.stMain .block-container{padding:3.7rem clamp(1rem,3vw,3rem) 3rem;max-width:1500px}
[data-testid=stSidebar]{background:#121E2D}
[data-testid=stSidebarUserContent]{padding-top:3.5rem}
.stMain h1,.stMain h2,.stMain h3{letter-spacing:-.02em}
.stMain h1{font-size:clamp(1.65rem,2.6vw,2.35rem);padding-bottom:0}
.stMain h3{font-size:1.18rem}
.stMain [data-testid=stCaptionContainer]{color:#abbbce}
.stMain [data-testid=stAlert]{font-size:14px}
.sl-label{color:#67d4c7;letter-spacing:.14em;font-size:11px;font-weight:650}
.sl-strip{display:flex;justify-content:space-between;gap:12px;flex-wrap:wrap;padding:12px 16px;
 background:#152538;border-radius:9px;color:#b8cade;font-size:14px;font-variant-numeric:tabular-nums}
.sl-strip b{color:#f3f8ff}
</style>""")


def plot(fig,x,y,key,height=370):
    fig.update_layout(height=height,margin=dict(l=56,r=14,t=10,b=6),paper_bgcolor='#0E1726',plot_bgcolor='#0E1726',hovermode='x unified' if key=='fos' else 'closest',font=dict(color='#E5EEF5',size=13),legend=dict(orientation='h',y=-.28 if key in ('slope','fos') else -.22,x=0,yanchor='top'),xaxis_title=x,yaxis_title=y)
    fig.update_xaxes(gridcolor='#304154',zerolinecolor='#71859B')
    fig.update_yaxes(gridcolor='#304154',zerolinecolor='#71859B')
    st.plotly_chart(fig,use_container_width=True,key=key,theme=None,config={'displaylogo':False,'responsive':True})



def series(data,key,x,y):
    fig=go.Figure()
    for i,m in enumerate(METHODS):
        values=[r for r in data if r['method']==m]
        fig.add_trace(go.Scatter(x=[r[x] for r in values],y=[r[y] for r in values],
            name=m,mode='lines+markers' if key=='study' or len(values)<5 else 'lines',
            line=dict(color=PALETTE[i],width=2.7),connectgaps=False))
    return fig


METHOD_HELP = {
    'Bishop': 'Divides the sliding soil into slices and balances moments around the centre of a circular slip surface. It ignores shear between slices.',
    'Friction circle': 'Treats the sliding soil as one block. The lever arm of friction accounts for the arc angle and an assumed half-sine distribution of normal stress.',
    'Morgenstern-Price': 'Balances forces and moments together, including normal and shear forces between neighbouring slices.',
}


def water_levels(columns, index):
    """Trace the saturated zone connected to the base, excluding surface ponding."""
    levels = []
    for col in columns:
        h = col.head[index]
        dry = np.flatnonzero(h < 0)
        if not dry.size:
            depth = 0.
        elif dry[-1] == len(h)-1:
            depth = np.nan
        else:
            j = dry[-1]
            depth = np.interp(0., h[j:j+2], col.z[j:j+2])
        levels.append(col.ground-depth)
    return np.asarray(levels)


def section(run,row,levels):
    s=run.case.slope
    xs=[-s.height,0,s.run,s.run+2*s.height]
    ys=[0,0,s.height,s.height]
    fig=go.Figure()
    fig.add_trace(go.Scatter(x=xs+xs[::-1],y=ys+[-s.depth]*4,
        mode='lines',fill='toself',fillcolor='#F1E6CE',line=dict(width=0),showlegend=False,hoverinfo='skip'))
    fig.add_trace(go.Scatter(x=xs,y=ys,name='Ground',mode='lines',line=dict(color='#405B45',width=3)))
    fig.add_trace(go.Scatter(x=[xs[0],xs[-1]],y=[-run.case.water_table]*2,mode='lines',
        name='Initial level',line=dict(dash='dash',color='#728198',width=2)))
    if row['fos'] is not None:
        x=np.linspace(row['left_m'],row['right_m'],161)
        y=row['yc_m']-np.sqrt(np.maximum(0,row['radius_m']**2-(x-row['xc_m'])**2))
        fig.add_trace(go.Scatter(x=np.r_[x,x[::-1]],y=np.r_[y,s.ground(x[::-1])],
            fill='toself',fillcolor='rgba(211,113,52,.20)',mode='lines',line=dict(width=0),
            showlegend=False,hoverinfo='skip'))
        fig.add_trace(go.Scatter(x=x,y=y,mode='lines',name='Critical surface',
                      line=dict(color='#B94625',width=3)))
    stations=[c.x for c in run.columns]
    fig.add_trace(go.Scatter(x=stations+stations[::-1],y=levels.tolist()+[-s.depth]*len(stations),
        mode='lines',line=dict(width=0),fill='toself',fillcolor='rgba(36,144,222,.32)',
        showlegend=False,hoverinfo='skip'))
    fig.add_trace(go.Scatter(x=stations,y=levels,name='Water table',mode='lines+markers',
        line=dict(color='#0064C8',width=3),marker=dict(size=5),
        customdata=levels+run.case.water_table,
        hovertemplate='Water table at %{x:.1f} m<br>Elevation %{y:.4f} m<br>Change %{customdata:+.4f} m<extra></extra>'))
    # Crop unused benches without hiding either end of the selected slip.
    x0=min(-.35*s.height,row.get('left_m',0)-.08*s.height)
    x1=max(s.run+.35*s.height,row.get('right_m',s.run)+.08*s.height)
    fig.update_xaxes(range=[x0,x1])
    fig.update_yaxes(range=[-s.depth-.05*s.height,1.1*s.height],scaleanchor='x',scaleratio=1)
    return fig


def textnum(x):
    return 'Unavailable' if x is None else f'{x:.4f}'


def task(func):
    bar=st.progress(0.,text='Preparing analysis')
    try:
        return func(lambda msg,f:bar.progress(min(float(f),1.),text=msg))
    finally:
        bar.empty()


def inputs():
    with st.sidebar:
        st.title('SlopeLab')
        st.html('<div class="sl-label">MODEL INPUTS</div>')
        advanced=st.toggle('Advanced mode',key='advanced')
        st.caption('Advanced · Groundwater and recovery' if advanced else 'Basic · Slope, soil and rainfall')
        # Persist edits independently of Streamlit widgets hidden by the switch.
        draft=st.session_state.setdefault('draft',DEFAULTS.copy())
        basic={'height','angle','gamma','cohesion','phi','phi_b','intensity','duration'}
        for title,fields in FIELDS.items():
            if title not in ('Geometry','Soil strength','Rainfall'):
                continue
            shown=[f for f in fields if f[0] in basic or (advanced and f[0] in ('post','depth','water_table'))]
            if not shown:
                continue
            with st.expander({'Geometry':'Slope','Soil strength':'Soil properties'}.get(title,title),
                             expanded=title in ('Geometry','Rainfall')):
                for k,label,default,lo,hi,step in shown:
                    fmt='%d' if type(default) is int else ('%.6f' if k in ('angle',) else '%.2f')
                    key='input_'+k
                    if key not in st.session_state:
                        st.session_state[key]=draft[k]
                    draft[k]=st.number_input(label,min_value=lo,max_value=hi,step=step,
                        format=fmt,key=key,help=PARAMETER_HELP.get(k))
        if not advanced and any(draft[k]!=v for k,v in DEFAULTS.items() if k not in basic):
            st.caption('Custom advanced settings are active.')
        if advanced:
            st.caption('For a visible rise during a short storm, try a water table 0.5 m below the toe.')
        params=draft.copy()
        apply=st.button('Run analysis',type='primary',use_container_width=True)
    return params,apply


def playback(run,version,times,cmp):
    state=st.session_state
    key=f'elapsed_{version}'
    storm=run.case.storm
    if key not in state:
        state[key]=times[-1]
    def toggle():
        state.playing=not state.get('playing',False)
        if state.playing and state[key]==times[-1]:
            state[key]=times[0]
    def rewind():
        state.playing=False
        state[key]=times[0]
    choice,play,reset=st.columns([3,1,1],vertical_alignment='bottom')
    method=choice.selectbox('Slip surface method',METHODS,index=2)
    playing=state.get('playing',False)
    play.button('Pause' if playing else 'Play',type='primary',on_click=toggle,use_container_width=True)
    reset.button('Reset',on_click=rewind,use_container_width=True)
    rows=[r for r in run.rows if r['method']==method]

    @st.fragment(run_every=.6 if playing else None)
    def frame():
        if playing and state.get('tick',False):
            i=times.index(state[key])
            if i==len(times)-1:
                state.playing=False
                state.tick=False
                st.rerun()
            state[key]=times[i+1]
        state.tick=playing
        t=st.select_slider('Elapsed time (h)',options=times,key=key)
        i=times.index(t)
        row=rows[i]
        levels=water_levels(run.columns,i)
        phase='No rainfall' if not storm.intensity or not storm.duration else ('Raining' if t<storm.duration else 'After rain')
        toe=levels[1]
        change=toe+run.case.water_table
        shift='&lt;1 mm change' if abs(change)<.001 else f'{change*1000:+,.1f} mm'
        st.html(f"""<div class="sl-strip"><span>{phase} · <b>{t:g} h</b></span>
            <span>Rain total <b>{run.columns[1].rain[i]:.1f} mm</b></span>
            <span>Water level at toe <b>{toe:+.3f} m</b> · {shift}</span>
            <span>Selected FOS <b>{textnum(row['fos'])}</b></span></div>""")
        left,right=st.columns(2)
        with left:
            st.subheader('Slip surface and water table')
            plot(section(run,row,levels),'Distance (m)','Elevation (m)','slope',375)
            if row['fos'] is None:
                st.error('No converged surface at this time.')
            else:
                st.caption(f"Centre ({row['xc_m']:.2f}, {row['yc_m']:.2f}) m · Radius {row['radius_m']:.2f} m"
                           + (f" · K {row['friction_k']:.4f}" if row.get('friction_k') else ''))
            if np.max(np.abs(levels+run.case.water_table))<.001:
                st.caption('The water table overlaps the initial line. Groundwater has moved less than 1 mm.')
        with right:
            st.subheader('Factor of safety over time')
            fig=series(run.rows,'time','time_h','fos')
            if storm.intensity and storm.duration:
                fig.add_vrect(x0=0,x1=storm.duration,fillcolor=BLUE,opacity=.09,line_width=0)
            fig.add_vline(x=t,line_color='#c1d1e3',line_dash='dot')
            for m,color in zip(METHODS,PALETTE):
                current=next(r for r in run.rows if r['time_h']==t and r['method']==m)
                fig.add_trace(go.Scatter(x=[t],y=[current['fos']],mode='markers',showlegend=False,
                    marker=dict(color=color,size=9,line=dict(color='#0e1726',width=1)),hoverinfo='skip'))
            fig.update_yaxes(tickformat='.3f')
            plot(fig,'Elapsed time (h)','Factor of safety','fos',375)
            st.caption('Blue shading marks rain. The dots track all three methods at the selected time.')
    frame()


def main():
    params,apply=inputs()
    st.title('Rainfall-induced slope stability')
    state=st.session_state
    if apply or 'result' not in state:
        try:
            case=make_case(params)
            candidate=task(lambda p:analyze(case,p))
        except (ValueError,ConvergenceError,ArithmeticError) as e:
            state['problem']=str(e)
        else:
            state['playing']=False
            state['applied']=params.copy()
            state['result']=candidate
            state['sweep']=[]
            state['version']=state.get('version',0)+1
            state.pop('problem',None)
            state.pop('archive',None)
    if 'problem' in state:
        st.error('Run failed. '+state['problem']+' Correct the inputs and run again.')
        return
    if params!=state.get('applied',params):
        st.info('Inputs changed. Run analysis to update the displayed results.')
    run=state['result']
    case=run.case
    storm=case.storm
    times=run.columns[0].times.tolist()
    cmp=run.comparison()
    version=state['version']
    st.caption(f'{case.slope.height:g} m slope at {case.slope.angle:.2f}°  ·  {storm.intensity:g} mm/h for '
               f'{storm.duration:g} h  ·  {storm.post:g} h after rain  ·  {run.eligible:,} arcs per time  ·  {len(times)} times')
    st.html("""
    <style>
    .sl-method{background:#182536;border:1px solid #304154;border-radius:12px;color:#e5eef5;
        padding:16px;font-size:15px;line-height:1.45;font-variant-numeric:tabular-nums}
    .sl-method summary{cursor:help;list-style:none;outline-offset:5px}
    .sl-method summary::-webkit-details-marker{display:none}
    .sl-method summary:after{content:none}
    .sl-method summary{font-weight:500}
    .sl-method .sl-value{display:block;font-size:clamp(1.65rem,3.1vw,2.5rem);line-height:1.5}
    .sl-method .sl-help{display:none;padding-top:12px;color:#d3dfeb;font-size:14px}
    .sl-method:hover,.sl-method:focus-within{border-color:#40c6b5}
    .sl-method:hover .sl-help,.sl-method:focus-within .sl-help,.sl-method details[open]+.sl-help{display:block}
    </style>""")
    for card,r,accent in zip(st.columns(3),cmp,PALETTE):
        with card:
            name=r['method']
            change=r['change']
            delta='No comparison' if change is None else f'{change:+.4f} vs no rain'
            colour='#ff9095' if change is not None and change<0 else '#70decb'
            when=f"Lowest at {r['time_h']:g} h" if r['time_h'] is not None else 'No converged arc'
            st.html(f"""<div class="sl-method" style="border-top:3px solid {accent}"><details><summary>
                {name} · min FOS <span aria-hidden="true">ⓘ</span>
                <span class="sl-value">{textnum(r['minimum'])}</span>
                <span style="color:{colour};font-size:14px">{delta}</span>
                <span style="display:block;color:#afc0d0;font-size:13px;margin-top:5px">{when}</span>
                </summary></details><div class="sl-help">{METHOD_HELP[name]}</div></div>""")

    alerts=[]
    for r in cmp:
        if r['failed_arcs']:
            missing=r['missing_times']
            coverage=(f"No result at {missing} of {len(times)} times." if missing else
                      f"Results are available at all {len(times)} times.")
            alerts.append(f"**{r['method']}** could not solve {r['failed_arcs']:,} of "
                          f"{run.eligible*len(times):,} trial calculations. {coverage} "
                          "The lowest FOS excludes unsolved surfaces, so a lower value may have been missed.")
    if any(r.get('edge') for r in run.rows):
        alerts.append('A critical centre reached a grid boundary. Review search bounds.')
    if any(r.get('tension') for r in run.rows):
        alerts.append('Some slices would need soil to carry tension. The model does not simulate cracks, so check these surfaces carefully.')
    if any(r['time_h']==times[-1] for r in cmp):
        alerts.append('The lowest FOS occurs at the last time step for at least one method. Extend the post-rain period in Advanced mode to check for a later minimum.')
    if alerts:
        issues=[]
        if any(r['failed_arcs'] for r in cmp):
            issues.append('unsolved arcs')
        if any(r['missing_times'] for r in cmp):
            issues.append('missing results')
        if any(r.get('tension') for r in run.rows):
            issues.append('tensile contact')
        if any(r.get('edge') for r in run.rows):
            issues.append('search boundary')
        if any(r['time_h']==times[-1] for r in cmp):
            issues.append('minimum at final step')
        with st.expander('Review results  ·  '+'  ·  '.join(issues), icon='⚠️'):
            for message in alerts:
                st.write(message)
    stability,flow,sensitivity,checks=st.tabs(['Stability','Seepage','Parametric study','Checks & export'])
    with stability:
        playback(run,version,times,cmp)
        st.subheader('With and without rainfall')
        st.dataframe([{'Method':r['method'],'No rain':textnum(r['no_rain']),
            'Rain end':textnum(r['rain_end']),'Final':textnum(r['final']),
            'Minimum':textnum(r['minimum']),'Change':textnum(r['change'])} for r in cmp],
            hide_index=True,use_container_width=True)
        st.caption('No rain uses the initial hydrostatic water table and suction. The dry ACADS benchmark excludes both.')
    with flow:
        chosen=st.selectbox('Station along section',range(len(run.columns)),
                 format_func=lambda i:f'x = {run.columns[i].x:.2f} m',index=len(run.columns)//2,key=f'x{version}')
        c=run.columns[chosen]
        left,right=st.columns(2)
        with left:
            st.subheader('Pore-water pressure')
            picks=st.multiselect('Profiles at time (h)',times,default=sorted({0.,storm.duration/2 if storm.duration/2 in times else times[len(times)//3],
                         storm.duration,times[-1]}),key=f'profiles{version}')
            fig=go.Figure()
            for ti in picks:
                fig.add_trace(go.Scatter(x=9.81*c.head[times.index(ti)],y=c.z,mode='lines',name=f'{ti:g} h'))
            fig.update_yaxes(autorange='reversed')
            plot(fig,'Pressure (kPa)','Depth below surface (m)','pressure',430)
            st.caption('Negative pressure indicates matric suction. Drag to inspect the pressure profile.')
        with right:
            st.subheader('Cumulative water balance')
            fig=go.Figure()
            for label,val in [('Rain',c.rain),('Infiltration',c.infiltration),('Runoff',c.runoff),
                              ('Storage change',c.storage),('Base outflow',c.drainage)]:
                fig.add_trace(go.Scatter(x=times,y=val,mode='lines',name=label))
            plot(fig,'Elapsed time (h)','Water depth (mm)','water',430)
            st.caption(f'Final intake {c.infiltration[-1]:.3f} mm · Runoff {c.runoff[-1]:.3f} mm · Peak balance error {abs(c.balance).max():.3g} mm')
    with sensitivity:
        st.subheader('One variable at a time')
        st.caption('Each sample repeats the search at all time points. Enter comma-separated values. The angle study holds the slope height fixed.')
        labels={'intensity':'Intensity (mm/h)','duration':'Rain duration (h)','angle':'Slope angle (°)'}
        entries={}
        for col,(name,values) in zip(st.columns(3),study_values(case).items()):
            entries[name]=col.text_input(labels[name],', '.join(str(v) for v in values),key=f'{version}-{name}')
        if st.button('Run parametric study',type='primary'):
            try:
                samples={k:[float(x) for x in v.split(',')] for k,v in entries.items()}
                if any(not 2<=len(set(v))<=15 for v in samples.values()):
                    raise ValueError('Use 2–15 distinct values per variable.')
                state['sweep']=task(lambda p:study(run,samples,p))
                state.pop('archive',None)
            except ValueError as e:
                st.error(str(e))
                state['sweep']=[]
                state.pop('archive',None)
        if state['sweep']:
            rows=state['sweep']
            if any(r['error'] or r['failed_arcs'] or r['tension'] or r['edge'] for r in rows):
                st.warning('Some study points have convergence, tension or grid warnings. Inspect the table below.')
            for col,name in zip(st.columns(3),labels):
                with col:
                    chart=series([r for r in rows if r['parameter']==name],'study','value','minimum')
                    plot(chart,labels[name],'Minimum FOS',name,340)
            st.dataframe(rows,hide_index=True,use_container_width=True)
            st.download_button('Study CSV',csv_bytes(rows),'study.csv','text/csv')
    with checks:
        st.subheader('Calculation record')
        st.write('Modified friction circle uses a half-sine contact stress distribution. The arc angle determines K, which adjusts the friction lever arm. The exported friction_k field gives the factor for each critical circle.')
        st.caption('A = central angle in radians · K = [1 − (A/π)²] / cos(A/2). The other two methods calculate equilibrium using slices.')
        st.write(f'{case.controls.solver} · {run.trials} trial circles · {run.eligible} eligible arcs · {case.slices} slices per arc')
        st.write(f'Maximum absolute balance error {max(abs(c.balance).max() for c in run.columns):.3g} mm. '
                 f'Recovered substeps {sum(c.retries for c in run.columns)}.')
        st.download_button('FOS history CSV',csv_bytes(run.rows),'fos.csv','text/csv')
        if st.button('Prepare all CSV files'):
            state['archive']=bundle(run,state['sweep'])
        if 'archive' in state:
            st.download_button('Download results ZIP',state['archive'],'SlopeLab_CSV.zip','application/zip')
        st.dataframe(run.rows,hide_index=True,use_container_width=True)
        st.caption('Residuals refer to equilibrium. The critical FOS is conditional on the search and sampled times. Independent 1D flow columns with a fixed base head. For educational use only.')


if __name__=='__main__':
    main()
