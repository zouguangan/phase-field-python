"""Display preprocessing, separate from every solver and quantitative check.

Curve artists are prepared before the first canvas render. Binary/integer
histories retain their discrete state values.
"""
from pathlib import Path
import csv,json
import numpy as np

RELATIVE_BANDWIDTH=.025
CURVE_SAMPLES=801
SPATIAL_SIGMA_OVER_H=.8

def smooth_trace(x,y,logarithmic=False,discrete=False):
    x=np.asarray(x,dtype=float);y=np.asarray(y,dtype=float)
    assert x.ndim==y.ndim==1 and len(x)==len(y)>=2
    assert np.isfinite(x).all() and np.isfinite(y).all() and np.all(np.diff(x)>0.)
    floor=1.e-18
    work=np.log10(np.maximum(y,floor)) if logarithmic else y.copy()
    grid=np.linspace(x[0],x[-1],CURVE_SAMPLES)
    if discrete:
        sample=work[np.clip(np.searchsorted(x,grid,side='right')-1,0,len(x)-1)]
        return grid,10.**sample if logarithmic else sample
    else:sample=np.interp(grid,x,work)
    sigma=RELATIVE_BANDWIDTH*(len(grid)-1);radius=int(np.ceil(3.*sigma))
    k=np.arange(-radius,radius+1);weights=np.exp(-.5*(k/sigma)**2);weights/=weights.sum()
    smoothed=np.convolve(np.pad(sample,(radius,radius),mode='reflect'),weights,mode='valid')
    # Smooth endpoint anchors retain the actual initial and final values.
    s=np.linspace(0.,1.,len(grid));width=2.*RELATIVE_BANDWIDTH
    smoothed+=(work[0]-smoothed[0])*np.exp(-.5*(s/width)**2)
    smoothed+=(work[-1]-smoothed[-1])*np.exp(-.5*((1.-s)/width)**2)
    np.clip(smoothed,work.min(),work.max(),out=smoothed)
    tol=64.*np.finfo(float).eps*max(float(np.max(abs(work))),np.finfo(float).tiny)
    if np.all(np.diff(work)>=-tol):smoothed=np.maximum.accumulate(smoothed)
    elif np.all(np.diff(work)<=tol):smoothed=np.minimum.accumulate(smoothed)
    smoothed[0]=work[0];smoothed[-1]=work[-1]
    result=10.**smoothed if logarithmic else smoothed
    return grid,result

def prepare_curves_before_render(fig,folder,stem):
    """Preprocess all simulated lines, preserving analytical reference lines."""
    folder=Path(folder);out=folder/'smoothed_curves'/stem;out.mkdir(parents=True,exist_ok=True)
    records=[]
    for ai,ax in enumerate(fig.axes):
        for li,line in enumerate(list(ax.lines)):
            if getattr(line,'_plot_preprocessed',False) or getattr(line,'_raw_reference',False):continue
            # axhline uses a blended transform and is a prescribed threshold.
            if line.get_transform() is not ax.transData:continue
            x=np.asarray(line.get_xdata(),dtype=float);y=np.asarray(line.get_ydata(),dtype=float)
            if len(x)<3:continue
            discrete=line.get_drawstyle().startswith('steps')
            logarithmic=ax.get_yscale()=='log'
            xs,ys=smooth_trace(x,y,logarithmic=logarithmic,discrete=discrete)
            prefix='axis_%02d_line_%02d'%(ai,li)
            with (out/(prefix+'_smoothed.csv')).open('w',newline='') as f:
                w=csv.writer(f);w.writerow(['abscissa','smoothed_display_value']);w.writerows(zip(xs,ys))
            with (out/(prefix+'_samples.csv')).open('w',newline='') as f:
                w=csv.writer(f);w.writerow(['abscissa','original_plot_sample']);w.writerows(zip(x,y))
            line.set_data(xs,ys);line.set_drawstyle('steps-post' if discrete else 'default');line._plot_preprocessed=True
            raw_y=np.maximum(y,1.e-18) if logarithmic else y
            marker=ax.plot(x,raw_y,linestyle='None',marker='.',markersize=2.,alpha=.28,
                           color=line.get_color(),label='_nolegend_')[0]
            marker._raw_reference=True
            if discrete:
                label=ax.get_ylabel()
                if 'connected' in label.lower():label='Connectivity'
                elif 'fragments' in label.lower():label='Fragments'
                ax.set_ylabel(label)
            record={'axis':ai,'line':li,'label':line.get_label(),'xlabel':ax.get_xlabel(),'ylabel':ax.get_ylabel(),
                'preprocessed_before_render':True,'method':'right-continuous state history' if discrete else 'reflected Gaussian on a uniform grid with endpoint/range constraints',
                'relative_bandwidth':RELATIVE_BANDWIDTH,'absolute_bandwidth':RELATIVE_BANDWIDTH*float(x[-1]-x[0]),
                'samples':len(x),'display_samples':len(xs),'logarithmic_smoothing':logarithmic,
                'categorical_display_index':discrete,'raw_reference_markers':True,
                'original_plot_range':[float(y.min()),float(y.max())],
                'smoothed_display_range':[float(ys.min()),float(ys.max())],
                'processed_csv':str((out/(prefix+'_smoothed.csv')).relative_to(folder))}
            records.append(record)
        ax.relim();ax.autoscale_view()
    assert records,stem+' contains no preprocessed curves'
    report={'figure':stem,'all_main_simulation_traces_preprocessed':True,
            'original_quantitative_data_modified':False,'traces':records}
    (folder/(stem+'_smoothing.json')).write_text(json.dumps(report,indent=2),encoding='utf8')
    return report

def cache_spatial_field(folder,source,kind,arrays,metadata):
    source=Path(source);folder=Path(folder)/'smoothed_fields';folder.mkdir(parents=True,exist_ok=True)
    stem=source.parent.name+'_'+source.stem+'_'+kind
    path=folder/(stem+'.npz');np.savez_compressed(path,**arrays)
    record=dict(metadata);record.update({'source':str(source),'preprocessed_before_render':True,
        'processed_array':path.name,'original_quantitative_data_modified':False})
    (folder/(stem+'.json')).write_text(json.dumps(record,indent=2),encoding='utf8')
    return str(path)
