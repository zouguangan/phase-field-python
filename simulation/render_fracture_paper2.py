"""Separate 2D/3D field, mechanics and fracture-diagnostic plates."""
import csv,json,hashlib
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from analyze_paired import ROOT,FR,DG,data,BASELINE_SNAPSHOT_TIMES
from paper2_style import FIG,phase_evolution,mechanics_figure
from fracture_observables import calculate
from plot_smoothing import prepare_curves_before_render,RELATIVE_BANDWIDTH,SPATIAL_SIGMA_OVER_H

def rows(folder,name):
    with (folder/name).open() as f:r=list(csv.DictReader(f))
    return {k:np.array([float(row[k]) for row in r]) for k in r[0]}

def format_axes(axes):
    for ax in axes.flat:
        ax.tick_params(labelsize=8,direction='out',length=2,width=.6,pad=2,labelbottom=True,labelleft=True)
        for spine in ax.spines.values():spine.set_visible(True);spine.set_linewidth(.65)
        ax.grid(alpha=.14,lw=.5)

def responses(dim):
    fig,axes=plt.subplots(2,3,figsize=(10.2,4.6));fig.subplots_adjust(left=.075,right=.985,bottom=.12,top=.96,wspace=.30,hspace=.30)
    for row,mode in enumerate(['opening','mixed']):
        folder=FR/('%dd_'%dim+mode);d=data(folder);obs=rows(folder,'fracture_observables.csv');r=rows(folder,'reactions_verified.csv')
        scale=1. if dim==2 else .12
        suffix='' if dim==2 else r' / $L_z$'
        ax=axes[row,0];ax.plot(r['load'],r['weak_resultant']/scale,'k',lw=1.1,label=r'$|R|$' if dim==2 else r'$|R|/L_z$')
        ax.plot(r['load'],r['load_reaction']/scale,color='red',lw=1.1,label=r'$Q_q$' if dim==2 else r'$Q_q/L_z$')
        ax.set(xlabel='q',ylabel=('Opening' if row==0 else 'Mixed')+' reaction');ax.legend(fontsize=7,frameon=False)
        ax=axes[row,1];ax.plot(obs['time'],obs['CMOD_increment'],'k',lw=1.1,label='Opening')
        ax.plot(obs['time'],obs['sliding_increment'],'r',lw=1.1,label='Slip')
        ax.set(xlabel='t',ylabel='Notch displacement jump');ax.legend(fontsize=7,frameon=False)
        ax=axes[row,2];ax.plot(d['time'],d['E_elastic']/scale,'k',lw=1.1,label='Elastic')
        ax.plot(d['time'],d['E_fracture']/scale,'r',lw=1.1,label='Fracture')
        ax.plot(d['time'],(d['E_elastic']+d['E_fracture'])/scale,color='.5',ls='--',lw=.9,label='Stored total')
        ax.set(xlabel='t',ylabel='Stored energy'+suffix);ax.legend(fontsize=6.5,frameon=False)
    format_axes(axes);stem='fracture_%dd_responses'%dim
    prepare_curves_before_render(fig,FIG,stem)
    fig.savefig(FIG/(stem+'.pdf'));fig.savefig(FIG/(stem+'.png'),dpi=170);plt.close(fig);print('Saved',stem,flush=True)

def topology_figure(dim):
    fig,axes=plt.subplots(2,4,figsize=(10.2,4.5));fig.subplots_adjust(left=.075,right=.985,bottom=.12,top=.96,wspace=.44,hspace=.30)
    for row,mode in enumerate(['opening','mixed']):
        folder=FR/('%dd_'%dim+mode);d=data(folder);obs=rows(folder,'fracture_observables.csv');front=rows(folder,'connected_front.csv')
        axes[row,0].plot(front['time'],front['connected_front_x'],'k',lw=1.1)
        axes[row,0].set(xlabel='t',ylabel=('Opening' if row==0 else 'Mixed')+r' front $x_c$',ylim=(.3,1.03))
        axes[row,1].step(obs['time'],obs['load_path_connected_a09'],where='post',color='red',lw=1.1)
        axes[row,1].set(xlabel='t',ylabel='Grip-to-grip connected',yticks=[0,1],ylim=(-.08,1.08))
        axes[row,2].step(obs['time'],obs['significant_material_fragments_a09'],where='post',color='red',lw=1.1)
        axes[row,2].set(xlabel='t',ylabel='Significant fragments',yticks=np.arange(1,max(3,int(obs['significant_material_fragments_a09'].max()))+1))
        axes[row,3].plot(d['time'],2.*np.cumsum(d['viscous_increment'])/(1. if dim==2 else .12),'k',lw=1.1)
        axes[row,3].set(xlabel='t',ylabel='Accumulated viscous work'+('' if dim==2 else r' / $L_z$'))
    format_axes(axes);stem='fracture_%dd_topology'%dim
    prepare_curves_before_render(fig,FIG,stem)
    fig.savefig(FIG/(stem+'.pdf'));fig.savefig(FIG/(stem+'.png'),dpi=170);plt.close(fig);print('Saved',stem,flush=True)

def write_report(summary,dims):
    from render_fracture_volume import SOLID_CAMERA,SOLID_COLORBAR_PAD_INCHES
    for dim in dims:
        records=json.loads((FIG/('fracture_%dd_evolution.json'%dim)).read_text())
        for row in (0,1):
            panels=sorted((r for r in records if r['row']==row),key=lambda r:r['column'])
            assert [r['time'] for r in panels]==list(BASELINE_SNAPSHOT_TIMES)
            if dim==2:assert all(r['display_range']==[0.,1.] and r['colorbar_pad_inches']==.065 for r in panels)
            else:
                assert all(not r['isosurfaces'] and r['lighting'] and r['body_lighting']
                           and not r['section_lighting'] and r['solid_opacity']==1.
                           and r['solid_lower_half'] and r['upper_half_hidden']
                           and r['solid_scalar_coloring'] and r['upper_frame_retained'] and r['section_frame_retained']
                           and r['frame_bounds']==[0.,1.,0.,1.,0.,1.]
                           and r['colorbar_pad_inches']==SOLID_COLORBAR_PAD_INCHES and r['colormap']=='RdBu_r'
                           and r['colorbar_alignment']=='right vertical frame edge'
                           and r['colourbar_bbox'][1:2]==r['right_frame_edge_bbox'][1:2]
                           and r['colourbar_bbox'][3]==r['right_frame_edge_bbox'][3]
                           and abs((r['colourbar_bbox'][0]-r['right_frame_edge_bbox'][0])
                                   *r['colorbar_panel_width_inches']-SOLID_COLORBAR_PAD_INCHES)<1.e-12
                           and r['gallery_spacing']=={'wspace':.14,'hspace':.04}
                           and r['solid_zeta_bounds']==[0.,.5] and r['camera']==SOLID_CAMERA
                           and r['levels']==[]
                           and r['light_count']==3 and not r['section_contours'] and r['section_is_data_slice']
                           and r['section_zeta']==.5 and r['display_range']==[0.,1.] for r in panels)
            assert all(r['preprocessed_before_render'] for r in panels)
        mechanical=json.loads((FIG/('fracture_%dd_mechanics.json'%dim)).read_text())
        assert all(r['time']==BASELINE_SNAPSHOT_TIMES[-1] for r in mechanical)
        assert all(r['preprocessed_before_render'] and r['arrows_use_smoothed_vectors'] for r in mechanical)
        if dim==2:
            assert len(mechanical)==6
            for row in (0,1):
                panels=sorted((r for r in mechanical if r['row']==row),key=lambda r:r['column'])
                assert [r['quantity'] for r in panels]==['displacement_magnitude','sigma_vm_mean','elastic_energy_mean']
                assert all(r['colorbar_location']=='right' and r['panel_variable_text']
                           and r['colorbar_pad_inches']==.065
                           and not r['colorbar_variable_text'] and r['coordinate_axes_visible']
                           and r['row_label']==['Opening load','Mixed load'][row]
                           and not r['time_title'] and r['colormap']=='RdBu_r'
                           and r['panel_title'] and 't=' not in r['panel_title'] for r in panels)
        else:
            assert len(mechanical)==6
            for row in (0,1):
                panels=sorted((r for r in mechanical if r['row']==row),key=lambda r:r['column'])
                assert [r['quantity'] for r in panels]==['displacement_magnitude','sigma_vm_mean','elastic_energy_mean']
                assert all(r['solid_lower_half'] and r['solid_scalar_coloring'] and r['upper_frame_retained']
                           and r['section_frame_retained'] and r['camera']==SOLID_CAMERA
                           and r['body_lighting'] and r['panel_variable_text']==(row==0) and not r['time_title']
                           and bool(r['panel_title'])==(row==0) and r['column_title_shown']==(row==0)
                           and r['colormap']=='RdBu_r' and r['colorbar_pad_inches']==SOLID_COLORBAR_PAD_INCHES
                           and r['colourbar_bbox'][1]==r['right_frame_edge_bbox'][1]
                           and r['colourbar_bbox'][3]==r['right_frame_edge_bbox'][3] for r in panels)
        for stem in ['fracture_%dd_responses'%dim,'fracture_%dd_topology'%dim]:
            sm=json.loads((FIG/(stem+'_smoothing.json')).read_text())
            assert sm['all_main_simulation_traces_preprocessed'] and sm['traces']
    print('Fracture figures checked.')

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--planar',action='store_true')
    parser.add_argument('--skip-observables',action='store_true')
    args=parser.parse_args()
    dims=(2,) if args.planar else (2,3)
    if args.skip_observables:
        summary=json.loads((FIG/'raw_observables_verification.json').read_text())
    else:summary=calculate(['2d_opening','2d_mixed'] if args.planar else None)
    for dim in dims:
        phase_evolution(dim);mechanics_figure(dim);responses(dim);topology_figure(dim)
    write_report(summary,dims)
