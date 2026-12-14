"""Final-time mechanical fields on the same solid section geometry as Figure 7."""
import json
import numpy as np
from paper2_style import (FIG,CACHE,H,ELL,DISPLAY_SIGMA,MECHANICAL_NAMES,MECHANICAL_TITLES,
    common_snapshots,read,probe_fields,gaussian,resample,bar_vertical,plt)
from fracture_observables import mechanics
from plot_smoothing import cache_spatial_field
from render_fracture_volume import render_solid_section,SOLID_COLORBAR_PAD_INCHES
from matplotlib.ticker import ScalarFormatter

def mechanical_volume(path,physical_thickness=H,ell=ELL,display_sigma=DISPLAY_SIGMA,figure_folder=FIG,
                      xy_intervals=160,z_intervals=6,boundary_epsilon=1.e-8):
    g,energy=mechanics(read(path));n=xy_intervals;nz=z_intervals
    z,y,x=np.meshgrid(np.linspace(0,physical_thickness,nz+1),np.linspace(0,1,n+1),np.linspace(0,1,n+1),indexing='ij')
    fields,valid=probe_fields(g,np.column_stack([x.ravel(),y.ravel(),z.ravel()]),
        ['displacement','damage_raw','sigma_vm_mean','elastic_energy_mean'],boundary_epsilon=boundary_epsilon)
    shape=x.shape;mask=valid.reshape(shape)
    def filtered(values,sigma):
        values=np.asarray(values).reshape(shape);widths=[sigma/(physical_thickness/nz),sigma*n,sigma*n]
        weight=gaussian(mask.astype(float),widths)
        out=gaussian(np.where(mask,values,0.),widths)/np.maximum(weight,1.e-12)
        return np.clip(out,values[mask].min(),values[mask].max())
    volume={}
    for component in range(3):volume['u_display_%d'%component]=filtered(fields['displacement'][:,component],display_sigma)
    volume['displacement_magnitude']=np.sqrt(sum(volume['u_display_%d'%i]**2 for i in range(3)))
    volume['displacement_y']=volume['u_display_1'].copy()
    for name in ('sigma_vm_mean','elastic_energy_mean'):volume[name]=filtered(fields[name],1.8*ell/3.)
    volume['damage_raw']=filtered(fields['damage_raw'],display_sigma)
    maps={name:np.where(mask[nz//2],values[nz//2],np.nan) for name,values in volume.items()}
    arrays=dict(maps,x=x[nz//2],y=y[nz//2],valid=mask[nz//2],volume_valid=mask)
    arrays.update({'volume_'+name:values for name,values in volume.items()})
    processed=cache_spatial_field(figure_folder,path,'mechanics_solid',arrays,
        {'dimension':3,'gaussian_sigma_physical':display_sigma,'vector_components_smoothed':True,
         'scalar_gaussian_sigma_physical':{'sigma_vm_mean':1.8*ell/3.,'elastic_energy_mean':1.8*ell/3.},
         'volume_sampling_intervals':[n,n,nz],'notch_void_masked_by_actual_geometry':True})
    phase=resample(volume['damage_raw'],2)
    return volume,maps,phase,processed,energy

def mechanics_solid_figure(reuse_panels=False):
    fig,axes=plt.subplots(2,3,figsize=(10.,5.9))
    fig.subplots_adjust(left=.045,right=.945,bottom=.04,top=.95,wspace=.10,hspace=.04)
    records=[]
    previous=json.loads((FIG/'fracture_3d_mechanics.json').read_text()) if reuse_panels else None
    for row,mode in enumerate(['opening','mixed']):
        time,_,path=common_snapshots(mode)[-1]
        if not reuse_panels:volume,maps,phase,processed,energy=mechanical_volume(path)
        for col,source_col in enumerate((0,2,3)):
            name=MECHANICAL_NAMES[source_col]
            png=CACHE/('mechanics_final_solid_%s_%s.png'%(mode,name))
            if reuse_panels:
                meta=dict(previous[row*3+col]);assert meta['quantity']==name and meta['time']==time and png.is_file()
                lo,hi=meta['range'];energy=meta['physical_elastic_energy']
            else:
                lo=float(volume[name].min());hi=max(float(volume[name].max()),lo+1.e-14)
                image=resample(volume[name],2,value_range=(lo,hi))
                metadata={'dimension':3,'source':str(path),'preprocessed_before_render':True,
                    'processed_array':processed,'gaussian_sigma_physical':DISPLAY_SIGMA if col==0 else 1.8*ELL/3.}
                meta=render_solid_section(path,png,display_image=(image,metadata),scalar_range=(lo,hi),
                                          phase_image=phase,vector_maps=maps if col==0 else None)
            ax=axes[row,col];ax.imshow(plt.imread(png));ax.axis('off')
            if col==0:ax.text(-.03,.5,['Opening load','Mixed load'][row],rotation=90,ha='right',va='center',
                             transform=ax.transAxes,fontsize=10)
            panel_width=ax.get_position().width*fig.get_size_inches()[0]
            meta['colourbar_bbox'][0]=meta['right_frame_edge_bbox'][0]+SOLID_COLORBAR_PAD_INCHES/panel_width
            cb=bar_vertical(ax,'RdBu_r',lo,hi,[lo,(lo+hi)/2.,hi],meta['colourbar_bbox'])
            formatter=ScalarFormatter(useMathText=True,useOffset=False);formatter.set_powerlimits((-2,2))
            cb.formatter=formatter;cb.update_ticks();cb.ax.tick_params(labelsize=7,pad=1)
            formatter.set_locs(cb.get_ticks());multiplier=formatter.get_offset()
            cb.ax.yaxis.get_offset_text().set_visible(False)
            if multiplier:
                cb.ax.text(0.,1.08,multiplier,transform=cb.ax.transAxes,
                           ha='left',va='bottom',fontsize=7,clip_on=False)
            if row==0:ax.set_title(MECHANICAL_TITLES[source_col],fontsize=9,pad=3)
            meta.update({'case':'3d_'+mode,'time':time,'quantity':name,'row':row,'column':col,'layout':[2,3],
                'range':[lo,hi],'physical_elastic_energy':energy,'arrows_use_smoothed_vectors':True,
                'displacement_arrows':col==0,'panel_variable_text':row==0,'panel_title':ax.get_title(),'time_title':False,
                'column_title':MECHANICAL_TITLES[source_col],'column_title_shown':row==0,
                'colorbar_pad_inches':SOLID_COLORBAR_PAD_INCHES,'colorbar_panel_width_inches':panel_width,
                'colorbar_multiplier':multiplier,'colorbar_multiplier_position':'above colorbar, extending right',
                'solid_scalar_source':'Gaussian-smoothed three-dimensional '+name,
                'gallery_spacing':{'wspace':.10,'hspace':.04}})
            records.append(meta)
    stem='fracture_3d_mechanics';fig.savefig(FIG/(stem+'.pdf'),dpi=320)
    fig.savefig(FIG/(stem+'.png'),dpi=190);plt.close(fig)
    (FIG/(stem+'.json')).write_text(json.dumps(records,indent=2),encoding='utf8')
    print('Saved final-time solid mechanics plate',flush=True)

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--reuse-panels',action='store_true')
    mechanics_solid_figure(reuse_panels=parser.parse_args().reuse_panels)
