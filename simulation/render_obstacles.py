"""Matched opening/mixed inclusion plates in 2D and true 3D."""
import csv,json,hashlib,sys
from pathlib import Path
import numpy as np
import vtk
from vtkmodules.util.numpy_support import vtk_to_numpy,numpy_to_vtk
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from matplotlib.collections import LineCollection
from matplotlib.ticker import ScalarFormatter
import paper2_style as style
from analyze_paired import ROOT,data,params,files,read,field,times_files
from analyze_obstacles import OB,NAMES,plate_cases
from fracture_observables import mechanics
from render_fracture_paper2 import format_axes,rows
from plot_smoothing import prepare_curves_before_render,cache_spatial_field,RELATIVE_BANDWIDTH,SPATIAL_SIGMA_OVER_H
from render_fracture_volume import render_solid_section,SOLID_CAMERA,SOLID_COLORBAR_PAD_INCHES
from render_mechanics_solid import mechanical_volume

FIG=OB/'paper2_figures';FIG.mkdir(exist_ok=True)
CACHE=FIG/'render_cache';CACHE.mkdir(exist_ok=True)
# This study is a physical unit cube, without thickness exaggeration.
style.H=1.;style.ELL=.09;style.DISPLAY_SIGMA=SPATIAL_SIGMA_OVER_H*.09/3.
TIMES=[0.,.4,.6,1.]

def cases(dim):return plate_cases(dim)

def row_label(row):return ['Opening load','Mixed load'][row]

def states(name):
    mapping=times_files(OB/name)
    assert abs(max(mapping)-1.)<1.e-9,name+' incomplete'
    assert all(time in mapping for time in TIMES)
    return [(time,mapping[time]) for time in TIMES]

def body_grid(g):
    g=style.volume_grid(g)
    ids=np.flatnonzero(vtk_to_numpy(g.GetCellData().GetArray('inclusion_region'))>.5)
    extract=vtk.vtkExtractCells();extract.SetInputData(g);lst=vtk.vtkIdList()
    for i in ids:lst.InsertNextId(int(i))
    extract.SetCellList(lst);extract.Update();return extract.GetOutput()

def body_surface(g):
    surface=vtk.vtkDataSetSurfaceFilter();surface.SetInputData(body_grid(g));surface.Update()
    return surface.GetOutput()

def body_actor(g,section=False,lower_half=False):
    if lower_half:
        plane=vtk.vtkPlane();plane.SetOrigin(0,0,.5);plane.SetNormal(0,0,1)
        clip=vtk.vtkClipDataSet();clip.SetInputData(body_grid(g));clip.SetClipFunction(plane);clip.InsideOutOn()
        skin=vtk.vtkDataSetSurfaceFilter();skin.SetInputConnection(clip.GetOutputPort());skin.Update();surface=skin.GetOutput()
    else:surface=body_surface(g)
    if section:
        plane=vtk.vtkPlane();plane.SetOrigin(.6,.5,.5);plane.SetNormal(0,0,1)
        cutter=vtk.vtkCutter();cutter.SetInputData(surface);cutter.SetCutFunction(plane);cutter.Update()
        mapper=vtk.vtkPolyDataMapper();mapper.SetInputData(cutter.GetOutput());mapper.ScalarVisibilityOff()
        actor=vtk.vtkActor();actor.SetMapper(mapper);actor.SetPosition(0.,0.,.002)
        actor.GetProperty().SetColor(.12,.12,.12);actor.GetProperty().SetLineWidth(2.6);actor.GetProperty().LightingOff()
        return actor
    normals=vtk.vtkPolyDataNormals();normals.SetInputData(surface);normals.ConsistencyOn();normals.AutoOrientNormalsOn();normals.SplittingOn();normals.SetFeatureAngle(45);normals.Update()
    mapper=vtk.vtkPolyDataMapper();mapper.SetInputConnection(normals.GetOutputPort());mapper.ScalarVisibilityOff()
    mapper.SetResolveCoincidentTopologyToPolygonOffset();mapper.SetRelativeCoincidentTopologyPolygonOffsetParameters(-2.,-2.)
    actor=vtk.vtkActor();actor.SetMapper(mapper);prop=actor.GetProperty()
    prop.SetColor(.66,.66,.66);prop.SetOpacity(1.);prop.SetAmbient(.25);prop.SetDiffuse(.75);prop.SetSpecular(.25);prop.SetSpecularPower(25.)
    if lower_half:prop.LightingOff();prop.SetColor(.7,.7,.7)
    else:prop.SetColor(.62,.62,.62);prop.SetAmbient(.2);prop.SetDiffuse(.55);prop.SetSpecular(.2);prop.SetSpecularPower(35.)
    prop.SetInterpolationToPhong();return actor

def planar_body(g):
    g=body_grid(g);points=vtk_to_numpy(g.GetPoints().GetData())[:,:2]
    conn=vtk_to_numpy(g.GetCells().GetConnectivityArray());off=vtk_to_numpy(g.GetCells().GetOffsetsArray())
    tri=conn[off[:-1,None]+np.arange(3)]
    edges=np.concatenate([tri[:,[0,1]],tri[:,[1,2]],tri[:,[2,0]]]);edges.sort(axis=1)
    edges,count=np.unique(edges,axis=0,return_counts=True);edges=edges[count==1]
    # The fitted interface is one simple closed polygon.
    adjacent={}
    for i,j in edges:adjacent.setdefault(int(i),[]).append(int(j));adjacent.setdefault(int(j),[]).append(int(i))
    assert all(len(v)==2 for v in adjacent.values())
    start=int(edges[0,0]);order=[start];previous=-1;current=start
    while True:
        nxt=next(v for v in adjacent[current] if v!=previous)
        if nxt==start:break
        order.append(nxt);previous,current=current,nxt
        assert len(order)<=len(edges)
    assert len(order)==len(edges)
    return points[order]

def volume_damage(path,dim,factor=None):
    assert dim==3
    g=style.volume_grid(read(path));n=64
    zz,yy,xx=np.meshgrid(np.linspace(0,1,n+1),np.linspace(0,1,n+1),np.linspace(0,1,n+1),indexing='ij')
    points=np.column_stack([xx.ravel(),yy.ravel(),zz.ravel()])
    sampled,valid=style.probe_fields(g,points,['damage_raw'],boundary_epsilon=1.e-7);a=sampled['damage_raw']
    invalid=~valid
    if invalid.any():
        assert np.all((points[invalid,0]<.20001)&(abs(points[invalid,1]-.5)<.01501))
        a[invalid]=1.
    a=a.reshape(n+1,n+1,n+1);sigma=style.DISPLAY_SIGMA*n
    smooth=style.gaussian(a,[sigma]*3);image=style.resample(smooth,3)
    processed=cache_spatial_field(FIG,path,'damage',{'damage_smoothed':smooth},
        {'dimension':3,'gaussian_sigma_physical':style.DISPLAY_SIGMA,'sigma_over_target_h':SPATIAL_SIGMA_OVER_H})
    return image,{'source':str(path.relative_to(ROOT)),'base_intervals':[n,n,n],
         'preprocessed_before_render':True,'processed_array':processed,
         'refinement':3,'gaussian_sigma_physical':style.DISPLAY_SIGMA,
         'notch_extension_points':int(invalid.sum()),'coordinates':['x','y','z'],'physical_thickness':1.,'boundary_probe_offset':1.e-7}

def planar_damage(path):
    g=style.volume_grid(read(path));n=160
    yy,xx=np.meshgrid(np.linspace(0,1,n+1),np.linspace(0,1,n+1),indexing='ij')
    points=np.column_stack([xx.ravel(),yy.ravel(),np.zeros(xx.size)])
    sampled,valid=style.probe_fields(g,points,['damage_raw'],boundary_epsilon=1.e-7)
    invalid=~valid;a=sampled['damage_raw']
    if invalid.any():assert np.all((points[invalid,0]<.20001)&(abs(points[invalid,1]-.5)<.01501))
    a[invalid]=1.;a=a.reshape(n+1,n+1);sigma=style.DISPLAY_SIGMA*n
    smooth=style.gaussian(a,[sigma,sigma]);image=style.resample(smooth,6)
    processed=cache_spatial_field(FIG,path,'damage',{'damage_smoothed':smooth},
        {'dimension':2,'gaussian_sigma_physical':style.DISPLAY_SIGMA,'sigma_over_target_h':SPATIAL_SIGMA_OVER_H})
    return image,{'source':str(path.relative_to(ROOT)),'base_intervals':[n,n],
        'preprocessed_before_render':True,'processed_array':processed,
        'refinement':6,'gaussian_sigma_physical':style.DISPLAY_SIGMA,
        'notch_extension_points':int(invalid.sum()),'boundary_probe_offset':1.e-7}

def save(fig,stem,records=None):
    if stem.endswith(('_responses','_topology')):
        prepare_curves_before_render(fig,FIG,stem)
        path=FIG/(stem+'_smoothing.json');report=json.loads(path.read_text())
        report.update({'case_order':cases(int(stem.split('_')[1][0])),
                       'row_labels':['Opening load','Mixed load']})
        path.write_text(json.dumps(report,indent=2),encoding='utf8')
    fig.savefig(FIG/(stem+'.pdf'),dpi=260);fig.savefig(FIG/(stem+'.png'),dpi=170);plt.close(fig)
    if records is not None:(FIG/(stem+'.json')).write_text(json.dumps(records,indent=2),encoding='utf8')
    print('Saved',stem,flush=True)

def evolution(dim):
    if dim==3:
        from render_obstacle_sections import evolution_3d
        return evolution_3d(sys.modules[__name__])
    assert dim==2
    fig,axes=plt.subplots(2,4,figsize=(10.,4.2))
    fig.subplots_adjust(left=.065,right=.96,bottom=.08,top=.96,wspace=.30,hspace=.18)
    records=[]
    for row,name in enumerate(cases(dim)):
        on=True;label=row_label(row)
        for col,(time,path) in enumerate(states(name)):
            ax=axes[row,col];g=read(path)
            image,meta=planar_damage(path)
            nx,ny,nz=image.GetDimensions();a=vtk_to_numpy(image.GetPointData().GetScalars()).reshape(ny,nx)
            lo=0.;hi=1.
            ax.imshow(a,origin='lower',extent=(0,1,0,1),cmap='RdBu_r',vmin=lo,vmax=hi,interpolation='nearest')
            ax.add_patch(Polygon(planar_body(g),closed=True,facecolor='.7',edgecolor='.12',lw=.7))
            ax.set(xlim=(0,1),ylim=(0,1),xticks=[0,.5,1],yticks=[0,.5,1],aspect='equal')
            ax.tick_params(labelsize=9,length=2,pad=1,width=.6)
            ax.tick_params(labelleft=col==0,labelbottom=row==1)
            if col==0:ax.set_ylabel(label,fontsize=10)
            style.bar_vertical(ax,'RdBu_r',lo,hi,[lo,(lo+hi)/2,hi],pad=.065)
            meta.update({'display_range':[lo,hi],'colormap':'RdBu_r','colorbar_pad_inches':.065})
            if row==0:ax.set_title(r'$t=%.3g$'%time,fontsize=9,pad=3)
            meta.update({'column_title':r'$t=%.3g$'%time,'column_title_shown':row==0,'panel_title':ax.get_title()})
            meta.update({'case':name,'time':time,'row':row,'column':col,'solid_gray_inclusion':on,
                         'loading_mode':row_label(row),'source_sha256':hashlib.sha256(path.read_bytes()).hexdigest()})
            records.append(meta)
    save(fig,'obstacle_%dd_evolution'%dim,records)

def mechanics_plate(dim):
    fig,axes=plt.subplots(2,3,figsize=(10.,5.7 if dim==2 else 5.9))
    if dim==2:fig.subplots_adjust(left=.065,right=.96,bottom=.08,top=.96,wspace=.30,hspace=.16)
    else:fig.subplots_adjust(left=.045,right=.945,bottom=.04,top=.95,wspace=.10,hspace=.04)
    records=[];selected=[0,2,3]
    for row,name in enumerate(cases(dim)):
        time=1.;mapping=times_files(OB/name);assert time in mapping;path=mapping[time]
        label=row_label(row)
        if dim==2:
            g,energy=mechanics(read(path))
            widths={key:1.8*.09/3. for key in ('sigma_vm_mean','elastic_energy_mean')}
            xx,yy,maps,mask=style.mechanical_plane(g,dim,n=320,probe_epsilon=1.e-7,scalar_sigmas=widths)
            processed=cache_spatial_field(FIG,path,'mechanics_final',dict(maps,x=xx,y=yy,valid=mask),
                {'dimension':dim,'gaussian_sigma_physical':style.DISPLAY_SIGMA,'vector_components_smoothed':True,
                 'scalar_gaussian_sigma_physical':widths})
            gy,gx=np.meshgrid(np.linspace(.075,.925,10),np.linspace(.075,.925,10),indexing='ij')
            u,valid=style.display_vectors(maps,gx,gy);magnitude=np.linalg.norm(u[:,:2],axis=1)
            maximum=max(float(magnitude[valid].max()),1.e-14);scale=.065/maximum;visible=valid&(magnitude>.025*maximum)
        else:
            g=read(path)
            volume,maps,phase,processed,energy=mechanical_volume(path,physical_thickness=1.,ell=.09,
                display_sigma=style.DISPLAY_SIGMA,figure_folder=FIG,xy_intervals=96,z_intervals=32,boundary_epsilon=1.e-7)
        for col,source_col in enumerate(selected):
            quantity=style.MECHANICAL_NAMES[source_col];ax=axes[row,col]
            a=maps[quantity] if dim==2 else volume[quantity]
            lo=float(np.nanmin(a));hi=max(float(np.nanmax(a)),lo+1.e-14)
            if dim==2:
                ax.imshow(a,origin='lower',extent=(0,1,0,1),cmap='RdBu_r',vmin=lo,vmax=hi,interpolation='bicubic')
                ax.contour(xx,yy,maps['damage_raw'],levels=[.5],colors=['#56616f'],linewidths=.65)
                ax.add_patch(Polygon(planar_body(g),closed=True,facecolor='.7',edgecolor='.12',lw=.7,zorder=6))
                if col==0:
                    fraction=(magnitude[visible]-lo)/(hi-lo)
                    colours=np.where((fraction>.35)&(fraction<.65),'#24364b','#f5fbff')
                    ax.quiver(gx.ravel()[visible],gy.ravel()[visible],u[visible,0]*scale,u[visible,1]*scale,
                        color=colours,angles='xy',scale_units='xy',scale=1.,width=.0035,minlength=0.)
                    ax.set_ylabel(label,fontsize=10)
                ax.set(xlim=(0,1),ylim=(0,1),xticks=[0,.5,1],yticks=[0,.5,1],aspect='equal')
                ax.tick_params(labelsize=9,length=2,pad=1,width=.6)
                ax.tick_params(labelleft=col==0,labelbottom=row==1)
                cb=style.bar_vertical(ax,'RdBu_r',lo,hi,[lo,(lo+hi)/2,hi],pad=.065)
                meta={'preprocessed_before_render':True,'processed_array':processed,'colorbar_pad_inches':.065}
            else:
                png=CACHE/('%s_%s.png'%(name,quantity))
                image=style.resample(volume[quantity],2,value_range=(lo,hi))
                metadata={'dimension':3,'source':str(path.relative_to(ROOT)),
                    'preprocessed_before_render':True,'processed_array':processed,
                    'gaussian_sigma_physical':style.DISPLAY_SIGMA if col==0 else 1.8*.09/3.}
                meta=render_solid_section(path,png,display_image=(image,metadata),scalar_range=(lo,hi),phase_image=phase,
                    vector_maps=maps if col==0 else None,physical_thickness=1.,
                    extra_actors=[body_actor(g)],draw_contours=False,
                    visibility_window={'center':[.6,.5,.5],'radius':.156,'purpose':'full sphere visibility; display only'})
                bounds=body_surface(g).GetBounds()
                meta.update({'sphere_rendering':'complete fitted sphere','sphere_clipped':False,
                    'sphere_center':[.6,.5,.5],'sphere_radius':.15,
                    'sphere_surface_z_bounds':[float(bounds[4]),float(bounds[5])],
                    'inclusion_style_matches':'Figure 16'})
                ax.imshow(plt.imread(png));ax.axis('off')
                if col==0:ax.text(-.03,.5,label,rotation=90,ha='right',va='center',transform=ax.transAxes,fontsize=10)
                width=ax.get_position().width*fig.get_size_inches()[0]
                meta['colourbar_bbox'][0]=meta['right_frame_edge_bbox'][0]+.065/width
                meta.update({'colorbar_pad_inches':.065,'colorbar_panel_width_inches':width})
                cb=style.bar_vertical(ax,'RdBu_r',lo,hi,[lo,(lo+hi)/2,hi],meta['colourbar_bbox'])
            formatter=ScalarFormatter(useMathText=True,useOffset=False);formatter.set_powerlimits((-2,2))
            cb.formatter=formatter;cb.update_ticks();cb.ax.tick_params(labelsize=7 if dim==3 else 8,pad=1)
            formatter.set_locs(cb.get_ticks());multiplier=formatter.get_offset();cb.ax.yaxis.get_offset_text().set_visible(False)
            if multiplier:cb.ax.text(0.,1.08,multiplier,transform=cb.ax.transAxes,ha='left',va='bottom',fontsize=7,clip_on=False)
            if row==0:ax.set_title(style.MECHANICAL_TITLES[source_col],fontsize=9 if dim==3 else 10,pad=3)
            meta.update({'case':name,'time':time,'quantity':quantity,'row':row,'column':col,'layout':[2,3],
                'range':[lo,hi],'physical_elastic_energy':energy,'colormap':'RdBu_r','displacement_arrows':col==0,
                'solid_scalar_source':'Gaussian-smoothed three-dimensional '+quantity if dim==3 else 'Gaussian-smoothed planar '+quantity,
                'panel_variable_text':row==0,'panel_title':ax.get_title(),'time_title':False,
                'column_title':style.MECHANICAL_TITLES[source_col],'column_title_shown':row==0,
                'colorbar_multiplier':multiplier,'colorbar_multiplier_position':'above colorbar, extending right',
                'arrows_use_smoothed_vectors':True,'loading_mode':row_label(row),'solid_gray_inclusion':True})
            if dim==2:meta.update({'inclusion_fill':'gray 0.7','inclusion_fill_matches':'Figure 12'})
            records.append(meta)
    save(fig,'obstacle_%dd_mechanics'%dim,records)

def responses(dim):
    fig,axes=plt.subplots(2,3,figsize=(10.2,4.6),sharex='col',sharey='col')
    fig.subplots_adjust(left=.075,right=.985,bottom=.12,top=.96,wspace=.30,hspace=.30)
    for row,name in enumerate(cases(dim)):
        folder=OB/name;d=data(folder);obs=rows(folder,'fracture_observables.csv');r=rows(folder,'reactions_verified.csv')
        label=row_label(row)
        ax=axes[row,0];ax.plot(r['load'],r['weak_resultant'],'k',lw=1.1,label=r'$|R|$');ax.plot(r['load'],r['load_reaction'],'r',lw=1.1,label=r'$Q_q$')
        ax.set(xlabel='q',ylabel=label+' reaction');ax.legend(fontsize=7,frameon=False)
        ax=axes[row,1];ax.plot(obs['time'],obs['CMOD_increment'],'k',lw=1.1,label='Opening');ax.plot(obs['time'],obs['sliding_increment'],'r',lw=1.1,label='Slip')
        ax.set(xlabel='t',ylabel='Notch displacement jump');ax.legend(fontsize=7,frameon=False)
        ax=axes[row,2];ax.plot(d['time'],d['E_elastic'],'k',lw=1.1,label='Elastic');ax.plot(d['time'],d['E_fracture'],'r',lw=1.1,label='Fracture');ax.plot(d['time'],d['E_elastic']+d['E_fracture'],color='.5',ls='--',lw=.9,label='Stored total')
        ax.set(xlabel='t',ylabel='Stored energy');ax.legend(fontsize=6.5,frameon=False)
    format_axes(axes);save(fig,'obstacle_%dd_responses'%dim)

def topology_plate(dim):
    fig,axes=plt.subplots(2,4,figsize=(10.2,4.5),sharex='col',sharey='col')
    fig.subplots_adjust(left=.075,right=.985,bottom=.12,top=.96,wspace=.44,hspace=.30)
    for row,name in enumerate(cases(dim)):
        folder=OB/name;d=data(folder);obs=rows(folder,'fracture_observables.csv')
        label=row_label(row)
        axes[row,0].plot(obs['time'],obs['connected_front_x'],'k',lw=1.1)
        axes[row,0].set(xlabel='t',ylabel=label+r' front $x_c$',ylim=(.15,1.03))
        axes[row,1].step(obs['time'],obs['load_path_connected_a09'],where='post',color='red',lw=1.1)
        axes[row,1].set(xlabel='t',ylabel='Grip-to-grip connected',yticks=[0,1],ylim=(-.08,1.08))
        axes[row,2].step(obs['time'],obs['significant_material_fragments_a09'],where='post',color='red',lw=1.1)
        axes[row,2].set(xlabel='t',ylabel='Significant fragments',yticks=[1,2,3])
        axes[row,3].plot(d['time'],2.*np.cumsum(d['viscous_increment']),'k',lw=1.1)
        axes[row,3].set(xlabel='t',ylabel='Accumulated viscous work')
    format_axes(axes);save(fig,'obstacle_%dd_topology'%dim)

def audit():
    expected=['obstacle_%dd_%s.pdf'%(dim,kind) for dim in (2,3) for kind in ('evolution','mechanics','responses','topology')]
    assert all((FIG/name).exists() for name in expected)
    verified=json.loads((OB/'verification.json').read_text());assert verified['all_checks_passed']
    for dim in (2,3):
        for row,name in enumerate(cases(dim)):
            p=verified['cases'][name]['parameters']
            assert int(p['dimension'])==dim and int(p['mode'])==row and int(p['obstacle_on'])==1
        for kind in ('evolution','mechanics'):
            records=json.loads((FIG/('obstacle_%dd_%s.json'%(dim,kind))).read_text())
            assert all(r['preprocessed_before_render'] for r in records)
            assert all(r['colormap']=='RdBu_r' and r['colorbar_pad_inches']==.065 for r in records)
            assert len(records)==(8 if kind=='evolution' else 6)
            for row in (0,1):
                panels=sorted((r for r in records if r['row']==row),key=lambda r:r['column'])
                assert all(r['case']==cases(dim)[row] for r in panels)
                assert all(r['loading_mode']==row_label(row) and r['solid_gray_inclusion'] for r in panels)
                assert all(r['column_title_shown']==(row==0) and bool(r['panel_title'])==(row==0)
                    and r['column_title'] for r in panels)
                if kind=='evolution':
                    assert [r['time'] for r in panels]==TIMES
                    assert all(r['display_range']==[0.,1.] for r in panels)
                else:
                    assert all(r['time']==1. and r['arrows_use_smoothed_vectors'] for r in panels)
                    assert [r['quantity'] for r in panels]==['displacement_magnitude','sigma_vm_mean','elastic_energy_mean']
                if dim==3:
                    assert all(r['solid_lower_half'] and r['upper_frame_retained'] and r['section_frame_retained']
                        and r['camera']==SOLID_CAMERA and r['body_lighting']
                        and r['colourbar_bbox'][1]==r['right_frame_edge_bbox'][1]
                        and r['colourbar_bbox'][3]==r['right_frame_edge_bbox'][3] for r in panels)
                    assert all(r['sphere_rendering']=='complete fitted sphere' and not r['sphere_clipped']
                        and r['sphere_surface_z_bounds'][0]<.5<r['sphere_surface_z_bounds'][1]
                        and r['sphere_center']==[.6,.5,.5] and r['sphere_radius']==.15
                        and r['display_only_visibility_window']['radius']==.156
                        and not r['section_contours'] and r['levels']==[] for r in panels)
                    if kind=='evolution':
                        for panel in panels:
                            assert panel['composite_views']==['three-dimensional solid']
                            assert not panel['separate_2d_section'] and not panel['section_contours']
                            assert panel['levels']==[] and 'comparison_section' not in panel
                            assert not panel['data_reflected_or_rotated']
                elif kind=='mechanics':
                    assert all(r['inclusion_fill']=='gray 0.7' for r in panels)
        for kind in ('responses','topology'):
            sm=json.loads((FIG/('obstacle_%dd_%s_smoothing.json'%(dim,kind))).read_text())
            assert sm['all_main_simulation_traces_preprocessed'] and sm['traces']
            assert sm['case_order']==cases(dim)
    branch_evidence={}
    for dim in (2,3):
        panels=json.loads((FIG/('obstacle_%dd_evolution.json'%dim)).read_text())
        evidence=[]
        for row in (0,1):
            panel=next(p for p in panels if p['row']==row and p['time']==1.)
            with np.load(panel['processed_array']) as saved:a=saved['damage_smoothed']
            if dim==3:a=a[a.shape[0]//2]
            column=a[:,int(round(.6*(a.shape[1]-1)))];peak=int(np.argmax(column))/(a.shape[0]-1)
            assert column.max()>.6 and (peak<.5 if row==0 else peak>.5)
            evidence.append({'case':panel['case'],'displayed_ridge_y_at_x06':peak,
                             'side':'lower' if row==0 else 'upper'})
        branch_evidence[str(dim)]=evidence
    report={'reference':'current manuscript Figures 3/4/5/6/7/8/9/10','separate_dimensions':True,
       'evolution_layout':[2,4],'mechanics_layout':[2,3],'mechanics_time':1.,
       'responses_layout':[2,3],'topology_layout':[2,4],
       'field_column_titles':'top row only',
       'evolution_gallery_spacing_3d':{'wspace':.14,'hspace':.04},
       'mechanics_gallery_spacing_3d':{'wspace':.10,'hspace':.04},
       'planar_coordinate_tick_labels':'left column and bottom row',
       'evolution_3d_views_per_cell':['3D solid'],
       'evolution_3d_has_true_section_comparison':False,'evolution_3d_contours':False,
       'mechanics_3d_contours':False,'mechanics_3d_sphere_matches_evolution':True,
       'data_reflected_to_match_2d':False,
       'planar_opening_recomputed_on_reflected_triangulation':True,'matching_bypass_sides':branch_evidence,
       'rows':['Opening load','Mixed load'],'times':TIMES,
       'plate_cases':{str(dim):cases(dim) for dim in (2,3)},'protected_inclusion_in_both_rows':True,
       'coordinates_3d':['x','y','z'],'physical_thickness':1.,'radius':.15,'sphere_center':[.6,.5,.5],
       'configuration':'undeformed reference coordinates','deformation_applied':False,
       'three_dimensional_field_is_extruded':False,
       'gray_shape':'gray fitted disk and complete fitted sphere; bonded protected material, not a void',
       'sphere_rendering':'complete sphere at original center and radius, with a display-only viewing window',
       'quantitative_diagnostics_smoothed':False,'volume_sampling_intervals':[64,64,64],'volume_cubic_factor':3,
       'all_main_simulation_traces_preprocessed':True,'all_scalar_and_vector_maps_preprocessed':True,
       'curve_relative_bandwidth':RELATIVE_BANDWIDTH,'raw_reference_markers_shown':True,
       'spatial_sigma_over_target_h':SPATIAL_SIGMA_OVER_H,'processed_data_folders':['smoothed_fields','smoothed_curves'],
       'sigma_physical':style.DISPLAY_SIGMA,'mechanical_stress_energy_sigma_physical':1.8*.09/3.,
       'mechanics_volume_sampling_intervals':[96,96,32],
       'field_colormap':'RdBu_r','damage_display_range':[0.,1.],'colorbar_pad_inches':.065,
       'three_dimensional_style':'full frame, central section, scalar-colored opaque lower half, three lights',
       'camera':SOLID_CAMERA,'colorbar_alignment':'right vertical frame edge',
       'frame_line_width_pixels':1.6,'render_size_pixels':[900,900],
       'sha256':{name:hashlib.sha256((FIG/name).read_bytes()).hexdigest() for name in expected}}
    (FIG/'figure_audit.json').write_text(json.dumps(report,indent=2),encoding='utf8')

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--dim',type=int,choices=[2,3]);args=parser.parse_args()
    for dim in ([args.dim] if args.dim else [2,3]):
        evolution(dim);mechanics_plate(dim);responses(dim);topology_plate(dim)
    if (OB/'verification.json').exists() and all((FIG/('obstacle_%dd_evolution.pdf'%dim)).exists() for dim in (2,3)):audit()
