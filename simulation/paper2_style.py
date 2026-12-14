"""Field sampling and layouts for the fracture figures.

Raw FE fields remain the source of all mechanics and diagnostics. Coordinates
of 3D pictures are (x,y,z/Lz); the physical specimen remains a thin plate.
"""
from pathlib import Path
import json,hashlib
import numpy as np
import vtk
from vtkmodules.util.numpy_support import vtk_to_numpy,numpy_to_vtk
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
from analyze_paired import ROOT,FR,read,field,params,common_snapshots,times_files,BASELINE_SNAPSHOT_TIMES
from plot_smoothing import SPATIAL_SIGMA_OVER_H,cache_spatial_field

FIG=FR/'paper2_figures';FIG.mkdir(exist_ok=True)
CACHE=FIG/'render_cache';CACHE.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,
                     'axes.spines.top':True,'axes.spines.right':True,
                     'axes.linewidth':.65,'savefig.bbox':'tight'})
H=.12;ELL=.035;DISPLAY_SIGMA=SPATIAL_SIGMA_OVER_H*ELL/3.
FIGURE4_SCALAR_SIGMA=1.8*ELL/3.

def volume_grid(g):
    kind=10 if 10 in np.unique(vtk_to_numpy(g.GetCellTypesArray())) else 5
    ids=np.flatnonzero(vtk_to_numpy(g.GetCellTypesArray())==kind)
    extract=vtk.vtkExtractCells();extract.SetInputData(g)
    index=vtk.vtkIdList()
    for i in ids:index.InsertNextId(int(i))
    extract.SetCellList(index);extract.Update()
    return extract.GetOutput()

def probe_fields(g,points,names,boundary_epsilon=0.):
    if boundary_epsilon:
        points=np.asarray(points,dtype=float).copy();bounds=g.GetBounds()
        for axis in range(3):
            lo,hi=bounds[2*axis:2*axis+2]
            if hi-lo>2.*boundary_epsilon:points[:,axis]=np.clip(points[:,axis],lo+boundary_epsilon,hi-boundary_epsilon)
    pts=vtk.vtkPoints();pts.SetData(numpy_to_vtk(np.ascontiguousarray(points,dtype=float),deep=True))
    poly=vtk.vtkPolyData();poly.SetPoints(pts)
    probe=vtk.vtkProbeFilter();probe.SetInputData(poly);probe.SetSourceData(g);probe.Update()
    out=probe.GetOutput();valid=field(out,'vtkValidPointMask')>.5
    return {name:field(out,name) for name in names},valid

def gaussian(a,sigmas):
    a=np.asarray(a,dtype=float).copy()
    for axis,sigma in enumerate(sigmas):
        radius=max(1,int(np.ceil(3*sigma)));x=np.arange(-radius,radius+1)
        kernel=np.exp(-.5*(x/max(sigma,1.e-12))**2);kernel/=kernel.sum()
        def filt(v):return np.convolve(np.pad(v,(radius,radius),mode='reflect'),kernel,mode='valid')
        a=np.apply_along_axis(filt,axis,a)
    return a

def resample(a,factor=6,value_range=(0.,1.)):
    is2=a.ndim==2
    values=a[None,:,:] if is2 else a
    nz,ny,nx=values.shape
    img=vtk.vtkImageData();img.SetDimensions(nx,ny,nz)
    img.SetSpacing(1./(nx-1),1./(ny-1),1./max(nz-1,1))
    arr=numpy_to_vtk(np.ascontiguousarray(values,dtype=np.float32).ravel(),deep=True);arr.SetName('damage_display')
    img.GetPointData().SetScalars(arr)
    out=vtk.vtkImageReslice();out.SetInputData(img);out.SetInterpolationModeToCubic();out.MirrorOn()
    out.SetOutputOrigin(0.,0.,0.)
    out.SetOutputSpacing(1./((nx-1)*factor),1./((ny-1)*factor),1. if is2 else 1./((nz-1)*factor))
    out.SetOutputExtent(0,(nx-1)*factor,0,(ny-1)*factor,0,0 if is2 else (nz-1)*factor)
    out.SetOutputDimensionality(2 if is2 else 3);out.Update()
    result=vtk.vtkImageData();result.DeepCopy(out.GetOutput())
    v=vtk_to_numpy(result.GetPointData().GetScalars());np.clip(v,*value_range,out=v)
    result.GetPointData().GetScalars().Modified()
    return result

def display_damage(path,dim,factor=None):
    g=volume_grid(read(path));n=160 if dim==2 else 80
    zz=np.array([0.]) if dim==2 else np.linspace(g.GetBounds()[4],g.GetBounds()[5],4)
    z,y,x=np.meshgrid(zz,np.linspace(0,1,n+1),np.linspace(0,1,n+1),indexing='ij')
    pts=np.column_stack([x.ravel(),y.ravel(),z.ravel()])
    result,valid=probe_fields(g,pts,['damage_raw'],boundary_epsilon=1.e-8)
    a=result['damage_raw'];invalid=~valid
    # The excluded geometric notch is extended by its prescribed boundary a=1
    # for displaying damage only. No such extension enters a physical diagnostic.
    if invalid.any():
        assert np.all((pts[invalid,0]<.351)&(abs(pts[invalid,1]-.5)<.08)), 'Unexpected invalid points outside the initial notch'
        a[invalid]=1.
    a=a.reshape(len(zz),n+1,n+1)
    sigma_xy=DISPLAY_SIGMA*n
    if dim==2:
        sm=gaussian(a[0],[sigma_xy,sigma_xy]);image=resample(sm,6 if factor is None else factor)
    else:
        sm=gaussian(a,[DISPLAY_SIGMA/(H/3.),sigma_xy,sigma_xy]);image=resample(sm,12 if factor is None else factor)
    processed=cache_spatial_field(FIG,path,'damage',{'damage_smoothed':sm},
        {'dimension':dim,'gaussian_sigma_physical':DISPLAY_SIGMA,'sigma_over_target_h':SPATIAL_SIGMA_OVER_H})
    return image,{'dimension':dim,'source':str(path.relative_to(ROOT)),
        'preprocessed_before_render':True,'processed_array':processed,
        'gaussian_sigma_physical':DISPLAY_SIGMA,'notch_extension_points':int(invalid.sum()),
        'base_intervals':[n,n,0 if dim==2 else 3],
        'refinement':6 if dim==2 else (12 if factor is None else factor)}

def configure_scene():
    ren=vtk.vtkRenderer();ren.SetBackground(1,1,1);ren.SetAutomaticLightCreation(False)
    cam=ren.GetActiveCamera();cam.SetPosition(2.4,-3.3,2.2);cam.SetFocalPoint(.5,.5,.5);cam.SetViewUp(0,0,1)
    cam.ParallelProjectionOn();cam.SetParallelScale(.78)
    for pos,intensity in [((2,-4,4),.95),((-3,-1,1),.55),((1,3,3),.7)]:
        light=vtk.vtkLight();light.SetLightTypeToSceneLight();light.SetPosition(*pos)
        light.SetFocalPoint(.5,.5,.5);light.SetIntensity(intensity);ren.AddLight(light)
    head=vtk.vtkLight();head.SetLightTypeToHeadlight();head.SetIntensity(.35);ren.AddLight(head)
    outline=vtk.vtkOutlineSource();outline.SetBounds(0,1,0,1,0,1)
    mapper=vtk.vtkPolyDataMapper();mapper.SetInputConnection(outline.GetOutputPort())
    actor=vtk.vtkActor();actor.SetMapper(mapper);actor.GetProperty().SetColor(0,0,0);actor.GetProperty().SetLineWidth(5.0)
    ren.AddActor(actor)
    win=vtk.vtkRenderWindow();win.SetOffScreenRendering(True);win.SetSize(900,900);win.SetMultiSamples(0);win.AddRenderer(ren)
    if hasattr(ren,'UseFXAAOn'):ren.UseFXAAOn()
    return ren,win

def capture(ren,win,path,camera=None,frame_bounds=(0,1,0,1,0,1),align_colorbar_to_extent=False,colorbar_edge_pad=.022):
    camera=camera or {'position':(2.4,-3.3,2.2),'focal_point':(.5,.5,.5),'view_up':(0,0,1),'parallel_scale':.78}
    cam=ren.GetActiveCamera();cam.SetPosition(*camera['position']);cam.SetFocalPoint(*camera['focal_point']);cam.SetViewUp(*camera['view_up'])
    cam.ParallelProjectionOn();cam.SetParallelScale(camera['parallel_scale']);cam.SetClippingRange(.1,100.)
    win.Render()
    # Location of the rightmost vertical frame edge, for the reference colourbar.
    edges=[]
    for x in frame_bounds[0:2]:
        for y in frame_bounds[2:4]:
            points=[]
            for z in frame_bounds[4:6]:
                ren.SetWorldPoint(x,y,z,1.);ren.WorldToDisplay();points.append(ren.GetDisplayPoint())
            edges.append(points)
    edge=max(edges,key=lambda e:(e[0][0]+e[1][0])/2.)
    bbox=[edge[0][0]/900.+colorbar_edge_pad,min(edge[0][1],edge[1][1])/900.,.025,abs(edge[1][1]-edge[0][1])/900.]
    if align_colorbar_to_extent:
        corners=np.asarray([p for e in edges for p in e])
        bbox=[corners[:,0].max()/900.+.025,corners[:,1].min()/900.,.025,float(np.ptp(corners[:,1]))/900.]
    grab=vtk.vtkWindowToImageFilter();grab.SetInput(win);grab.SetInputBufferTypeToRGB();grab.ReadFrontBufferOff();grab.Update()
    writer=vtk.vtkPNGWriter();writer.SetFileName(str(path));writer.SetInputConnection(grab.GetOutputPort());writer.Write()
    win.Finalize();return bbox

def bar_vertical(ax,cmap,vmin,vmax,ticks,bbox=None,pad=.035):
    if bbox is None:
        from mpl_toolkits.axes_grid1 import make_axes_locatable
        cax=make_axes_locatable(ax).append_axes('right',size='5%',pad=pad)
    else:cax=ax.inset_axes(bbox)
    cb=plt.colorbar(ScalarMappable(norm=Normalize(vmin,vmax),cmap=cmap),cax=cax,ticks=ticks)
    cb.ax.tick_params(labelsize=9,pad=1,length=2,width=.6)
    cb.ax.set_yticklabels(['%.2f'%v for v in ticks]);cb.outline.set_linewidth(.6)
    return cb

def phase_evolution(dim):
    compact_volume=dim==3
    fig,axes=plt.subplots(2,4,figsize=(10.0,4.6 if compact_volume else (4.2 if dim==2 else 3.8)))
    if compact_volume:
        fig.subplots_adjust(left=.045,right=.945,bottom=.04,top=.95,wspace=.14,hspace=.04)
    else:fig.subplots_adjust(left=.065,right=.96,bottom=.08,top=.96,wspace=.30 if dim==2 else .55,hspace=.18 if dim==2 else .20)
    records=[]
    for row,mode in enumerate(['opening','mixed']):
        chosen=[(t,p2 if dim==2 else p3) for t,p2,p3 in common_snapshots(mode,planar=dim==2)]
        name='%dd_%s'%(dim,mode);label=['Opening load','Mixed load'][row]
        for col,(time,path) in enumerate(chosen):
            ax=axes[row,col]
            if dim==2:
                image,meta=display_damage(path,2)
                dims=image.GetDimensions();a=vtk_to_numpy(image.GetPointData().GetScalars()).reshape(dims[1],dims[0])
                lo=0.;hi=1.
                meta.update({'smoothed_sample_range':[float(a.min()),float(a.max())],'display_range':[lo,hi],
                             'colorbar_pad_inches':.065})
                ax.imshow(a,origin='lower',extent=(0,1,0,1),cmap='RdBu_r',vmin=lo,vmax=hi,interpolation='nearest')
                ax.set(xlim=(0,1),ylim=(0,1),xticks=[0,.5,1],yticks=[0,.5,1],aspect='equal')
                ax.tick_params(labelsize=9,length=2,pad=1,width=.6)
                ax.tick_params(labelleft=col==0,labelbottom=row==1)
                if col==0:ax.set_ylabel(label,fontsize=10)
                bar_vertical(ax,'RdBu_r',lo,hi,[lo,(lo+hi)/2,hi],pad=.065)
            else:
                png=CACHE/('%s_%02d.png'%(name,col))
                from render_fracture_volume import render_solid_section
                meta=render_solid_section(path,png,draw_contours=False)
                ax.imshow(plt.imread(png));ax.axis('off')
                if col==0:ax.text(-.03,.5,label,rotation=90,ha='right',va='center',transform=ax.transAxes,fontsize=10)
                from render_fracture_volume import SOLID_COLORBAR_PAD_INCHES
                panel_width=ax.get_position().width*fig.get_size_inches()[0]
                meta['colourbar_bbox'][0]+=SOLID_COLORBAR_PAD_INCHES/panel_width
                meta.update({'colorbar_pad_inches':SOLID_COLORBAR_PAD_INCHES,'colorbar_panel_width_inches':panel_width})
                bar_vertical(ax,'RdBu_r',0.,1.,[0.,.5,1.],meta['colourbar_bbox'])
            ax.set_title(r'$t=%.4g$'%time,fontsize=9,pad=3)
            meta.update({'case':name,'time':time,'row':row,'column':col});records.append(meta)
            if compact_volume:meta.update({'gallery_size_inches':[10.,4.6],'gallery_spacing':{'wspace':.14,'hspace':.04}})
    stem='fracture_%dd_evolution'%dim
    fig.savefig(FIG/(stem+'.pdf'),dpi=260);fig.savefig(FIG/(stem+'.png'),dpi=170);plt.close(fig)
    (FIG/(stem+'.json')).write_text(json.dumps(records,indent=2),encoding='utf-8')
    print('Saved',stem,flush=True)
    return records

MECHANICAL_NAMES=['displacement_magnitude','displacement_y','sigma_vm_mean','elastic_energy_mean']
MECHANICAL_TITLES=[r'$|\mathbf{u}|$',r'$u_y$',r'$\sigma_{\mathrm{VM}}$',r'$\psi_{\mathrm{el}}$']

def mechanical_plane(g,dim,n=160,probe_epsilon=0.,scalar_sigmas=None):
    xy=np.linspace(0,1,n+1);yy,xx=np.meshgrid(xy,xy,indexing='ij')
    z=0. if dim==2 else .5*(g.GetBounds()[4]+g.GetBounds()[5])
    sampled,valid=probe_fields(g,np.column_stack([xx.ravel(),yy.ravel(),np.full(xx.size,z)]),MECHANICAL_NAMES+['damage_raw','displacement'],boundary_epsilon=probe_epsilon)
    sigma=DISPLAY_SIGMA*n;mask=valid.reshape(n+1,n+1);weight=gaussian(mask.astype(float),[sigma,sigma])
    maps={}
    for name in MECHANICAL_NAMES+['damage_raw']:
        sigma=(scalar_sigmas or {}).get(name,DISPLAY_SIGMA)*n
        weight=gaussian(mask.astype(float),[sigma,sigma])
        values=sampled[name].reshape(n+1,n+1)
        smooth=gaussian(np.where(mask,values,0.),[sigma,sigma])/np.maximum(weight,1.e-12)
        maps[name]=np.where(mask,np.clip(smooth,values[mask].min(),values[mask].max()),np.nan)
    for component in range(3):
        sigma=DISPLAY_SIGMA*n;weight=gaussian(mask.astype(float),[sigma,sigma])
        values=sampled['displacement'][:,component].reshape(n+1,n+1)
        smooth=gaussian(np.where(mask,values,0.),[sigma,sigma])/np.maximum(weight,1.e-12)
        maps['u_display_%d'%component]=np.where(mask,np.clip(smooth,values[mask].min(),values[mask].max()),np.nan)
    maps['displacement_y']=maps['u_display_1'].copy()
    maps['displacement_magnitude']=np.sqrt(sum(maps['u_display_%d'%i]**2 for i in range(dim)))
    return xx,yy,maps,mask

def display_vectors(maps,x,y):
    """Bilinear evaluation of the already Gaussian-smoothed vector grid."""
    x=np.asarray(x).ravel();y=np.asarray(y).ravel();n=maps['u_display_0'].shape[0]-1
    ix=np.minimum((x*n).astype(int),n-1);iy=np.minimum((y*n).astype(int),n-1)
    fx=x*n-ix;fy=y*n-iy;components=[]
    for i in range(3):
        a=maps['u_display_%d'%i]
        components.append((1-fx)*(1-fy)*a[iy,ix]+fx*(1-fy)*a[iy,ix+1]+(1-fx)*fy*a[iy+1,ix]+fx*fy*a[iy+1,ix+1])
    vectors=np.column_stack(components);return vectors,np.isfinite(vectors).all(axis=1)

def horizontal_bar(ax,cmap,lo,hi,label):
    cax=ax.inset_axes([0.,-.25,1.,.045]);ticks=[lo,(lo+hi)/2.,hi]
    bar=plt.colorbar(ScalarMappable(norm=Normalize(lo,hi),cmap=cmap),cax=cax,orientation='horizontal',ticks=ticks)
    bar.ax.set_xticklabels(['%.3g'%v for v in ticks]);bar.ax.tick_params(labelsize=7,length=2,pad=1)
    bar.set_label(label,fontsize=8,labelpad=1);bar.outline.set_linewidth(.5)

def render_mechanical_plane(g,maps,mask,name,dest,arrows=False,extra_actor=None):
    n=mask.shape[0]-1;yy,xx=np.meshgrid(np.linspace(0,1,n+1),np.linspace(0,1,n+1),indexing='ij')
    points=np.column_stack([xx.ravel(),yy.ravel(),np.full(xx.size,.5)])
    ids=np.arange((n+1)**2).reshape(n+1,n+1)
    tri=np.concatenate([np.column_stack([ids[:-1,:-1].ravel(),ids[:-1,1:].ravel(),ids[1:,1:].ravel()]),
                        np.column_stack([ids[:-1,:-1].ravel(),ids[1:,1:].ravel(),ids[1:,:-1].ravel()])])
    tri=tri[np.all(mask.ravel()[tri],axis=1)]
    vtkpts=vtk.vtkPoints();vtkpts.SetData(numpy_to_vtk(points,deep=True));poly=vtk.vtkPolyData();poly.SetPoints(vtkpts)
    ca=vtk.vtkCellArray();ca.SetData(numpy_to_vtk(np.arange(0,3*len(tri)+1,3,dtype=np.int64),deep=True),numpy_to_vtk(tri.astype(np.int64).ravel(),deep=True));poly.SetPolys(ca)
    a=np.nan_to_num(maps[name].ravel());arr=numpy_to_vtk(a,deep=True);arr.SetName(name);poly.GetPointData().SetScalars(arr)
    phase=numpy_to_vtk(np.nan_to_num(maps['damage_raw'].ravel()),deep=True);phase.SetName('damage_display');poly.GetPointData().AddArray(phase)
    lo=float(np.nanmin(maps[name]));hi=float(np.nanmax(maps[name]));hi=max(hi,lo+1.e-14)
    lut=vtk.vtkLookupTable();lut.SetNumberOfTableValues(256);lut.SetRange(lo,hi)
    for i,c in enumerate(plt.get_cmap('PuOr_r')(np.linspace(0,1,256))):lut.SetTableValue(i,*c)
    mapper=vtk.vtkPolyDataMapper();mapper.SetInputData(poly);mapper.SetLookupTable(lut);mapper.SetScalarRange(lo,hi)
    actor=vtk.vtkActor();actor.SetMapper(mapper);actor.GetProperty().LightingOff()
    ren,win=configure_scene();ren.AddActor(actor)
    if extra_actor is not None:ren.AddActor(extra_actor)
    contour=vtk.vtkContourFilter();contour.SetInputData(poly);contour.SetInputArrayToProcess(0,0,0,0,'damage_display');contour.SetValue(0,.5)
    cm=vtk.vtkPolyDataMapper();cm.SetInputConnection(contour.GetOutputPort());cm.ScalarVisibilityOff()
    line=vtk.vtkActor();line.SetMapper(cm);line.GetProperty().SetColor(.35,.35,.35);line.GetProperty().SetLineWidth(1.7)
    # A display offset avoids z-fighting with the opaque central section.
    line.SetPosition(0.,0.,.001);ren.AddActor(line)
    if arrows:
        gy,gx=np.meshgrid(np.linspace(.08,.92,9),np.linspace(.08,.92,9),indexing='ij')
        v,valid=display_vectors(maps,gx,gy);v[:,2]/=H
        locations=np.column_stack([gx.ravel(),gy.ravel(),np.full(gx.size,.505)])[valid]
        v=v[valid];v*=.075/max(float(np.linalg.norm(v,axis=1).max()),1.e-14)
        pp=vtk.vtkPoints();pp.SetData(numpy_to_vtk(locations,deep=True));ar=vtk.vtkPolyData();ar.SetPoints(pp)
        ar.GetPointData().SetVectors(numpy_to_vtk(v,deep=True))
        arrow=vtk.vtkArrowSource();glyph=vtk.vtkGlyph3D();glyph.SetInputData(ar);glyph.SetSourceConnection(arrow.GetOutputPort());glyph.SetVectorModeToUseVector();glyph.SetScaleModeToScaleByVector();glyph.SetScaleFactor(1.)
        gm=vtk.vtkPolyDataMapper();gm.SetInputConnection(glyph.GetOutputPort());gm.ScalarVisibilityOff()
        ga=vtk.vtkActor();ga.SetMapper(gm);ga.GetProperty().SetColor(0,0,0);ren.AddActor(ga)
    return capture(ren,win,dest),lo,hi

def mechanics_planar_figure(reuse_fields=False):
    """Figure 4: final Figure 3 state with the same blue-white-red palette."""
    from fracture_observables import mechanics
    names=['displacement_magnitude','sigma_vm_mean','elastic_energy_mean']
    titles=[MECHANICAL_TITLES[i] for i in (0,2,3)]
    scalar_sigmas={name:FIGURE4_SCALAR_SIGMA for name in names[1:]}
    fig,axes=plt.subplots(2,3,figsize=(10.,5.7))
    fig.subplots_adjust(left=.065,right=.96,bottom=.08,top=.96,wspace=.30,hspace=.16)
    records=[];cmap='RdBu_r';contour_color='#56616f'
    previous=json.loads((FIG/'fracture_2d_mechanics.json').read_text()) if reuse_fields else None
    for row,mode in enumerate(['opening','mixed']):
        time,path,_=common_snapshots(mode,planar=True)[-1]
        if reuse_fields:
            old=previous[row*3];assert old['case']=='2d_'+mode and old['time']==time
            processed=old['processed_array'];energy=old['physical_elastic_energy']
            with np.load(processed) as saved:
                xx=saved['x'];yy=saved['y'];mask=saved['valid']
                maps={key:saved[key] for key in saved.files if key not in ('x','y','valid')}
        else:
            g,energy=mechanics(read(path))
            xx,yy,maps,mask=mechanical_plane(g,2,n=320,probe_epsilon=1.e-8,scalar_sigmas=scalar_sigmas)
            processed=cache_spatial_field(FIG,path,'mechanics',dict(maps,x=xx,y=yy,valid=mask),
                {'dimension':2,'gaussian_sigma_physical':DISPLAY_SIGMA,'vector_components_smoothed':True,
                 'scalar_gaussian_sigma_physical':scalar_sigmas,'sampling_intervals':[320,320]})
        gy,gx=np.meshgrid(np.linspace(.075,.925,10),np.linspace(.075,.925,10),indexing='ij')
        u,valid=display_vectors(maps,gx,gy)
        magnitude=np.linalg.norm(u[:,:2],axis=1)
        max_vector=max(float(magnitude[valid].max()),1.e-14)
        scale=.065/max_vector;visible=valid&(magnitude>.025*max_vector)
        for col,name in enumerate(names):
            ax=axes[row,col];a=maps[name]
            lo=float(np.nanmin(a));hi=max(float(np.nanmax(a)),lo+1.e-14)
            ax.imshow(a,origin='lower',extent=(0,1,0,1),cmap=cmap,vmin=lo,vmax=hi,
                      interpolation='bicubic',resample=True)
            ax.contour(xx,yy,maps['damage_raw'],levels=[.5],colors=[contour_color],linewidths=.65,alpha=.85)
            if col==0:
                fraction=(magnitude[visible]-lo)/(hi-lo)
                arrow_colors=np.where((fraction>.35)&(fraction<.65),'#24364b','#f5fbff')
                ax.quiver(gx.ravel()[visible],gy.ravel()[visible],u[visible,0]*scale,u[visible,1]*scale,
                          color=arrow_colors,angles='xy',scale_units='xy',scale=1.,width=.0035,
                          headwidth=3.1,headlength=3.9,minlength=0.)
                ax.set_ylabel(['Opening load','Mixed load'][row],fontsize=10)
            ax.set(xlim=(0,1),ylim=(0,1),xticks=[0,.5,1],yticks=[0,.5,1],aspect='equal')
            ax.tick_params(labelsize=9,length=2,pad=1,width=.6)
            ax.tick_params(labelleft=col==0,labelbottom=row==1)
            ax.set_title(titles[col],fontsize=10,pad=3)
            ticks=[lo,(lo+hi)/2.,hi]
            cb=bar_vertical(ax,cmap,lo,hi,ticks,pad=.065)
            cb.ax.set_yticklabels(['%.3g'%v for v in ticks])
            assert ax.axison and ax.get_title() and not ax.get_xlabel() and not cb.ax.get_ylabel()
            records.append({'case':'2d_'+mode,'time':time,'quantity':name,'row':row,'column':col,
                'range':[lo,hi],'physical_elastic_energy':energy,'layout':[2,3],
                'row_label':['Opening load','Mixed load'][row],'colormap':cmap,'colorbar_location':'right',
                'phase_contour_color':contour_color,
                'colorbar_pad_inches':.065,
                'panel_variable_text':True,'panel_title':ax.get_title(),
                'colorbar_variable_text':False,'coordinate_axes_visible':True,
                'coordinate_ticks':[0.,.5,1.],'time_title':False,'format_reference':'Figure 3',
                'gaussian_sigma_physical':scalar_sigmas.get(name,DISPLAY_SIGMA),
                'preprocessed_before_render':True,'processed_array':processed,'arrows_use_smoothed_vectors':True})
    stem='fracture_2d_mechanics'
    fig.savefig(FIG/(stem+'.pdf'),dpi=320)
    fig.savefig(FIG/(stem+'.png'),dpi=200);plt.close(fig)
    (FIG/(stem+'.json')).write_text(json.dumps(records,indent=2),encoding='utf8')
    print('Saved',stem,'(2 x 3, enhanced scalar smoothing)',flush=True)

def mechanics_figure(dim):
    if dim==2:return mechanics_planar_figure()
    if dim==3:
        from render_mechanics_solid import mechanics_solid_figure
        return mechanics_solid_figure()
    raise ValueError('Mechanical plates require dimension 2 or 3')
