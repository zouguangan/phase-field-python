"""Raw-field fracture observables, separate from paper2 display smoothing."""
import csv,json,math
import numpy as np
import vtk
from vtkmodules.util.numpy_support import vtk_to_numpy,numpy_to_vtk
from analyze_paired import ROOT,FR,data,files,read,params,field,common_snapshots,mesh_edges,connected_front
from paper2_style import volume_grid,probe_fields,FIG

def mechanics(g):
    g=volume_grid(g);p=vtk_to_numpy(g.GetPoints().GetData()).astype(float)
    conn=vtk_to_numpy(g.GetCells().GetConnectivityArray());off=vtk_to_numpy(g.GetCells().GetOffsetsArray())
    dim=3 if g.GetCellType(0)==10 else 2
    cells=conn[off[:-1,None]+np.arange(dim+1)]
    x=p[cells,:dim];D=x[:,1:,:]-x[:,0:1,:];inv=np.linalg.inv(D)
    grad=np.zeros((len(cells),dim+1,dim));grad[:,1:,:]=inv.transpose(0,2,1);grad[:,0,:]=-grad[:,1:,:].sum(axis=1)
    u=field(g,'displacement');a=field(g,'damage_raw')
    gu=np.einsum('nik,nij->nkj',u[cells,:dim],grad);eps=.5*(gu+gu.transpose(0,2,1))
    tr=eps.trace(axis1=1,axis2=2);stress=2.*eps+tr[:,None,None]*np.eye(dim)
    material=g.GetCellData().GetArray('material_factor')
    factor=np.ones(len(cells)) if material is None else vtk_to_numpy(material).astype(float).ravel()
    stress*=factor[:,None,None]
    phi=1.-a[cells];n=dim+1
    degradation=(np.sum(phi*phi,axis=1)+np.sum(phi,axis=1)**2)/(n*(n+1))+1.e-7
    meanstress=stress*degradation[:,None,None]
    sigma3=np.zeros((len(cells),3,3));sigma3[:,:dim,:dim]=meanstress
    if dim==2:sigma3[:,2,2]=degradation*factor*tr
    dev=sigma3-sigma3.trace(axis1=1,axis2=2)[:,None,None]*np.eye(3)/3.
    vm=np.sqrt(1.5*np.sum(dev*dev,axis=(1,2)))
    S=np.sum(eps*stress,axis=(1,2));energy=.5*degradation*S
    for name,values in [('sigma_vm_mean',vm),('elastic_energy_mean',energy)]:
        arr=numpy_to_vtk(values,deep=True);arr.SetName(name);g.GetCellData().AddArray(arr)
    for name,values in [('displacement_magnitude',np.linalg.norm(u[:,:dim],axis=1)),('displacement_y',u[:,1])]:
        arr=numpy_to_vtk(values,deep=True);arr.SetName(name);g.GetPointData().AddArray(arr)
    vol=abs(np.linalg.det(D))/math.factorial(dim)
    return g,float(np.sum(energy*vol))

def topology(g,threshold=.9):
    g=volume_grid(g);g.GetPointData().SetActiveScalars('damage_raw')
    clip=vtk.vtkClipDataSet();clip.SetInputData(g);clip.SetValue(threshold);clip.InsideOutOn();clip.Update()
    connect=vtk.vtkConnectivityFilter();connect.SetInputConnection(clip.GetOutputPort())
    connect.SetExtractionModeToAllRegions();connect.ColorRegionsOn();connect.Update();out=connect.GetOutput()
    if not out.GetNumberOfCells():return 0,0,0.
    pts=vtk_to_numpy(out.GetPoints().GetData());regions=field(out,'RegionId').astype(int)
    bottom=set(regions[pts[:,1]<1.e-5]);top=set(regions[pts[:,1]>1.-1.e-5])
    connected=int(bool(bottom&top))
    size=vtk.vtkCellSizeFilter();size.SetInputData(out);size.SetComputeArea(True);size.SetComputeVolume(True);size.Update()
    sized=size.GetOutput();dim=3 if g.GetCellType(0)==10 else 2
    measure=vtk_to_numpy(sized.GetCellData().GetArray('Volume' if dim==3 else 'Area'))
    cellregions=vtk_to_numpy(sized.GetCellData().GetArray('RegionId')).astype(int)
    volumes=np.bincount(cellregions,weights=measure);total=float(volumes.sum())
    count=int(np.sum(volumes>=.01*max(total,1.e-30)))
    return connected,count,total

def phase_measures(g,Gc,ell,previous=None):
    """Exact affine fracture energy and damage-change L2 moment."""
    g=volume_grid(g);p=vtk_to_numpy(g.GetPoints().GetData()).astype(float)
    dim=3 if g.GetCellType(0)==10 else 2;n=dim+1
    conn=vtk_to_numpy(g.GetCells().GetConnectivityArray());off=vtk_to_numpy(g.GetCells().GetOffsetsArray())
    cells=conn[off[:-1,None]+np.arange(n)];D=p[cells[:,1:],:dim]-p[cells[:,0:1],:dim]
    vol=abs(np.linalg.det(D))/math.factorial(dim);a=field(g,'damage_raw')
    gradient=np.einsum('nij,nj->ni',np.linalg.inv(D),a[cells[:,1:]]-a[cells[:,0:1]])
    def mean_square(values):return (np.sum(values*values,axis=1)+np.sum(values,axis=1)**2)/(n*(n+1))
    energy=float(np.sum(vol*(Gc*ell*np.sum(gradient*gradient,axis=1)+Gc/(4.*ell)*mean_square(a[cells]))))
    mass_change=0. if previous is None else float(np.sum(vol*mean_square((a-previous)[cells])))
    return energy,mass_change,a

def gauge(g,notch_half,dim):
    z=0. if dim==2 else .5*(g.GetBounds()[4]+g.GetBounds()[5])
    points=np.array([[.1,.5+1.05*notch_half,z],[.1,.5-1.05*notch_half,z]])
    fields,valid=probe_fields(g,points,['displacement']);assert valid.all()
    jump=fields['displacement'][0]-fields['displacement'][1]
    return float(jump[1]),float(jump[0])

def calculate(names=None):
    summary={}
    names=names or ['2d_opening','2d_mixed','3d_opening','3d_mixed']
    for name in names:
        folder=FR/name;p=params(folder);d=data(folder);dim=int(p['dimension']);rows=[];relative_errors=[]
        fracture_errors=[];viscous_errors=[];previous=None
        assert abs(d['time'][-1]-1.)<1.e-12,name+' is not complete'
        need_front=not (folder/'connected_front.csv').exists();front_rows=[];edges=None
        for fn in files(folder):
            step=int(fn.stem.split('_')[1]);g=read(fn)
            if need_front:
                if edges is None:edges=mesh_edges(g);points=vtk_to_numpy(g.GetPoints().GetData())
                front,detached=connected_front(points,field(g,'damage_raw'),edges)
                front_rows.append({'step':step,'time':float(d['time'][step]),'connected_front_x':front,'detached_high_damage_nodes':detached})
            c,n,vol=topology(g);opening,slip=gauge(g,float(p['notch_half']),dim)
            _,energy=mechanics(g)
            rel=abs(energy-d['E_elastic'][step])/max(float(d['E_elastic'][step]),1.e-14);relative_errors.append(rel)
            fracture,mass_change,previous=phase_measures(g,float(p['Gc']),float(p['ell']),previous)
            fracture_rel=abs(fracture-d['E_fracture'][step])/max(float(d['E_fracture'][step]),1.e-14)
            viscous=float(p['nu'])*mass_change/(2.*float(d['dt'][step]))
            viscous_rel=abs(viscous-d['viscous_increment'][step])/max(float(d['viscous_increment'][step]),1.e-14)
            fracture_errors.append(fracture_rel);viscous_errors.append(viscous_rel)
            rows.append({'step':step,'time':float(d['time'][step]),'load':float(d['load'][step]),
                'CMOD_increment':opening,'sliding_increment':slip,'load_path_connected_a09':c,
                'significant_material_fragments_a09':n,'retained_material_measure_a09':vol,
                'elastic_energy_recomputed':energy,'elastic_energy_export_relative_difference':rel,
                'fracture_energy_recomputed':fracture,'fracture_energy_export_relative_difference':fracture_rel,
                'viscous_increment_recomputed':viscous,'viscous_export_relative_difference':viscous_rel})
        assert max(fracture_errors)<3.e-4,(name,'fracture',max(fracture_errors))
        assert max(viscous_errors)<3.e-4,(name,'viscosity',max(viscous_errors))
        assert max(relative_errors)<3.e-4,(name,max(relative_errors))
        with (folder/'fracture_observables.csv').open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
        if need_front:
            with (folder/'connected_front.csv').open('w',newline='') as f:
                writer=csv.DictWriter(f,fieldnames=list(front_rows[0]));writer.writeheader();writer.writerows(front_rows)
        failure=next((r['time'] for r in rows if r['load_path_connected_a09']==0),None)
        summary[name]={'dimension':dim,'frames':len(rows),'topology_threshold':.9,
            'fragment_minimum_fraction':.01,'disconnection_time':failure,
            'final_significant_fragments':rows[-1]['significant_material_fragments_a09'],
            'final_CMOD_increment':rows[-1]['CMOD_increment'],
            'final_sliding_increment':rows[-1]['sliding_increment'],
            'max_relative_energy_recomputation_error':max(relative_errors),
            'max_relative_fracture_energy_error':max(fracture_errors),
            'max_relative_viscous_increment_error':max(viscous_errors)}
        print(name,summary[name],flush=True)
    report='raw_observables_verification.json' if len(names)==4 else 'partial_observables_verification.json'
    (FIG/report).write_text(json.dumps(summary,indent=2),encoding='utf-8')
    return summary

if __name__=='__main__':calculate()
