"""Verify new DG and paired fracture data and produce manuscript diagnostics.

Requires NumPy, Matplotlib and VTK.
No plots or tabulated numbers are generated from assumed crack paths.
"""
from pathlib import Path
import csv,json,hashlib,math
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from vtkmodules.vtkIOXML import vtkXMLUnstructuredGridReader
from vtkmodules.util.numpy_support import vtk_to_numpy,numpy_to_vtk
from vtkmodules.vtkCommonCore import vtkPoints
from vtkmodules.vtkCommonDataModel import vtkPolyData
from vtkmodules.vtkFiltersCore import vtkProbeFilter
from check_reactions import verify as verify_reactions

ROOT=Path(__file__).resolve().parents[1]
FR=ROOT/'results/fracture_q3';DG=ROOT/'results/dg_verified'
FIG=FR/'figures';FIG.mkdir(exist_ok=True,parents=True)
plt.rcParams.update({'font.family':'serif','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'savefig.bbox':'tight'})

def data(folder):
    with (folder/'diagnostics.csv').open() as f:r=list(csv.DictReader(f))
    return {k:np.array([float(row[k]) for row in r]) for k in r[0]}

def params(folder):
    return dict(line.split('=',1) for line in (folder/'parameters.txt').read_text().splitlines() if '=' in line)

def read(path):
    reader=vtkXMLUnstructuredGridReader();reader.SetFileName(str(path));reader.Update()
    grid=reader.GetOutput();assert grid.GetNumberOfCells()>0
    return grid

def field(grid,name):return vtk_to_numpy(grid.GetPointData().GetArray(name)).astype(float)

def files(folder):return sorted(folder.glob('step_*.vtu'),key=lambda f:int(f.stem.split('_')[1]))

def times_files(folder):
    d=data(folder);times={int(s):t for s,t in zip(d['step'],d['time'])}
    return {round(times[int(f.stem.split('_')[1])],8):f for f in files(folder)}

BASELINE_SNAPSHOT_TIMES=(0.,.48,.58,1.)

def common_snapshots(mode, planar=False):
    """The same actual accepted times for both loads and both dimensions."""
    assert mode in ('opening','mixed')
    cases = ['2d_opening','2d_mixed']
    if not planar:
        cases += ['3d_opening','3d_mixed']
    maps={name:times_files(FR/name) for name in cases}
    for name,mapping in maps.items():
        assert abs(max(mapping)-1.)<1.e-8,name+' must be complete'
        assert all(t in mapping for t in BASELINE_SNAPSHOT_TIMES),(name,BASELINE_SNAPSHOT_TIMES)
    a=maps['2d_'+mode]
    if planar:
        return [(t,a[t],None) for t in BASELINE_SNAPSHOT_TIMES]
    b=maps['3d_'+mode]
    return [(t,a[t],b[t]) for t in BASELINE_SNAPSHOT_TIMES]

def probe(grid,points):
    p=vtkPoints();p.SetData(numpy_to_vtk(np.ascontiguousarray(points),deep=True))
    poly=vtkPolyData();poly.SetPoints(p)
    filt=vtkProbeFilter();filt.SetSourceData(grid);filt.SetInputData(poly);filt.Update()
    out=filt.GetOutput()
    return field(out,'damage_raw'),field(out,'vtkValidPointMask')>.5

def thickness_variation(folder,nz=7):
    g=read(files(folder)[-1]);xx,yy=np.meshgrid(np.linspace(.38,.98,71),np.linspace(.13,.87,75))
    xy=np.column_stack([xx.ravel(),yy.ravel()]);values=[];masks=[]
    for z in np.linspace(g.GetBounds()[4],g.GetBounds()[5],nz):
        pts=np.column_stack([xy,np.full(len(xy),z)])
        a,valid=probe(g,pts);values.append(a);masks.append(valid)
    values=np.array(values);mask=np.all(masks,axis=0);assert mask.mean()>.98
    rms=float(np.sqrt(np.mean(np.var(values[:,mask],axis=0))))
    relative=rms/max(float(np.sqrt(np.mean(values[:,mask]**2))),1.e-14)
    return {'rms_damage_thickness_variation':rms,'relative_damage_thickness_variation':relative,'valid_sample_fraction':float(mask.mean())}

def scientific(value):
    if value==0:return '$0$'
    exponent=int(math.floor(math.log10(abs(value))));mant=value/10.**exponent
    return '$%.1f\\!\\times\\!10^{%d}$'%(mant,exponent)

def mesh_edges(grid):
    dim=3 if grid.GetCellTypesArray().GetRange()[1]>=10 else 2
    kinds=vtk_to_numpy(grid.GetCellTypesArray());offset=vtk_to_numpy(grid.GetCells().GetOffsetsArray())
    conn=vtk_to_numpy(grid.GetCells().GetConnectivityArray())
    cells=conn[offset[:-1][kinds==(10 if dim==3 else 5)][:,None]+np.arange(dim+1)]
    import itertools
    return np.concatenate([cells[:,[i,j]] for i,j in itertools.combinations(range(dim+1),2)])

def connected_front(points,a,edges,tip=.35):
    """Exact connectivity of the affine superlevel set via simplex vertices."""
    high=a>.9;active_edges=edges[high[edges[:,0]]&high[edges[:,1]]]
    parent=np.arange(len(a))
    def find(i):
        while parent[i]!=i:
            parent[i]=parent[parent[i]];i=parent[i]
        return i
    for i,j in active_edges:
        ri=find(i);rj=find(j)
        if ri!=rj:parent[ri]=rj
    seed=np.flatnonzero(high&(points[:,0]<=tip+1.e-5)&(abs(points[:,1]-.5)<.08));assert len(seed)>0
    roots={find(i) for i in seed}
    connected=np.array([i for i in np.flatnonzero(high) if find(i) in roots],dtype=int)
    return max(tip,float(points[connected,0].max())),int(high.sum()-len(connected))

def verify_dg():
    report={}
    lines=[r'\begin{tabular}{rrrrrrr}\hline',
           r'$d$ & $N_K$ & DOFs & Starter defect & BDF2 defect & $\max J_u$ & No lifting \\\hline']
    for column,dim in enumerate((2,3)):
        folder=DG/(str(dim)+'d');d=data(folder);p=params(folder)
        control=data(DG/(str(dim)+'d_no_lifting'))
        assert control['step'][-1]==4
        assert d['step'][-1]==20 and np.isfinite(np.array(list(d.values()))).all()
        assert np.max(abs(d['balance_residual'][1:]))<1.e-11
        assert np.max(np.diff(d['E_G'][1:]))<1.e-12
        assert d['jump_u'][1:].max()>1.e-8
        assert np.max(abs(control['balance_residual'][1:]))>1.e-8
        with (folder/'final_coefficients.csv').open() as f:raw=list(csv.DictReader(f))
        ph=np.array([float(row['phi']) for row in raw]);assert len(ph)==int(p['scalar_dofs'])
        assert abs(ph.min()-d['phi_min'][-1])<1.e-12
        report[str(dim)+'d']={'parameters':p,'starter_defect':float(abs(d['balance_residual'][1])),
             'max_bdf2_defect':float(np.max(abs(d['balance_residual'][2:]))),
             'max_jump_u':float(d['jump_u'].max()),'max_jump_phi':float(d['jump_phi'].max()),
             'no_lifting_defect':float(np.max(abs(control['balance_residual'][1:]))),
             'initial_modified_energy':float(d['E_modified'][0]),'final_modified_energy':float(d['E_modified'][-1]),
             'phi_min':float(d['phi_min'].min()),'phi_max':float(d['phi_max'].max())}
        r=report[str(dim)+'d']
        with (DG/('patch_%dd'%dim)/'patch_checks.csv').open() as f:patch=next(csv.DictReader(f))
        r['patch_checks']={k:float(v) for k,v in patch.items()}
        assert max(float(patch[k]) for k in ['constant','affine','full_product'])<1.e-10
        assert float(patch['factored_mismatch'])>1.e-8
        lines.append('%d & %s & %s & %s & %s & %s & %s \\\\'%(dim,p['elements'],p['total_dofs'],
            scientific(r['starter_defect']),scientific(r['max_bdf2_defect']),scientific(r['max_jump_u']),scientific(r['no_lifting_defect'])))
    lines.append(r'\hline\end{tabular}')
    (DG/'table.tex').write_text('\n'.join(lines),encoding='utf-8')
    (DG/'verification.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    return report

def verify_fracture(planar=False):
    report={};names=['2d_opening','3d_opening','2d_mixed','3d_mixed']
    if planar:
        names=['2d_opening','2d_mixed']
    for name in names:
        folder=FR/name;d=data(folder);p=params(folder)
        # These plates document one fixed material, regularization and geometry.
        expected={'lambda':1.,'mu':1.,'ell':.035,'Gc':.002,'nu':.001,
                  'eta':1.e-7,'notch_tip':.35,'notch_half':.035/6.,'steps':50.}
        expected['umax']=.10 if name.endswith('opening') else .12
        expected['mode']=0. if name.endswith('opening') else 1.
        if name.startswith('3d'):
            expected.update({'thickness':.12,'Nz':3.,
                'tilt':0.,
                'spanamp':0.})
        for key,value in expected.items():
            assert np.isclose(float(p[key]),value,rtol=1.e-12,atol=1.e-14),(name,key,p[key],value)
        assert abs(d['time'][-1]-1.)<1.e-12,name+' incomplete'
        assert np.array_equal(d['step'],np.arange(len(d['step'])))
        assert np.all(np.diff(d['time'])>0) and np.isfinite(np.array(list(d.values()))).all()
        assert d['phase_kkt'].max()<2.e-4 and d['healing_violation'].max()<1.e-8 and d['bound_violation'].max()<1.e-8
        assert d['stagger_error'][1:].max()<2.e-5
        prev=None;violation=0.;export_bounds=0.;export_type=None;coordinate_type=None;displacement_type=None;mesh_hash=None;edges=None;fronts=[]
        for fn in files(folder):
            g=read(fn);a=field(g,'damage_raw');export_type=g.GetPointData().GetArray('damage_raw').GetDataTypeAsString()
            coordinate_type=g.GetPoints().GetData().GetDataTypeAsString()
            displacement_type=g.GetPointData().GetArray('displacement').GetDataTypeAsString()
            geometry_bytes=vtk_to_numpy(g.GetPoints().GetData()).tobytes()+vtk_to_numpy(g.GetCells().GetConnectivityArray()).tobytes()
            this_hash=hashlib.sha256(geometry_bytes).hexdigest()
            if mesh_hash is None:mesh_hash=this_hash
            assert this_hash==mesh_hash,'Exported mesh or node ordering changed'
            if edges is None:edges=mesh_edges(g);points=vtk_to_numpy(g.GetPoints().GetData())
            front,detached=connected_front(points,a,edges);step_id=int(fn.stem.split('_')[1])
            fronts.append({'step':step_id,'time':float(d['time'][step_id]),'connected_front_x':front,'detached_high_damage_nodes':detached})
            assert np.isfinite(a).all()
            if prev is not None:violation=max(violation,float(np.max(prev-a)))
            export_bounds=max(export_bounds,float(-a.min()),float(a.max()-1.));prev=a
        assert violation<2.e-6 and export_bounds<2.e-6
        with (folder/'connected_front.csv').open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(fronts[0]));writer.writeheader();writer.writerows(fronts)
        reaction=verify_reactions(folder,include_work=True)
        rd={int(r['step']):r for r in reaction};force=np.array([r['weak_resultant'] for r in reaction])
        discrepancy=0.;work_defect=0.
        for step,rx,ry in zip(d['step'],d['reaction_x'],d['reaction_y']):
            if int(step) in rd:
                r=rd[int(step)];discrepancy=max(discrepancy,abs(rx-r['weak_Rx']),abs(ry-r['weak_Ry']))
                if r['load']>0:work_defect=max(work_defect,abs(r['load_reaction']-2.*d['E_elastic'][int(step)]/r['load']))
        assert discrepancy/max(force.max(),1.e-10)<2.e-4
        assert work_defect/max(max(abs(r['load_reaction']) for r in reaction),1.e-10)<2.e-4
        r={'parameters':p,'accepted_steps':len(d['time'])-1,'max_KKT':float(d['phase_kkt'].max()),
           'max_stagger_error':float(d['stagger_error'][1:].max()),'max_healing':float(d['healing_violation'].max()),
           'max_bound_violation':float(d['bound_violation'].max()),'export_healing':violation,'export_bound_violation':export_bounds,
           'export_scalar_type':export_type,'reaction_recompute_abs_difference':discrepancy,
           'export_coordinate_type':coordinate_type,'export_displacement_type':displacement_type,
           'exported_mesh_sha256':mesh_hash,
           'max_proportional_loading_work_defect':work_defect,'final_load_conjugate_reaction':reaction[-1]['load_reaction'],
           'initial_front':fronts[0]['connected_front_x'],'final_front':fronts[-1]['connected_front_x'],
           'final_front_all_components':float(d['crack_front_x'][-1]),'final_detached_high_damage_nodes':fronts[-1]['detached_high_damage_nodes'],
           'peak_reaction':float(force.max()),'final_to_peak_reaction':float(force[-1]/force.max()),
           'final_elastic_energy':float(d['E_elastic'][-1]),'final_fracture_energy':float(d['E_fracture'][-1])}
        if name.startswith('3d'):r.update(thickness_variation(folder))
        report[name]=r
    if planar:
        (FR/'verification_2d.json').write_text(json.dumps(report,indent=2))
        return report
    comparisons={}
    for mode in ['opening','mixed']:
        a=report['2d_'+mode]['parameters'];b=report['3d_'+mode]['parameters']
        for key in ['lambda','mu','ell','Gc','nu','eta','notch_tip','notch_half','umax','steps']:assert a[key]==b[key],key
        mesh=ROOT/'meshes'/('3d_'+mode+'.npz')
        base=ROOT/b['base_mesh']
        assert base.resolve()==mesh.resolve()
        assert len(files(FR/('2d_'+mode))) == report['2d_'+mode]['accepted_steps']+1
        assert len(files(FR/('3d_'+mode))) == report['3d_'+mode]['accepted_steps']+1
        snap=common_snapshots(mode)
        comparisons[mode]={'common_snapshot_times':[x[0] for x in snap],
              'figure_snapshot_times':[x[0] for x in snap],
              'volume_mesh_sha256':hashlib.sha256(mesh.read_bytes()).hexdigest()}
        d2=data(FR/('2d_'+mode));d3=data(FR/('3d_'+mode))
        common=np.linspace(0,1,501)
        f2=np.sqrt(d2['reaction_x']**2+d2['reaction_y']**2)
        f3=np.sqrt(d3['reaction_x']**2+d3['reaction_y']**2)/.12
        delta=np.interp(common,d2['time'],f2)-np.interp(common,d3['time'],f3)
        comparisons[mode]['relative_reaction_history_L2']=float(np.linalg.norm(delta)/np.linalg.norm(np.interp(common,d2['time'],f2)))
        comparisons[mode]['normalized_peak_reaction_relative_difference']=float(abs(f3.max()-f2.max())/f2.max())
    result={'cases':report,'comparisons':comparisons,'all_checks_passed':True}
    (FR/'verification.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    lines=[r'\begin{tabular}{lrrrr}\hline',r'Case & $N_v$ & $N_s$ & $x_c$ & $R_f/R_{\max}$ \\\hline']
    for name in names:
        r=report[name];label=name.replace('_',' ').replace('2d','2D').replace('3d','3D')
        lines.append('%s & %s & %d & %.3f & %.4f \\\\'%(label,r['parameters']['vertices'],r['accepted_steps'],r['final_front'],r['final_to_peak_reaction']))
    lines.append(r'\hline\end{tabular}');(FR/'table.tex').write_text('\n'.join(lines),encoding='utf-8')
    return result

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('study',choices=['energy','fracture','2d'])
    args=p.parse_args()
    if args.study=='energy':
        print(json.dumps(verify_dg(),indent=2))
    else:
        verify_fracture(args.study=='2d')
