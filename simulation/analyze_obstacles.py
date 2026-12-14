"""Independent raw-field verification of circle/sphere inclusion experiments."""
from pathlib import Path
import csv,json,hashlib,math
import numpy as np
from vtkmodules.util.numpy_support import vtk_to_numpy
from analyze_paired import ROOT,data,params,files,read,field,mesh_edges,connected_front,thickness_variation
from fracture_observables import mechanics,phase_measures,topology,gauge
from paper2_style import volume_grid
from check_reactions import verify as verify_reactions

OB=ROOT/'results/obstacle_fracture'
NAMES=['2d_control','2d_circle','3d_control','3d_sphere']
NAMES+=['2d_circle_lower_opening','3d_sphere_opening']

def plate_cases(dim):
    if dim==2:return ['2d_circle_lower_opening','2d_circle']
    inclusion='%dd_%s'%(dim,'circle' if dim==2 else 'sphere')
    return [inclusion+'_opening',inclusion]

def write_csv(path,rows):
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)

def verify_case(name):
    folder=OB/name;d=data(folder);p=params(folder);dim=int(p['dimension'])
    provenance=json.loads((folder/'run_metadata.json').read_text())
    assert hashlib.sha256((ROOT/provenance['source']).read_bytes()).hexdigest()==provenance['source_sha256']
    assert hashlib.sha256((ROOT/provenance['input_mesh']).read_bytes()).hexdigest()==provenance['input_mesh_sha256']
    assert abs(d['time'][-1]-1.)<1.e-12,name+' incomplete'
    assert np.array_equal(d['step'],np.arange(len(d['step'])))
    assert len(files(folder))==len(d['step'])
    for key,value in {'ell':.09,'Gc':.002,'nu':.001,'eta':1.e-7,'notch_tip':.2,
                      'notch_half':.015,'lambda':1.,'mu':1.,'umax':.14,
                      'mode':0. if name.endswith('_opening') else 1.,'steps':25.,
                      'radius':.15,'cx':.6,'cy':.5,'cz':.5,'contrast':20.,'volume_qforder':3.}.items():
        assert np.isclose(float(p[key]),value,rtol=1.e-12,atol=1.e-14),(name,key,p[key])
    on=int(p['obstacle_on']);assert on==int('_control' not in name)
    if dim==3:assert float(p['thickness'])==1. and float(p['tilt'])==float(p['spanamp'])==0.
    assert d['phase_kkt'].max()<2.e-4 and d['stagger_error'].max()<5.e-5
    assert d['healing_violation'].max()<1.e-8 and d['bound_violation'].max()<1.e-8
    for time in [0.,.2,.4,.6,.8,1.]:assert np.min(abs(d['time']-time))<1.e-9
    rows=[];prev=None;mesh_hash=None;edges=None;previous_phase=None;boundary_error=0.
    maximum={'elastic':0.,'fracture':0.,'viscous':0.,'healing':0.,'body_damage':0.}
    for step,fn in enumerate(files(folder)):
        raw=read(fn);g=volume_grid(raw)
        xyz=vtk_to_numpy(g.GetPoints().GetData()).astype(float)
        conn=vtk_to_numpy(g.GetCells().GetConnectivityArray());off=vtk_to_numpy(g.GetCells().GetOffsetsArray())
        cells=conn[off[:-1,None]+np.arange(dim+1)]
        signature=hashlib.sha256(xyz.tobytes()+cells.tobytes()).hexdigest()
        if mesh_hash is None:
            mesh_hash=signature;edges=mesh_edges(g)
            indicator=vtk_to_numpy(g.GetCellData().GetArray('inclusion_region')).ravel()
            body_nodes=np.unique(cells[indicator>.5])
            factor=vtk_to_numpy(g.GetCellData().GetArray('material_factor')).ravel()
            assert np.allclose(factor,1.+19.*on*indicator,rtol=0.,atol=1.e-12)
            # The grip lifting has support only in matrix elements, so the
            # previously verified homogeneous-material reaction evaluator applies.
            grip=np.any(xyz[cells,1]>1.-1.e-6,axis=1)
            assert np.all(factor[grip]==1.)
        assert signature==mesh_hash
        displacement=field(g,'displacement');q=float(d['load'][step])
        top=xyz[:,1]>1.-1.e-6;bottom=xyz[:,1]<1.e-6;left=xyz[:,0]<1.e-6
        mode=int(p['mode'])
        constraints=[displacement[top,1]-(q if mode==0 else .55*q),displacement[bottom,1]]
        if mode==0:constraints.append(displacement[left,0])
        else:constraints.extend([displacement[top,0]-.8*q,displacement[bottom,0]])
        if dim==3:
            transverse=top|bottom|(xyz[:,2]<1.e-6)|(xyz[:,2]>1.-1.e-6)
            constraints.append(displacement[transverse,2])
        boundary_error=max(boundary_error,max(float(np.max(abs(v))) for v in constraints))
        assert boundary_error<1.e-9,(name,step,'loading boundary mismatch',boundary_error)
        a=field(g,'damage_raw');assert a.min()>-1.e-8 and a.max()<1.+1.e-8
        assert np.max(abs(a+field(g,'phi')-1.))<1.e-12
        if prev is not None:maximum['healing']=max(maximum['healing'],float(np.max(prev-a)))
        assert maximum['healing']<1.e-8
        if on:
            maximum['body_damage']=max(maximum['body_damage'],float(np.max(abs(a[body_nodes]))))
            assert maximum['body_damage']<1.e-10
        prev=a.copy()
        augmented,elastic=mechanics(g)
        fracture,mass_change,previous_phase=phase_measures(g,.002,.09,previous_phase)
        viscous=.001*mass_change/(2.*d['dt'][step])
        for kind,value,column in [('elastic',elastic,'E_elastic'),('fracture',fracture,'E_fracture'),('viscous',viscous,'viscous_increment')]:
            error=abs(value-d[column][step])/max(abs(float(d[column][step])),1.e-14)
            maximum[kind]=max(maximum[kind],error);assert error<3.e-4,(name,step,kind,error)
        connected,fragments,measure=topology(g)
        opening,slip=gauge(g,.015,dim)
        front,detached=connected_front(xyz,a,edges,tip=.2)
        density=vtk_to_numpy(augmented.GetCellData().GetArray('elastic_energy_mean'))
        delta=xyz[cells[:,1:],:dim]-xyz[cells[:,0:1],:dim]
        volume=abs(np.linalg.det(delta))/math.factorial(dim)
        body_energy=float(np.sum(volume[indicator>.5]*density[indicator>.5]))
        rows.append({'step':step,'time':float(d['time'][step]),'load':float(d['load'][step]),
             'CMOD_increment':opening,'sliding_increment':slip,'connected_front_x':front,
             'detached_high_damage_nodes':detached,'load_path_connected_a09':connected,
             'significant_material_fragments_a09':fragments,'retained_material_measure_a09':measure,
             'elastic_energy_recomputed':elastic,'fracture_energy_recomputed':fracture,
             'viscous_increment_recomputed':viscous,'inclusion_region_elastic_energy':body_energy})
    write_csv(folder/'fracture_observables.csv',rows)
    reaction=verify_reactions(folder,include_work=True)
    error_force=0.;error_work=0.
    for row in reaction:
        step=int(row['step'])
        error_force=max(error_force,abs(row['weak_Rx']-d['reaction_x'][step]),abs(row['weak_Ry']-d['reaction_y'][step]))
        error_work=max(error_work,abs(row['load']*row['load_reaction']-2.*d['E_elastic'][step]))
    peak=max(r['weak_resultant'] for r in reaction)
    assert error_force/max(peak,1.e-14)<2.e-4
    assert error_work/max(float(d['E_elastic'].max()),1.e-14)<2.e-4
    failure=next((r['time'] for r in rows if r['load_path_connected_a09']==0),None)
    report={'parameters':p,'accepted_steps':len(rows)-1,'max_relative_moment_errors':maximum,
        'discretization':{'type':'conforming unstructured simplices','legacy_Nx_Ny_Nz_do_not_control_the_mesh':True},
        'legacy_broken_area_column_measures':'area' if dim==2 else 'volume',
        'exported_mesh_sha256':mesh_hash,'peak_resultant':peak,'final_resultant':reaction[-1]['weak_resultant'],
        'final_to_peak_resultant':reaction[-1]['weak_resultant']/peak,
        'reaction_recomputation_max_absolute_error':error_force,'max_loading_work_identity_error':error_work,
        'max_loading_boundary_error':boundary_error,'loading_mode':'opening' if int(p['mode'])==0 else 'mixed',
        'disconnection_time_a09':failure,'final_fragments_a09':rows[-1]['significant_material_fragments_a09'],
        'final_front':rows[-1]['connected_front_x'],'final_CMOD':rows[-1]['CMOD_increment'],
        'final_slip':rows[-1]['sliding_increment'],'final_elastic_energy':float(d['E_elastic'][-1]),
        'final_fracture_energy':float(d['E_fracture'][-1]),'max_KKT':float(d['phase_kkt'].max()),
        'final_inclusion_region_elastic_energy':rows[-1]['inclusion_region_elastic_energy'],
        'all_checks_passed':True}
    if dim==3:
        report.update(thickness_variation(folder,nz=17));report['thickness_sampling_grid']=[71,75,17]
    (folder/'verification.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    print(name,'verified; fragments',report['final_fragments_a09'],'disconnection',failure,
          'energy error',maximum['elastic'],flush=True)
    return report

def summaries(reports):
    comparison={}
    for dim,shape in [(2,'circle'),(3,'sphere')]:
        keys=['%dd_control'%dim,'%dd_%s'%(dim,shape)]
        a,b=[reports[k] for k in keys]
        assert a['exported_mesh_sha256']==b['exported_mesh_sha256']
        comparison[str(dim)]={'peak_resultant_ratio':b['peak_resultant']/a['peak_resultant'],
            'final_fracture_energy_ratio':b['final_fracture_energy']/a['final_fracture_energy'],
            'control_disconnection_time':a['disconnection_time_a09'],'obstacle_disconnection_time':b['disconnection_time_a09']}
        lines=[r'\begin{tabular}{lrrrrr}\hline',r'Case & $N_v$ & $N_t$ & $N_s$ & $R_{\max}$ & Fragments \\\hline']
        table_keys=[keys[0]]+plate_cases(dim)
        for key,label in zip(table_keys,['Mixed control','Opening '+shape,'Mixed '+shape]):
            r=reports[key];p=r['parameters']
            lines.append('%s & %s & %s & %d & %.5f & %d \\\\'%(label,p['vertices'],p['elements'],r['accepted_steps'],r['peak_resultant'],r['final_fragments_a09']))
        lines.append(r'\hline\end{tabular}')
        (OB/('table_%dd.tex'%dim)).write_text('\n'.join(lines),encoding='utf8')
        opening=reports[plate_cases(dim)[0]]
        first_open=volume_grid(read(files(OB/plate_cases(dim)[0])[0]))
        first_mixed=volume_grid(read(files(OB/plate_cases(dim)[1])[0]))
        if dim==2:
            from check_opening_branch_symmetry import mesh_reflection_permutation
            permutation=mesh_reflection_permutation(first_open,first_mixed)
            assert np.allclose(field(first_open,'damage_raw'),field(first_mixed,'damage_raw')[permutation],rtol=0.,atol=1.e-10)
            mesh_record=json.loads((ROOT/'meshes/circle_lower_provenance.json').read_text())
            control_record=json.loads((OB/'2d_circle/run_metadata.json').read_text())
            assert mesh_record['source_sha256']==control_record['input_mesh_sha256']
            lower=json.loads((OB/'2d_circle_lower_opening/run_metadata.json').read_text())
            assert mesh_record['mesh_sha256']==lower['input_mesh_sha256']
        else:
            assert opening['exported_mesh_sha256']==b['exported_mesh_sha256']
            assert np.allclose(field(first_open,'damage_raw'),field(first_mixed,'damage_raw'),rtol=0.,atol=1.e-12)
    result={'cases':reports,'comparisons':comparison,
            'branch_aligned_planar_opening':'2d_circle_lower_opening',
            'plate_cases':{str(dim):plate_cases(dim) for dim in (2,3)},
            'plate_rows':['Opening load','Mixed load'],'all_checks_passed':True}
    (OB/'verification.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    return result

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--case',choices=NAMES);parser.add_argument('--reuse-verified',action='store_true');args=parser.parse_args()
    names=[args.case] if args.case else NAMES;reports={}
    for name in names:
        path=OB/name/'verification.json'
        reports[name]=json.loads(path.read_text()) if args.reuse_verified and path.exists() else verify_case(name)
    if len(reports)==len(NAMES):summaries(reports)
