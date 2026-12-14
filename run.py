"""Run the numerical studies with Python, NumPy and SciPy."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
from time import perf_counter

for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[key] = '1'

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'simulation'))
import numpy as np
from dg import DG
import fracture

RESULTS = ROOT/'results'


def patch(dim,folder):
    """Test the divergence and product flux against independent face integrals."""
    s = DG(2,dim)
    slope = np.array([.2,-.1,.15])[:dim]
    tensor = .2+.1*np.arange(s.m)
    stress = np.einsum('k,kij->ij',tensor,s.D)

    def residual(p,q):
        bu,_,face = s.coupling(np.r_[np.zeros(s.nu),p])
        return ((bu+face).T@q.ravel()).reshape(-1,dim)

    q = np.tile(tensor,(s.ns,1))
    const = residual(np.ones(s.ns),q)
    affine = residual(1+s.X.reshape(-1,dim)@slope,q)
    affine += np.repeat(s.vol/s.r,s.r)[:,None]*(stress@slope)
    # For cellwise constants integrate tractions on both sides explicitly.
    idx = np.arange(s.count)
    phase = .6+.1*(idx%3)
    Q = tensor+.15*(idx%2)[:,None]
    product = residual(np.repeat(phase,s.r),np.repeat(Q,s.r,axis=0))
    sigma = np.einsum('ek,kij->eij',Q,s.D)
    a,b = s.elem,s.elem.copy()
    b[s.internal] = s.elem[s.other[s.internal]]
    avg = (phase[a,None,None]*sigma[a]+phase[b,None,None]*sigma[b])*.5
    split = .25*(phase[a]+phase[b])[:,None,None]*(sigma[a]+sigma[b])
    def independent(flux):
        net = phase[a,None,None]*sigma[a]-flux
        traction = np.einsum('fij,fj->fi',net,s.normal)
        traction *= (s.weight*(1.+s.internal)/dim)[:,None]
        values = np.zeros_like(product)
        for col in s.trace.T:
            np.add.at(values,col,traction)
        return values
    ref = independent(avg)
    # Transform the residual covector to the original inset P1dc nodes.
    def patch_norm(v):
        z = v.reshape(s.count,s.r,dim)
        return np.max(abs((z-(1-s.shrink)*z.mean(axis=1,keepdims=True))/s.shrink))
    values = [patch_norm(v) for v in (const,affine,product-ref,independent(split)-ref)]
    if max(values[:3])>1.e-10 or values[3]<1.e-8:
        raise ArithmeticError(f'Flux patch failed: {values}')
    folder.mkdir(parents=True,exist_ok=True)
    with (folder/'patch_checks.csv').open('w',newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['constant','affine','full_product','factored_mismatch'])
        writer.writerow(values)


def solve(name,kind,n,d,steps,dt,lifting=True):
    folder = RESULTS/name
    folder.mkdir(parents=True,exist_ok=True)
    print('Computing',name,flush=True)
    start = perf_counter()
    DG(n,d).march(folder,kind,steps,dt,lifting)
    info = dict(N=n,dimension=d,steps=steps,dt=dt,lifting=lifting,study=kind,
                wall_seconds=perf_counter()-start,
                source_sha256=hashlib.sha256((ROOT/'simulation/dg.py').read_bytes()).hexdigest())
    (folder/'run_metadata.json').write_text(json.dumps(info,indent=2))
    if kind=='energy':
        data = np.genfromtxt(str(folder/'diagnostics.csv'),delimiter=',',names=True)
        defect = np.max(abs(data['balance_residual']))
        print(f'Maximum energy residual {defect:.6g}',flush=True)
        if not np.isfinite(defect) or (defect>1.e-11 if lifting else defect<1.e-8):
            raise ArithmeticError('Unexpected energy residual')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cases = fracture.BASE+fracture.INCLUSIONS
    parser.add_argument('case',nargs='?',default='quick',
                        choices=('quick','energy','accuracy','2d','fracture','inclusions','all','smoke',*cases))
    parser.add_argument('--time-n',type=int,default=4,help='Grid size for temporal refinement')
    parser.add_argument('--recheck',action='store_true',help='Add projection and half-step checks')
    args = parser.parse_args()
    if args.time_n<1:
        parser.error('--time-n must be positive')
    case = args.case
    if case in ('quick','energy','all','smoke'):
        for d,n in [(2,8),(3,2)]:
            if case=='quick' and d==3:
                break
            patch(d,RESULTS/f'dg_verified/patch_{d}d')
            solve(f'dg_verified/{d}d','energy',n,d,20,.001)
            solve(f'dg_verified/{d}d_no_lifting','energy',n,d,4,.001,False)
    if case in ('accuracy','all'):
        for n in (5,10,20,40,80):
            solve(f'coupled_accuracy/space_N{n}','space',n,2,1,.01)
            if args.recheck and n>=10:
                solve(f'coupled_accuracy/initial_N{n}','space',n,2,0,.01)
                if n<=40:
                    solve(f'coupled_accuracy/half_step_N{n}','space',n,2,2,.005)
        sub = 'temporal_exact' if args.time_n==4 else f'temporal_N{args.time_n}'
        for steps in (10,20,40,80,160):
            solve(f'{sub}/steps{steps}','time',args.time_n,2,steps,1/steps)
    if case=='smoke':
        solve('smoke/space','space',5,2,1,.01)
        solve('smoke/time','time',4,2,10,.1)
        for name in ('2d_opening','2d_circle','3d_opening','3d_sphere'):
            fracture.run(name,smoke=True)
    for name in cases:
        group = 'fracture' if name in fracture.BASE else 'inclusions'
        if case in (name,group,'all') or (case=='2d' and name.startswith('2d')):
            fracture.run(name)


if __name__=='__main__':
    main()
