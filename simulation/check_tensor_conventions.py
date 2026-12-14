"""Independent spectral checks of 2D/3D tensor, Mandel and plane-strain algebra."""
from pathlib import Path
import json,itertools
import numpy as np

rng=np.random.RandomState(20261116);report={};lam=mu=1.
for dim in (2,3):
    pairs=[(i,i) for i in range(dim)]+list(itertools.combinations(range(dim),2))
    basis=[]
    for i,j in pairs:
        e=np.zeros((dim,dim));e[i,j]=1. if i==j else 1./np.sqrt(2.)
        if i!=j:e[j,i]=e[i,j]
        basis.append(e)
    basis=np.array(basis)
    C=np.array([[np.sum(a*(2.*mu*b+lam*np.trace(b)*np.eye(dim))) for b in basis] for a in basis])
    val,vec=np.linalg.eigh(C);Dref=(vec*np.sqrt(val)).dot(vec.T)
    aa=np.sqrt(2.*mu);bb=(np.sqrt(2.*mu+dim*lam)-aa)/dim
    maxroot=maxmetric=maxtraction=0.
    for k in range(1000):
        coeff=rng.normal(size=len(pairs));A=np.einsum('k,kij->ij',coeff,basis)
        DA=aa*A+bb*np.trace(A)*np.eye(dim)
        Dcoeff=np.einsum('kij,ij->k',basis,DA)
        maxroot=max(maxroot,float(np.max(abs(Dcoeff-Dref.dot(coeff)))))
        B=rng.normal(size=(dim,dim));B=(B+B.T)/2.
        bcoeff=np.einsum('kij,ij->k',basis,B)
        maxmetric=max(maxmetric,float(abs(np.sum(A*B)-coeff.dot(bcoeff))))
        n=rng.normal(size=dim);n/=np.linalg.norm(n)
        # Reconstructing Mandel shear must divide its stored value by sqrt(2).
        direct=DA.dot(n)
        reconstructed=np.array([sum(Dcoeff[pairs.index((min(i,j),max(i,j)))]*(1. if i==j else 1./np.sqrt(2.))*n[j] for j in range(dim)) for i in range(dim)])
        maxtraction=max(maxtraction,float(np.max(abs(direct-reconstructed))))
    assert max(maxroot,maxmetric,maxtraction)<5.e-13
    report[str(dim)+'d']={'spectral_square_root_defect':maxroot,'Mandel_inner_product_defect':maxmetric,'traction_component_defect':maxtraction}
embedding=0.;nonzero33=0.
for k in range(1000):
    E=rng.normal(size=(2,2));E=(E+E.T)/2.;E3=np.zeros((3,3));E3[:2,:2]=E
    D2=np.sqrt(2.)*E+(np.sqrt(4.)-np.sqrt(2.))/2.*np.trace(E)*np.eye(2)
    D3=np.sqrt(2.)*E3+(np.sqrt(5.)-np.sqrt(2.))/3.*np.trace(E3)*np.eye(3)
    embedding=max(embedding,float(abs(np.sum(D2**2)-np.sum(D3**2))))
    nonzero33=max(nonzero33,float(abs(D3[2,2])))
assert embedding<5.e-13 and nonzero33>.1
report['plane_strain']={'energy_embedding_defect':embedding,'largest_auxiliary_33_component':nonzero33,'trials':1000}
dest=Path(__file__).resolve().parents[1]/'results/dg_verified/tensor_checks.json'
dest.write_text(json.dumps(report,indent=2),encoding='utf-8')
print(json.dumps(report,indent=2))
