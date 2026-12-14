"""Compute consistent weak grip resultants from exported P1 fields.
This avoids integrating extrapolated P0 boundary stress, which is not a
consistent finite-element reaction on an unstructured 3D mesh.
"""
from pathlib import Path
import argparse,csv,math
import numpy as np
from vtkmodules.vtkIOXML import vtkXMLUnstructuredGridReader
from vtkmodules.util.numpy_support import vtk_to_numpy
def read(fn):
 r=vtkXMLUnstructuredGridReader();r.SetFileName(str(fn));r.Update();return r.GetOutput()
def prepare(g):
 xyz=vtk_to_numpy(g.GetPoints().GetData()).astype(float)
 dim=3 if any(g.GetCellType(i)==10 for i in range(g.GetNumberOfCells())) else 2
 kind=10 if dim==3 else 5
 cells=[]
 for i in range(g.GetNumberOfCells()):
  if g.GetCellType(i)!=kind:continue
  c=g.GetCell(i);ids=[c.GetPointId(j) for j in range(dim+1)]
  if any(abs(xyz[j,1]-1.)<1.e-6 for j in ids):cells.append(ids)
 cells=np.array(cells);x=xyz[cells,:dim];D=x[:,1:,:]-x[:,0:1,:]
 inv=np.linalg.inv(D);grad=np.zeros((len(cells),dim+1,dim));grad[:,1:,:]=inv.transpose(0,2,1);grad[:,0,:]=-grad[:,1:,:].sum(axis=1)
 vol=abs(np.linalg.det(D))/math.factorial(dim)
 mask=(abs(xyz[cells,1]-1.)<1.e-6).astype(float)
 gp=np.einsum('ni,nij->nj',mask,grad)
 return cells,grad,vol,gp,dim
def force(g,geometry):
 ids,grad,vol,gp,dim=geometry
 u=vtk_to_numpy(g.GetPointData().GetArray('displacement')).astype(float)[:,:dim]
 d=vtk_to_numpy(g.GetPointData().GetArray('damage_raw')).astype(float)
 gu=np.einsum('nik,nij->nkj',u[ids],grad)
 eps=.5*(gu+gu.transpose(0,2,1));tr=eps.trace(axis1=1,axis2=2)
 stress=2.*eps+tr[:,None,None]*np.eye(dim)[None,:,:]
 phi=1.-d[ids];n=dim+1
 gavg=(np.sum(phi*phi,axis=1)+np.sum(phi,axis=1)**2)/(n*(n+1))+1.e-7
 f=np.sum(np.einsum('nij,nj->ni',stress,gp)*(vol*gavg)[:,None],axis=0)
 return f

def load_force(g,geometry,mode,spanamp=0.,thickness=.12):
 """Force conjugate to q, including nodal weights of a nonuniform grip."""
 ids,grad,vol,gp,dim=geometry
 u=vtk_to_numpy(g.GetPointData().GetArray('displacement')).astype(float)[:,:dim]
 d=vtk_to_numpy(g.GetPointData().GetArray('damage_raw')).astype(float)
 gu=np.einsum('nik,nij->nkj',u[ids],grad);eps=.5*(gu+gu.transpose(0,2,1))
 stress=2.*eps+eps.trace(axis1=1,axis2=2)[:,None,None]*np.eye(dim)[None,:,:]
 phi=1.-d[ids];n=dim+1
 gavg=(np.sum(phi*phi,axis=1)+np.sum(phi,axis=1)**2)/(n*(n+1))+1.e-7
 if mode==0:integrand=np.einsum('nj,nj->n',stress[:,1,:],gp)
 else:
  xyz=vtk_to_numpy(g.GetPoints().GetData()).astype(float)
  mask=(abs(xyz[ids,1]-1.)<1.e-6).astype(float)
  weights=.8*mask*(1.+spanamp*(2.*xyz[ids,2]/thickness-1.)) if dim==3 else .8*mask
  gx=np.einsum('ni,nij->nj',weights,grad)
  integrand=np.einsum('nj,nj->n',stress[:,0,:],gx)+.55*np.einsum('nj,nj->n',stress[:,1,:],gp)
 return float(np.sum(vol*gavg*integrand))
def verify(folder,include_work=False):
 with (folder/'diagnostics.csv').open() as f:rows={int(r['step']):r for r in csv.DictReader(f)}
 files=sorted(folder.glob('step_*.vtu'),key=lambda p:int(p.stem.split('_')[1]));data=[];geometry=None
 if include_work:
  params=dict(line.split('=',1) for line in (folder/'parameters.txt').read_text().splitlines() if '=' in line)
  mode=int(params['mode']);spanamp=float(params.get('spanamp',0.));thickness=float(params.get('thickness',.12))
 for fn in files:
  step=int(fn.stem.split('_')[1])
  if step not in rows:continue
  g=read(fn)
  if geometry is None:geometry=prepare(g)
  f=force(g,geometry);r=rows[step]
  if 'opening' in folder.name:f[0]=0.
  data.append({'step':step,'time':float(r['time']),'load':float(r['load']),
   'weak_Rx':f[0],'weak_Ry':f[1],'weak_resultant':float(np.linalg.norm(f[:2]))})
  if include_work:data[-1]['load_reaction']=load_force(g,geometry,mode,spanamp,thickness)
 with (folder/'reactions_verified.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
 peak=max(r['weak_resultant'] for r in data)
 print(folder.name,'weak final/peak=',data[-1]['weak_resultant']/peak,'F final=',data[-1]['weak_Rx'],data[-1]['weak_Ry'])
 return data
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('folders',nargs='+');args=p.parse_args()
 for f in args.folders:verify(Path(f))
