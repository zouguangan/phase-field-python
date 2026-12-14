"""Match the reflected circle triangulation to the mixed-mode mesh."""
import numpy as np
from vtkmodules.util.numpy_support import vtk_to_numpy

def mesh_reflection_permutation(lower,upper):
    lo=vtk_to_numpy(lower.GetPoints().GetData()).astype(float)[:,:2]
    hi=vtk_to_numpy(upper.GetPoints().GetData()).astype(float)[:,:2].copy();hi[:,1]=1.-hi[:,1]
    assert len(lo)==len(hi)
    distances=((lo[:,None,:]-hi[None,:,:])**2).sum(axis=2)
    permutation=distances.argmin(axis=1)
    assert len(np.unique(permutation))==len(lo) and np.sqrt(distances.min(axis=1)).max()<1.e-6
    def cells(grid,mapping=None):
        ids=vtk_to_numpy(grid.GetCells().GetConnectivityArray()).reshape(-1,3)
        if mapping is not None:ids=mapping[ids]
        ids=np.sort(ids,axis=1)
        region=vtk_to_numpy(grid.GetCellData().GetArray('inclusion_region')).astype(int)
        return sorted(tuple(row)+ (int(tag),) for row,tag in zip(ids,region))
    assert cells(lower,permutation)==cells(upper)
    return permutation
