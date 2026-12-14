"""Simplex geometry, exact affine mass matrices, and sparse assembly."""
from itertools import permutations
from math import factorial
import numpy as np
from scipy.sparse import csr_matrix


def geometry(points, cells):
    x = points[cells]
    edges = x[:, 1:] - x[:, :1]
    volume = abs(np.linalg.det(edges)) / factorial(points.shape[1])
    grad = np.linalg.inv(edges).transpose(0, 2, 1)
    return volume, np.concatenate((-grad.sum(axis=1, keepdims=True), grad), axis=1)


def mass(n):
    return (np.eye(n) + 1.) / (n * (n+1))


def quadrature(dim=2, high=False):
    """Symmetric simplex rules, normalized to unit total weight."""
    if dim == 3:
        orbits = [([.09273525031089123]*3+[.7217942490673263], .07349304311636195),
                  ([.3108859192633006]*3+[.06734224221009817], .11268792571801585),
                  ([.45449629587435035]*2+[.04550370412564965]*2, .04254602077708147)]
    elif high:
        orbits = [([.0451890097844]*2+[.9096219804312], .0519871420646/2),
                  ([.7475124727339,.0304243617288,.2220631655373], .0707034101784/2),
                  ([.1369912012649,.2182900709714,.6447187277637], .0909390760952/2),
                  ([.4815198347833]*2+[.0369603304334], .1032344051380/2),
                  ([.4036039798179]*2+[.1927920403641], .1881601469167/2)]
    else:
        orbits = [([1/3]*3, .225),
                  ([.470142064105115]*2+[.059715871789770], .132394152788506),
                  ([.101286507323456]*2+[.797426985353088], .125939180544827)]
    points, weights = [], []
    for nodes, weight in orbits:
        for perm in sorted(set(permutations(nodes))):
            points.append(perm)
            weights.append(weight)
    return np.array(points), np.array(weights)


class Assembly:
    """Cache the mapping from local stiffness entries to CSR data."""
    def __init__(self, dofs, size):
        key = dofs.astype(np.int64)[:, :, None] * size + dofs[:, None, :]
        flat, idx = np.unique(key.ravel(), return_inverse=True)
        self.idx = idx.ravel().astype(np.int32)
        self.cols = (flat % size).astype(np.int32)
        self.ptr = np.searchsorted(flat, np.arange(size+1, dtype=np.int64)*size).astype(np.int32)
        self.size = size

    def __call__(self, values):
        values = np.bincount(self.idx, np.ravel(values))
        return csr_matrix((values, self.cols, self.ptr), shape=(self.size, self.size))
