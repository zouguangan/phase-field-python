"""Irreversible AT2 fracture with continuous P1 displacement and damage."""
import base64
import csv
import hashlib
import json
from pathlib import Path
from time import perf_counter
import numpy as np
from scipy.sparse.linalg import spsolve, factorized
from fem import geometry, mass, quadrature, Assembly

ROOT = Path(__file__).resolve().parents[1]
GC, NU, ETA = .002, .001, 1.e-7
BASE = ('2d_opening', '2d_mixed', '3d_opening', '3d_mixed')
INCLUSIONS = ('2d_control', '2d_circle', '2d_circle_lower_opening',
              '3d_control', '3d_sphere', '3d_sphere_opening')
COLUMNS = ('step,time,load,reaction_x,reaction_y,E_elastic,E_fracture,viscous_increment,'
           'alt_iterations,phase_kkt,stagger_error,healing_violation,bound_violation,'
           'crack_front_x,broken_area,smoothing_relative_L2,dt,max_damage_increment')


def write_vtu(path, points, cells, point_data, cell_data):
    """Write uncompressed binary VTK XML without needing a graphics installation."""
    def array(name, values, typ='Float64'):
        dtype = {'Float64': '<f8', 'Int32': '<i4', 'UInt8': 'u1'}[typ]
        a = np.ascontiguousarray(values, dtype=dtype)
        block = base64.b64encode(a.nbytes.to_bytes(4, 'little') + a.tobytes()).decode('ascii')
        return (f'<DataArray Name="{name}" type="{typ}" format="binary" '
                f'NumberOfComponents="{a.shape[1] if a.ndim == 2 else 1}">{block}</DataArray>\n')
    count, n = cells.shape
    with path.open('w', encoding='ascii') as out:
        out.write('<?xml version="1.0"?>\n<VTKFile type="UnstructuredGrid" version="0.1" '
                  'byte_order="LittleEndian"><UnstructuredGrid>\n')
        out.write(f'<Piece NumberOfPoints="{len(points)}" NumberOfCells="{count}">\n')
        for section, fields in [('PointData',point_data), ('CellData',cell_data)]:
            out.write(f'<{section}>\n')
            for key, data in fields.items():
                out.write(array(key, data))
            out.write(f'</{section}>\n')
        out.write('<Points>'+array('Points',points)+'</Points>\n<Cells>\n')
        out.write(array('connectivity',cells.ravel(),'Int32'))
        out.write(array('offsets',np.arange(1,count+1)*n,'Int32'))
        out.write(array('types',np.full(count,5 if n == 3 else 10),'UInt8'))
        out.write('</Cells></Piece></UnstructuredGrid></VTKFile>\n')


def active_set(A, b, x, lower, upper, limit=70):
    """Primal-dual active set iteration for a nodal box constraint."""
    diagonal = A.diagonal()
    for _ in range(limit):
        trial = x - (A @ x - b)/diagonal
        if np.max(abs(x - np.clip(trial,lower,upper))) < 1.e-10:
            return np.clip(x,lower,upper)
        free = (trial > lower) & (trial < upper)
        x = np.where(trial >= upper, upper, lower)
        x[free] = 0.
        if free.any():
            x[free] = spsolve(A[free][:,free], (b-A@x)[free], permc_spec='MMD_AT_PLUS_A')
    raise RuntimeError('Active set failed to converge')


class Specimen:
    def __init__(self, name):
        self.dim = d = int(name[0])
        self.opening = name.endswith('opening')
        self.study = name in INCLUSIONS
        self.protected = self.study and not name.endswith('control')
        self.ell = .09 if self.study else .035
        self.tip = .2 if self.study else .35
        self.tol = 5.e-5 if self.study else 2.e-5
        self.steps = 25 if self.study else 50
        self.umax = .14 if self.study else (.10 if self.opening else .12)
        mesh_name = name
        if self.study:
            mesh_name = '3d_sphere' if d == 3 else ('2d_circle_lower' if self.opening else '2d_circle')
        self.mesh = ROOT / 'meshes' / (mesh_name+'.npz')
        with np.load(self.mesh) as mesh:
            self.points = X = mesh['points']
            self.cells = c = mesh['cells']
            self.region = mesh['region'] == 2
            labels, facets = mesh['labels'], mesh['facets']
        self.factor = 1. + 19.*self.protected*self.region
        self.vol, self.grad = vol, g = geometry(X,c)
        nv, n = len(X), d+1
        self.scalar = Assembly(c,nv)
        self.dofs = (c[:,:,None]*d+np.arange(d)).reshape(len(c),-1)
        self.vector = Assembly(self.dofs,nv*d)
        self.local_mass = vol[:,None,None]*mass(n)
        self.M = self.scalar(self.local_mass)
        dot = g @ g.transpose(0,2,1)
        self.L = self.scalar(vol[:,None,None]*dot)
        self.phase_base = 2*GC*self.ell*self.L + GC/(2*self.ell)*self.M
        # C eps = 2 eps + tr(eps) I, including the plane-strain case.
        elastic = (np.einsum('eij,ab->eiajb',dot,np.eye(d))
                   + np.einsum('eia,ejb->eiajb',g,g)
                   + np.einsum('eib,eja->eiajb',g,g))
        self.K = elastic.reshape(len(c),n*d,n*d) * (vol*self.factor)[:,None,None]
        self.filter = factorized((self.M + (.15/(96 if d==2 else 48))**2*self.L).tocsc())
        self.bary, self.weights = quadrature(d)
        def nodes(tag):
            return np.unique(facets[labels==tag])
        self.top, bottom, left, seed = nodes(3), nodes(1), nodes(4), nodes(9)
        fixed = np.zeros((nv,d),bool)
        lift = np.zeros((nv,d))
        if self.opening:
            fixed[left,0] = True
            fixed[bottom,1] = fixed[self.top,1] = True
            lift[self.top,1] = 1.
        else:
            fixed[bottom,:2] = fixed[self.top,:2] = True
            lift[self.top,:2] = [.8,.55]
        if d==3:
            for nodeset in (bottom,self.top,nodes(5),nodes(6)):
                fixed[nodeset,2] = True
        self.free, self.lift = ~fixed.ravel(), lift.ravel()
        x,y = X[:,:2].T
        self.upper = ((y>=.06)&(y<=.94)).astype(float)
        if self.protected:
            self.upper[c[self.region].ravel()] = 0.
        dist = np.hypot(np.maximum(x-self.tip,0),np.maximum(abs(y-.5)-self.ell/6,0))
        self.initial = np.exp(-dist/(2*self.ell))*self.upper
        self.initial[seed] = 1.
        if self.study:
            lower = np.zeros(nv)
            lower[seed] = 1.
            self.initial = active_set(self.phase_base,np.zeros(nv),self.initial,lower,self.upper,100)

    def mechanics(self, a, load):
        phi = 1-a[self.cells]
        n = self.dim+1
        self.degradation = (np.sum(phi**2,axis=1)+phi.sum(axis=1)**2)/(n*(n+1))+ETA
        A = self.vector(self.K*self.degradation[:,None,None])
        u = self.lift*load
        j = self.free
        if load:
            u[j] = spsolve(A[j][:,j], -(A @ u)[j], permc_spec='MMD_AT_PLUS_A')
        if not np.isfinite(u).all():
            raise ArithmeticError('Invalid displacement')
        self.reaction = (A@u).reshape(-1,self.dim)[self.top,:2].sum(axis=0)
        if self.opening:
            self.reaction[0] = 0.
        v = u.reshape(-1,self.dim)
        gu = v[self.cells].transpose(0,2,1) @ self.grad
        eps = .5*(gu + gu.transpose(0,2,1))
        self.trace = np.trace(eps,axis1=1,axis2=2)
        self.stress = (2*eps + self.trace[:,None,None]*np.eye(self.dim))*self.factor[:,None,None]
        self.S = np.sum(eps*self.stress,axis=(1,2))
        return v

    def phase(self, previous, dt):
        elastic_mass = self.scalar(self.local_mass*self.S[:,None,None])
        A = self.phase_base + elastic_mass + NU/dt*self.M
        b = elastic_mass @ np.ones(len(previous)) + NU/dt*(self.M@previous)
        return A,b

    def advance(self, previous, old_u, load, dt):
        a, u = previous, old_u
        for k in range(1,161):
            v = self.mechanics(a,load)
            A,b = self.phase(previous,dt)
            updated = active_set(A,b,a,previous,self.upper)
            change = np.max(abs(updated-a))
            du = v-u
            norm = np.sqrt(np.sum(du*(self.M@du))) / max(load,1.e-10)
            a,u = updated,v
            if max(change,norm) < self.tol:
                u = self.mechanics(a,load)
                A,b = self.phase(previous,dt)
                trial = a-(A@a-b)/A.diagonal()
                kkt = np.max(abs(a-np.clip(trial,previous,self.upper)))
                if kkt >= 2.e-4:
                    raise ArithmeticError(f'Phase constraint residual {kkt}')
                return a,u,k,kkt,change
        return None

    def export(self, path, a, u, prev, dt):
        delta = a-prev
        cell_energy = .5*self.degradation*self.S
        elastic = self.vol@cell_energy
        fracture = .5*a@(self.phase_base@a)
        viscous = NU/(2*dt)*delta@(self.M@delta)
        smooth = self.filter(self.M@a)
        diff = smooth-a
        rel = np.sqrt((diff@(self.M@diff))/(a@(self.M@a)))
        front = max(self.tip,self.points[a>.9,0].max())
        broken = self.vol @ ((a[self.cells]@self.bary.T > .9)@self.weights)
        d = self.dim
        stress = np.zeros((len(self.cells),3,3))
        stress[:,:d,:d] = self.stress
        if d==2:
            stress[:,2,2] = self.factor*self.trace
        dev = stress-np.trace(stress,axis1=1,axis2=2)[:,None,None]*np.eye(3)/3
        center = (1-a[self.cells].mean(axis=1))**2+ETA
        cell_data = dict(von_Mises_cell=center*np.sqrt(1.5*np.sum(dev**2,axis=(1,2))),
                         elastic_energy_cell=.5*center*self.S)
        if self.study:
            cell_data.update(material_factor=self.factor,inclusion_region=self.region.astype(float))
        pad = ((0,0),(0,3-d))
        write_vtu(path,np.pad(self.points,pad),self.cells,
                  dict(phi=1-a,damage_raw=a,damage_smooth=smooth,displacement=np.pad(u,pad)),cell_data)
        return elastic,fracture,viscous,front,broken,rel

    def parameters(self):
        p = dict(method='CG-P1-AT2',mu=1,dimension=self.dim,mode=int(not self.opening),
                 vertices=len(self.points),elements=len(self.cells),ell=self.ell,Gc=GC,nu=NU,
                 eta=ETA,notch_tip=self.tip,notch_half=self.ell/6,umax=self.umax,steps=self.steps,
                 coupled_tolerance=self.tol,mesh_input=self.mesh.relative_to(ROOT).as_posix())
        p['lambda'] = 1
        if self.dim==3:
            p.update(thickness=1 if self.study else .12,spanamp=0,tilt=0,Nz=3 if not self.study else 0,
                     base_mesh=p['mesh_input'],span_w_zero=1)
        else:
            p.update(plane_strain=1)
        if self.study:
            p.update(obstacle_on=int(self.protected),contrast=20,radius=.15,cx=.6,cy=.5,cz=.5,
                     volume_qforder=3,initialization='constrained_unloaded_energy_minimum')
        return p


def run(name, smoke=False):
    start = perf_counter()
    model = Specimen(name)
    group = 'obstacle_fracture' if model.study else 'fracture_q3'
    folder = ROOT / 'results' / ('smoke' if smoke else group) / name
    folder.mkdir(parents=True, exist_ok=True)
    if smoke:
        model.steps, model.umax = (5 if model.study else 1), .0001
    for f in folder.glob('step_*.vtu'):
        if f.stem[5:].isdigit():
            f.unlink()
    params = model.parameters()
    (folder/'parameters.txt').write_text(''.join(f'{k}={v}\n' for k,v in params.items()))
    meta = {}
    for key,path in [('input_mesh',model.mesh), ('source',Path(__file__).resolve())]:
        meta[key] = path.relative_to(ROOT).as_posix()
        meta[key+'_sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
    a = model.initial
    u = model.mechanics(a,0.)
    dt = maximum = 1/model.steps
    t = 0.
    frames = []
    with (folder/'diagnostics.csv').open('w',newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(COLUMNS.split(','))
        for k in range(5000):
            prev = a
            if k==0:
                nalt,kkt,change = 1,0.,0.
            else:
                while True:
                    target = min(1.,t+dt)
                    if model.study:
                        target = min(target,.2*(np.floor((t+1.e-9)/.2)+1))
                    dt = target-t
                    result = model.advance(a,u,model.umax*target,dt)
                    if result is not None:
                        a,u,nalt,kkt,change = result
                        t = target
                        break
                    dt *= .5
                    if dt < maximum/2048:
                        raise RuntimeError(f'Load cutback failed at t={t}')
            filename = f'step_{k}.vtu'
            ee,ef,visc,front,broken,rel = model.export(folder/filename,a,u,prev,dt)
            jump = max(0.,np.max(a-prev))
            writer.writerow([k,t,t*model.umax,*model.reaction,ee,ef,visc,nalt,kkt,change,
                             max(0.,np.max(prev-a)),max(0.,-a.min(),a.max()-1),
                             front,broken,rel,dt,jump])
            stream.flush()
            frames.append(f'<DataSet timestep="{t}" group="" part="0" file="{filename}"/>')
            if k%5==0 or t>=1-1.e-12:
                print(f'{name} step={k} t={t:.6g} iterations={nalt} front={front:.6g}',flush=True)
            if t>=1-1.e-12:
                break
            if nalt<12 and jump<.08:
                dt = min(maximum,1.25*dt)
        else:
            raise RuntimeError('Too many increments')
    (folder/'solution.pvd').write_text('<VTKFile type="Collection" version="0.1"><Collection>\n'
                                       + '\n'.join(frames)+'\n</Collection></VTKFile>\n')
    meta.update(wall_seconds=perf_counter()-start,frames=len(frames))
    (folder/'run_metadata.json').write_text(json.dumps(meta,indent=2))
