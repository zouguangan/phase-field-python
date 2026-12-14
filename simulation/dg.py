"""Affine SIPG with a Mandel tensor, midpoint starter and BDF2."""
import csv
from pathlib import Path
import numpy as np
from scipy import sparse as sp
from scipy.sparse.linalg import spsolve, splu
from fem import geometry, mass, quadrature

ROOT = Path(__file__).resolve().parents[1]
ETA, KAPPA, BETA = .01, .0032, .125
PEN_U, PEN_P = 80., 40.
TIME_GRAD = np.array([[.04,.01],[.02,-.03]])


def grid(n,d):
    axes = np.indices((n+1,)*d)[::-1].reshape(d,-1).T/n
    start = np.arange(len(axes)).reshape((n+1,)*d)[(slice(None,-1),)*d].ravel()
    y,z = n+1,(n+1)**2
    if d == 2:
        pattern = [[0,1,1+y],[0,1+y,y]]
    else:
        pattern = [[z,0,y+z,1+y+z],[0,z,1+z,1+y+z],[1,0,1+z,1+y+z],
                   [0,1,y+1,1+y+z],[y,0,y+1,1+y+z],[0,y,y+z,1+y+z]]
    return axes,(start[:,None,None]+pattern).reshape(-1,d+1)


def blocks(a):
    """Sparse block diagonal matrix with one rectangular block per simplex or face."""
    count,r,c = a.shape
    row = np.arange(count*r).reshape(count,r,1)
    col = np.arange(count*c).reshape(count,1,c)
    i,j,k = np.nonzero(a)
    return sp.csr_matrix((a[i,j,k],(row[i,j,0],col[i,0,k])),shape=(count*r,count*c))


def repeat(A,d):
    return sp.kron(A,sp.eye(d),format='csr')


def tensor_basis(d):
    # D is the positive square root of C in an orthonormal Mandel basis.
    identity = np.eye(d)
    basis = [np.outer(e,e) for e in identity]
    for i in range(d):
        for j in range(i+1,d):
            a = np.outer(identity[i],identity[j])
            basis.append((a+a.T)/np.sqrt(2))
    basis = np.array(basis)
    b = (np.sqrt(2+d)-np.sqrt(2))/d
    return np.sqrt(2)*basis + b*np.trace(basis,axis1=1,axis2=2)[:,None,None]*identity


def triple(n):
    """Normalized third barycentric moment, including all repeated-index cases."""
    i,j,k = np.indices((n,n,n))
    return (1.+(i==j)+(j==k)+(k==i)+2.*((i==j)&(j==k)))/(n*(n+1)*(n+2))


class DG:
    def __init__(self,n,d):
        self.n,self.d = n,d
        pts,c = grid(n,d)
        self.cells = c
        self.X = pts[c]
        self.vol,g = geometry(pts,c)
        self.count,self.r = ne,r = c.shape
        self.ns = ns = ne*r
        self.nu = ns*d
        self.D = D = tensor_basis(d)
        self.m = m = len(D)
        self.shrink = .99 if d==2 else .9999
        self.grad = g
        self.S = blocks(np.einsum('kij,eaj->ekai',D,g).reshape(ne,m,r*d))
        grad = blocks(g.transpose(0,2,1))
        self.mass = blocks(self.vol[:,None,None]*mass(r))
        self.M = sp.block_diag([repeat(self.mass,d),self.mass],format='csr')
        self.Mq = repeat(self.mass,m)
        self.invQ = repeat(blocks(np.linalg.inv(mass(r))[None,:,:]/self.vol[:,None,None]),m)
        # Each side is oriented by its own outward normal. Interior contributions
        # carry weight 1/2 and the trace indices are paired by global vertex.
        local = np.array([np.delete(np.arange(r),i) for i in range(r)])
        nodes = c[:,local].reshape(-1,d)
        order = nodes.argsort(axis=1)
        faces = np.take_along_axis(nodes,order,axis=1)
        trace = np.take_along_axis(np.arange(ns).reshape(ne,r)[:,local].reshape(-1,d),order,axis=1)
        _,ids,num = np.unique(faces,axis=0,return_inverse=True,return_counts=True)
        ids = ids.ravel()
        nf = len(ids)
        side = np.arange(nf)
        other = np.bincount(ids,weights=side).astype(int)[ids]-side
        internal = num[ids]==2
        self.internal = internal
        self.trace = trace
        self.other = other
        self.elem = e = side//r
        normal = -g.reshape(-1,d)
        norm = np.linalg.norm(normal,axis=1)
        normal = normal/norm[:,None]
        area = d*self.vol[e]*norm
        h = area**(1/(d-1))
        self.weight = w = area/num[ids]
        self.jump_weight = w/h
        self.normal = normal
        row = np.arange(nf*d).reshape(nf,d)
        pick = sp.csr_matrix((np.ones(nf*d),(row.ravel(),trace.ravel())),shape=(nf*d,ns))
        opposite = sp.csr_matrix((np.ones(internal.sum()*d),
                    (row[internal].ravel(),trace[other[internal]].ravel())),shape=pick.shape)
        self.jump = J = pick-opposite
        self.J = repeat(J,d)
        self.T = blocks(np.repeat(np.einsum('kij,fj->fik',D,normal),d,axis=0)) @ repeat(pick,m)
        # Piecewise constant tractions and normal derivatives.
        U = sp.csr_matrix((np.ones(nf*d),(row.ravel(),np.repeat(e,d))),shape=(nf*d,ne))
        Tu = blocks(np.repeat(np.einsum('kij,fj->fik',D,normal),d,axis=0)) @ repeat(U,m) @ self.S
        Tp = blocks(np.repeat(normal,d,axis=0)[:,None,:]) @ repeat(U,d) @ grad
        W = lambda weights: blocks(weights[:,None,None]*mass(d))
        self.Ju = self.J.T @ repeat(W(w/h),d) @ self.J
        self.Jp = J.T @ W(w*internal/h) @ J
        self.flux = self.J.T @ repeat(W(w),d) @ Tu
        flux_p = J.T @ W(w*internal) @ Tp
        ku = self.S.T @ sp.diags(np.repeat(self.vol,m)) @ self.S
        kp = grad.T @ sp.diags(np.repeat(self.vol,d)) @ grad
        au = ku-self.flux-self.flux.T+PEN_U*self.Ju
        ap = kp-flux_p-flux_p.T+PEN_P*self.Jp
        self.K = sp.block_diag([ETA*au,KAPPA*ap+BETA*self.mass],format='csr')
        self.unit = np.r_[np.zeros(self.nu),np.ones(ns)]
        self.source = BETA*(self.M@self.unit)

    def coupling(self,x):
        """Return volume and face matrices acting on physical field rates."""
        d,m,r = self.d,self.m,self.r
        u,p = x[:self.nu],x[self.nu:]
        strain = (self.S@u).reshape(-1,m)
        weighted = blocks((self.mass@p).reshape(-1,r,1))
        bu = repeat(weighted,m) @ self.S
        bp = blocks(np.repeat(strain,r,axis=0)[:,:,None]) @ self.mass
        weighted_face = self.weight[:,None,None]*np.einsum('ijk,fk->fij',triple(d),p[self.trace])
        face = -self.T.T @ repeat(blocks(weighted_face),d) @ self.J
        return bu,bp,face

    def initial(self,kind):
        X,d = self.X,self.d
        amp = np.array([.08,.04,.02])[:d]
        if kind == 'energy':
            s,c = np.sin(np.pi*X),np.cos(np.pi*X)
            f = np.prod(s**3,axis=2)
            df = np.empty_like(X)
            H = np.empty(X.shape+(d,))
            for i in range(d):
                rest = np.prod(np.delete(s,i,axis=2)**3,axis=2)
                df[:,:,i] = 3*np.pi*s[:,:,i]**2*c[:,:,i]*rest
                H[:,:,i,i] = 3*np.pi**2*(2*s[:,:,i]*c[:,:,i]**2-s[:,:,i]**3)*rest
                for j in range(i):
                    a = np.prod(np.delete(s,[i,j],axis=2)**3,axis=2)
                    H[:,:,i,j] = H[:,:,j,i] = 9*np.pi**2*np.prod((s**2*c)[:,:,[i,j]],axis=2)*a
            u = (f[:,:,None]*amp).ravel()
            x = np.r_[u,np.ones(self.ns)]
            q = np.repeat((self.S@u).reshape(-1,self.m),d+1,axis=0).ravel()
            ut = (1+ETA)*(np.trace(H,axis1=2,axis2=3)[:,:,None]*amp+2*(H@amp))
            pt = -np.sum(np.einsum('kij,i,abj->abk',self.D,amp,df)**2,axis=2)
            return x,q,np.r_[ut.ravel(),pt.ravel()]
        b,w = quadrature(high=True)
        val,_,_ = self.exact(b@X,0.,kind)
        projection = np.linalg.inv(mass(3)) @ ((b.T*w)@val)
        u,p = projection[:,:,:2].ravel(),projection[:,:,2].ravel()
        q = projection[:,:,3:].ravel()
        rate = np.r_[-u,np.full(self.ns,-.05)] if kind=='time' else np.zeros(self.nu+self.ns)
        return np.r_[u,p],q,rate

    def exact(self,pts,t,kind):
        x,y = pts[:,:,0],pts[:,:,1]
        if kind == 'time':
            a = np.exp(-t)
            u = a*(pts@TIME_GRAD.T)
            p = np.full_like(x,.8+.05*a)
            gu = np.broadcast_to(a*TIME_GRAD,x.shape+(2,2))
            gp = np.zeros_like(pts)
            fu = -u
            fp = -.05*a+BETA*(p-1)+.006*a*a*p
        else:
            pi = np.pi
            sx,sy = np.sin(pi*x),np.sin(pi*y)
            cx,cy = np.cos(pi*x),np.cos(pi*y)
            s = sx*sy
            amp = np.array([.04,.02])
            u = s[:,:,None]*amp
            p = .8+.1*cx*cy
            gp = -.1*pi*np.stack([sx*cy,cx*sy],axis=2)
            gu = np.einsum('i,abj->abij',amp,pi*np.stack([cx*sy,sx*cy],axis=2))
            stress = gu+gu.swapaxes(2,3)+np.trace(gu,axis1=2,axis2=3)[:,:,None,None]*np.eye(2)
            div = pi**2*(-4*u+2*(cx*cy)[:,:,None]*amp[::-1])
            fu = -(ETA+p**2)[:,:,None]*div-2*p[:,:,None]*np.einsum('abij,abj->abi',stress,gp)
            fp = (2*KAPPA*pi**2+BETA)*(p-.8)-.2*BETA+p*np.sum(stress*gu,axis=(2,3))
        q = p[:,:,None]*np.einsum('kij,abij->abk',self.D,gu)
        return np.concatenate([u,p[:,:,None],q],axis=2), (gu,gp), np.dstack([fu,fp])

    def loads(self,step,dt,kind,face):
        if kind=='energy':
            return self.source,0.
        b,w = quadrature()
        t = (.5 if step==1 else step)*dt
        _,_,f = self.exact(b@self.X,t,kind)
        local = self.vol[:,None,None]*((b.T*w)@f)
        rhs = self.source+np.r_[local[:,:,:2].ravel(),local[:,:,2].ravel()]
        boundary = 0.
        if kind=='time':
            g = (self.X@TIME_GRAD.T).ravel()
            now,old,older = np.exp(-dt*np.array([step,step-1,step-2]))
            value = .5*(now+old) if step==1 else now
            velocity = ((now-old) if step==1 else 1.5*now-2*old+.5*older)/dt
            rhs[:self.nu] += ETA*value*(PEN_U*(self.Ju@g)-self.flux.T@g)
            boundary = -velocity*(face@g)
        return rhs,boundary

    def jump_norms(self,u,p):
        ju = (self.J@u).reshape(-1,self.d,self.d)
        jp = (self.jump@p).reshape(-1,self.d)
        W = mass(self.d)
        return (np.einsum('f,fij,ik,fkj->',self.jump_weight,ju,W,ju),
                np.einsum('f,fi,ij,fj->',self.jump_weight*self.internal,jp,W,jp))

    def energy(self,x,q,shift=True):
        v = x-self.unit if shift else x
        return .5*(v@(self.K@v)+q@(self.Mq@q))

    def march(self,folder,kind,steps,dt,lifting=True):
        x,q,rate = self.initial(kind)
        xm,qm = x,q
        E = G = self.energy(x,q)
        with (folder/'diagnostics.csv').open('w',newline='') as stream:
            out = csv.writer(stream)
            out.writerow('step,time,E_modified,E_G,dissipation,remainder,balance_residual,jump_u,jump_phi,phi_min,phi_max'.split(','))
            for k in range(steps+1):
                diss = rem = residual = 0.
                if k:
                    theta = .5 if k==1 else 1.
                    alpha = (1. if k==1 else 1.5)/dt
                    hx = (-x if k==1 else -2*x+.5*xm)/dt
                    hq = (-q if k==1 else -2*q+.5*qm)/dt
                    star = x+.5*dt*rate if k==1 else 2*x-xm
                    bu,bp,face = self.coupling(star)
                    B = sp.hstack([bu+face,bp],format='csr')
                    C = B if lifting else sp.hstack([bu,bp],format='csr')
                    f,bc = self.loads(k,dt,kind,face)
                    # Exact local elimination of the tensor mass block.
                    L = self.invQ@C
                    offset = (self.invQ@(C@hx+bc)-hq)/alpha
                    rhs = f-self.M@hx-(1-theta)*(self.K@x)-B.T@(theta*offset+(1-theta)*q)
                    A = alpha*self.M+theta*(self.K+B.T@L)
                    if lifting:
                        # The exact transpose makes the Schur complement SPD.
                        # Symmetric ordering with diagonal pivots limits fill.
                        xn = splu(A.tocsc(),permc_spec='MMD_AT_PLUS_A',
                                  diag_pivot_thresh=0.,options={'SymmetricMode':True}).solve(rhs)
                    else:
                        xn = spsolve(A.tocsc(),rhs,permc_spec='MMD_AT_PLUS_A')
                    if not np.isfinite(xn).all():
                        raise ArithmeticError('Nonfinite DG solution')
                    qn = L@xn+offset
                    v = alpha*xn+hx
                    diss = dt*(v@(self.M@v))
                    En = self.energy(xn,qn)
                    Gn = .5*(En+self.energy(2*xn-x,2*qn-q))
                    if k==1:
                        residual = En-E+diss
                    else:
                        rem = .5*self.energy(xn-2*x+xm,qn-2*q+qm,False)
                        residual = Gn-G+diss+rem
                    xm,qm,x,q,E,G = x,q,xn,qn,En,Gn
                u,p = x[:self.nu],x[self.nu:]
                ph = self.sample(p.reshape(-1,self.r,1))
                out.writerow([k,k*dt,E,G,diss,rem,residual,*self.jump_norms(u,p),ph.min(),ph.max()])
        self.save(folder,x,q,steps,dt,lifting)
        if kind!='energy':
            self.errors(folder,x,q,steps,dt,kind)

    def sample(self,v):
        return self.shrink*v+(1-self.shrink)*v.mean(axis=1,keepdims=True)

    def fields(self,x,q):
        return np.concatenate([x[:self.nu].reshape(-1,self.r,self.d),
                               x[self.nu:].reshape(-1,self.r,1),q.reshape(-1,self.r,self.m)],axis=2)

    def save(self,folder,x,q,steps,dt,lifting):
        data = self.sample(self.fields(x,q))
        coords = self.sample(self.X)
        if self.d==2:
            coords = np.pad(coords,((0,0),(0,0),(0,1)))
        names = ['x','y','z']+list('uvw'[:self.d])+['phi']+['q%d'%j for j in range(self.m)]
        rows = np.concatenate([coords,data],axis=2).reshape(self.ns,-1)
        np.savetxt(folder/'final_coefficients.csv',rows,delimiter=',',header=','.join(names),comments='',fmt='%.17g')
        params = dict(method='IEQ-SIPG-BDF2',dimension=self.d,N=self.n,elements=self.count,
                      scalar_dofs=self.ns,total_dofs=len(x)+len(q),steps=steps,dt=dt,
                      sigma_u=PEN_U,sigma_phi=PEN_P,lifting=int(lifting))
        (folder/'parameters.txt').write_text(''.join(f'{k}={v}\n' for k,v in params.items()))

    def errors(self,folder,x,q,steps,dt,kind):
        b,w = quadrature(high=True)
        exact,(gu,gp),_ = self.exact(b@self.X,steps*dt,kind)
        data = self.fields(x,q)
        diff = b@data-exact
        err = np.sqrt(np.einsum('e,k,ekj->j',self.vol,w,diff**2))
        eu,ep,eq = np.linalg.norm(err[:2]),err[2],np.linalg.norm(err[3:])
        u,p = x[:self.nu],x[self.nu:]
        strain = (self.S@u).reshape(-1,1,self.m)-np.einsum('kij,abij->abk',self.D,gu)
        phase = np.einsum('ei,eij->ej',p.reshape(-1,3),self.grad)[:,None,:]-gp
        # The original auxiliary u_DG column includes the full boundary trace.
        # For nonzero boundary data only the L2 errors enter the time study.
        ju,jp = self.jump_norms(u,p)
        du = np.sqrt(eu**2+np.einsum('e,k,ekj->',self.vol,w,strain**2)+ju)
        dp = np.sqrt(ep**2+np.einsum('e,k,ekj->',self.vol,w,phase**2)+jp)
        with (folder/'errors.csv').open('w',newline='') as f:
            out = csv.writer(f)
            out.writerow('N,h,dt,steps,T,u_L2,phi_L2,q_L2,u_DG,phi_DG,ux_L2,uy_L2,q11_L2,q22_L2,q12_mandel_L2'.split(','))
            out.writerow([self.n,1/self.n,dt,steps,steps*dt,eu,ep,eq,du,dp,*err[:2],*err[3:]])
        print(kind,self.n,steps,'L2',eu,ep,eq,flush=True)
