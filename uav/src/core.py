"""Three-stage uncertain UAV translation benchmark and exact adaptive regulator.

Physical parameter truth is accepted ONLY by the plant RHS and offline audit.
The controller, energy monitor and QPs use estimates and certified bounds.
The benchmark is a reduced propulsion-response model, not a 6-DOF quadrotor.
"""
import numpy as np
from numba import njit

# State: p[0:3], v[3:6], propulsion a[6:9], eta[9:12],
# estimated d,c,b[12:21], applied reference g[21:24], monitor S[24].
STATE_NAMES = ([f'p_{j}' for j in 'xyz'] + [f'v_{j}' for j in 'xyz']
               + [f'a_{j}' for j in 'xyz'] + [f'eta_{j}' for j in 'xyz']
               + [f'dhat_{j}' for j in 'xyz'] + [f'chat_{j}' for j in 'xyz']
               + [f'bhat_{j}' for j in 'xyz'] + [f'g_{j}' for j in 'xyz'] + ['S'])


@njit(cache=True)
def regressor(v, eps):
    root = np.sqrt(v*v + eps*eps)
    psi = v*root
    dp = (2*v*v + eps*eps)/root
    Phi = np.zeros((3, 9))
    for j in range(3):
        Phi[j,j] = -v[j]
        Phi[j,3+j] = -psi[j]
        Phi[j,6+j] = 1.
    return Phi, psi, dp


@njit(cache=True)
def regulator(s, gains, lam, time_a, eps):
    mu,k1,k2,k3 = gains[:4]
    P=gains[4]
    p,v,a,eta,h,g = s[:3],s[3:6],s[6:9],s[9:12],s[12:21],s[21:24]
    e = p-g
    z0 = eta-e
    alpha1 = -k1*e+mu*P*z0
    z2 = v-alpha1
    Phi,psi,dp = regressor(v,eps)
    fhat = Phi@h
    Az = P*(-mu*mu+k2*mu)
    Ae = -mu*mu*P-1-k1*k2
    Av = -k1-k2
    alpha2 = -fhat+Az*z0+Ae*e+Av*v
    z3 = a-alpha2
    jacv = Av+h[:3]+h[3:6]*dp
    R3 = -jacv.reshape(3,1)*Phi
    tuning = Phi.T@z2+R3.T@z3
    hdot = lam*tuning
    Dalpha2 = Az*(-mu*z0-mu*e)+Ae*v+jacv*(a+fhat)
    u = a+time_a*(Dalpha2-Phi@hdot-z2-k3*z3)
    Z = np.concatenate((z0,e,z2,z3))
    d = mu*P*np.dot(z0,z0)+k1*np.dot(e,e)+k2*np.dot(z2,z2)+k3*np.dot(z3,z3)
    nu = P*z0-e-(k1+mu*P)*z2-(1+k2*(k1+mu*P))*z3
    return u,hdot,Z,d,nu

@njit(cache=True)
def energy0(Z,gains):
    return .5*(gains[4]*np.dot(Z[:3],Z[:3])+np.dot(Z[3:],Z[3:]))


@njit(cache=True)
def geometry(p, low, high, obstacle):
    # Six halfspaces followed by one constraint for each vertical cylinder.
    # Radii include the vehicle envelope; no vertical overflight is available.
    n=6+len(obstacle)
    h=np.empty(n); grad=np.zeros((n,3)); Hess=np.zeros((n,3,3))
    for j in range(3):
        h[2*j]=p[j]-low[j];grad[2*j,j]=1
        h[2*j+1]=high[j]-p[j];grad[2*j+1,j]=-1
    for k in range(len(obstacle)):
        q=p[:2]-obstacle[k,:2]
        i=6+k
        h[i]=np.dot(q,q)-obstacle[k,2]**2
        grad[i,:2]=2*q
        Hess[i,0,0]=2;Hess[i,1,1]=2
    return h,grad,Hess


@njit(cache=True)
def thresholds(g,low,high,obstacle,input_cap):
    n=7+len(obstacle)
    Gamma=np.empty(n); grad=np.zeros((n,3))
    for j in range(3):
        q=g[j]-low[j];Gamma[2*j]=.5*q*q;grad[2*j,j]=q
        q=high[j]-g[j];Gamma[2*j+1]=.5*q*q;grad[2*j+1,j]=-q
    for k in range(len(obstacle)):
        q=g[:2]-obstacle[k,:2];norm=np.sqrt(np.dot(q,q))
        clearance=norm-obstacle[k,2]
        Gamma[6+k]=.5*clearance*clearance
        if norm>1e-12:
            grad[6+k,:2]=clearance*q/norm
    Gamma[-1]=input_cap
    return Gamma,grad


@njit(cache=True)
def reference_constraints(s,gains,lam,time_a,eps,low,high,obstacle,input_cap,
                          kappa,decay,rate,dsm,reserve_guard=5e-4):
    _,_,Z,d,nu=regulator(s,gains,lam,time_a,eps)
    h,grad,_=geometry(s[21:24],low,high,obstacle)
    Gamma,Ggrad=thresholds(s[21:24],low,high,obstacle,input_cap)
    nh=len(h);ng=len(Gamma);offset=nh+ng
    A=np.zeros((offset+6,3));b=np.full(offset+6,-1e6)
    A[:nh]=grad;b[:nh]=-kappa*h
    if dsm:
        A[nh:offset]=Ggrad-nu.reshape(1,3)
        # Explicit implementation reserve for zero-order-held reference rates.
        # Certified Delta is logged separately from this operational guard;
        # this routine does not modify S. This guard has no associated
        # formal sampled-data invariance theorem.
        b[nh:offset]=-d-decay*(Gamma-s[24]-reserve_guard)
    for j in range(3):
        A[offset+2*j,j]=1;b[offset+2*j]=-rate[j]
        A[offset+1+2*j,j]=-1;b[offset+1+2*j]=-rate[j]
    return A,b,Gamma-s[24]


