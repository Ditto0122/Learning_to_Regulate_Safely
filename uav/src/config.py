from dataclasses import dataclass, asdict
import numpy as np
from scipy.optimize import brentq

@dataclass
class Config:
    seed: int=20261005
    dt: float=.01
    nsub: int=5
    duration: float=30.
    mu: float=.35
    filter_weight: float=.05
    k1: float=.65
    k2: float=1.2
    k3: float=2.2
    adapt_d: float=2.
    adapt_c: float=2.
    adapt_b: float=2.
    response: float=.15
    input_xy: float=4.
    input_z: float=3.
    eps: float=.05
    dlow: float=.10
    dhigh: float=.30
    clow: float=.02
    chigh: float=.06
    bmax: float=.25
    kappa: float=1.5
    decay: float=3.
    reserve_guard: float=5e-4
    reference_gain: float=.8
    rate_max: float=1.5
    q_goal: float=4.
    r_action: float=.4
    local_gain: float=1.2
    hocbf_beta: float=2.
    @property
    def gains(self):
        return np.array([self.mu,self.k1,self.k2,self.k3,self.filter_weight])
    @property
    def lam(self): return np.r_[np.full(3,self.adapt_d),np.full(3,self.adapt_c),np.full(3,self.adapt_b)]
    @property
    def time_a(self): return np.full(3,self.response)
    @property
    def theta_low(self): return np.r_[np.full(3,self.dlow),np.full(3,self.clow),np.full(3,-self.bmax)]
    @property
    def theta_high(self): return np.r_[np.full(3,self.dhigh),np.full(3,self.chigh),np.full(3,self.bmax)]
    @property
    def estimate0(self): return .5*(self.theta_low+self.theta_high)
    @property
    def limits(self): return np.array([self.input_xy,self.input_xy,self.input_z])
    @property
    def rate(self): return np.full(3,self.rate_max)


def imul(a,b):
    p=[a[0]*b[0],a[0]*b[1],a[1]*b[0],a[1]*b[1]]
    return np.array([min(p),max(p)])
def iscale(c,a): return np.sort(c*np.asarray(a))
def iadd(*x): return np.sum(x,axis=0)

def root_derivative_combo(a,b,rlo,rhi,eps):
    # Exact range of a*sqrt(v^2+eps^2)+b*psi'(v), with |v| bounded.
    # Written as (a+2b)*r-b*eps^2/r. Include the analytic stationary point.
    vals=[(a+2*b)*rlo-b*eps**2/rlo,(a+2*b)*rhi-b*eps**2/rhi]
    if abs(a+2*b)>1e-14 and -b/(a+2*b)>0:
        r=eps*np.sqrt(-b/(a+2*b))
        if rlo<r<rhi: vals.append((a+2*b)*r-b*eps**2/r)
    return np.array([min(vals),max(vals)])


def input_bound(cap,cfg):
    """Analytic interval enclosure for |u_j-u_*j| <= L sqrt(V).

    For each axis, u+b = C0 z0+C1 e+C2 z2+C3 z3+tilde_b.
    All C coefficients enclosed for V<=cap, theta in Theta, without assuming
    estimates stay inside Theta. Weighted Cauchy-Schwarz includes tilde_b.
    This is a sufficient bound, NOT a sampled Jacobian 'certificate'.
    """
    mu,k1,k2,k3,P=cfg.gains[:5];T=cfg.response
    Az=P*(-mu*mu+k2*mu);Ae=-mu*mu*P-1-k1*k2;Av=-k1-k2
    vmax=np.sqrt(2*cap)*np.sqrt(mu*mu*P+k1*k1+1.)
    dhat=np.array([cfg.dlow-np.sqrt(2*cfg.adapt_d*cap),cfg.dhigh+np.sqrt(2*cfg.adapt_d*cap)])
    chat=np.array([cfg.clow-np.sqrt(2*cfg.adapt_c*cap),cfg.chigh+np.sqrt(2*cfg.adapt_c*cap)])
    root=np.array([cfg.eps,np.sqrt(vmax*vmax+cfg.eps**2)])
    dp=np.array([cfg.eps,(2*vmax*vmax+cfg.eps**2)/root[1]])
    h=iadd(np.array([Av,Av]),dhat,imul(chat,dp))
    phimax=vmax*root[1]
    L=np.array([cfg.adapt_b,cfg.adapt_b+cfg.adapt_d*vmax*vmax+cfg.adapt_c*phimax*phimax])
    B=mu*P
    bv0=Av+T*(Ae+Av*Av)
    bv_combo=root_derivative_combo(1.,T*Av,root[0],root[1],cfg.eps)
    C0=iadd(np.array([Az*(1+T*(Av-mu))+B*bv0]*2),
             iscale(T*Az+B*(1+T*Av),dhat),
             imul(chat,root_derivative_combo(B,T*Az+B*T*Av,root[0],root[1],cfg.eps)))
    C1=iadd(np.array([Ae+T*(-mu*Az+Ae*Av)-k1*bv0]*2),
             iscale(T*Ae-k1*(1+T*Av),dhat),
             imul(chat,root_derivative_combo(-k1,T*Ae-k1*T*Av,root[0],root[1],cfg.eps)))
    C2=iadd(np.array([bv0]*2),iscale(1+T*Av,dhat),imul(chat,bv_combo),iscale(-T,L+1))
    C3=iadd(np.array([1-T*k3]*2),iscale(T,imul(h,L+1)))
    cs=np.array([max(abs(i)) for i in [C0,C1,C2,C3]])
    return np.sqrt(2*(cs[0]**2/P+np.dot(cs[1:],cs[1:])+cfg.adapt_b)),cs


def certified_cap(cfg):
    headroom=np.min(cfg.limits)-cfg.bmax
    root=brentq(lambda x:input_bound(x,cfg)[0]*np.sqrt(x)-headroom,1e-12,10.)
    cap=.98*root
    L,cs=input_bound(cap,cfg)
    E0=.5*np.sum(np.maximum((cfg.theta_low-cfg.estimate0)**2,(cfg.theta_high-cfg.estimate0)**2)/cfg.lam)
    return cap,{'cap':cap,'interval_L':float(L),'coefficient_abs_bounds':cs.tolist(),
                'robust_headroom':float(headroom),'initial_parameter_energy':float(E0),
                'maximum_input_deviation':float(L*np.sqrt(cap)),
                'certificate':'analytic interval enclosure + weighted Cauchy-Schwarz',
                'initial_energy_fits_input_cap':bool(E0<cap)}


def select_config():
    # The first discussion values are retained for Theta. Gains are selected
    # BEFORE policy training using only known bounds, not true parameters or
    # comparative outcomes. Maximize available initial certified energy reserve.
    candidates=[]
    for mu in [1.,3.]:
        for P in [.005,.025]:
            for k1 in [.7,1.2,2.]:
                for k2 in [.8,1.5]:
                    for k3 in [2.,5.,10.]:
                        for lad in [.2,1.,4.]:
                            for lac in [.02,.1,.5]:
                              for lab in [2.,8.,32.]:
                                c=Config(mu=mu,filter_weight=P,k1=k1,k2=k2,k3=k3,adapt_d=lad,adapt_c=lac,adapt_b=lab)
                                cap,info=certified_cap(c)
                                # Carry forward the previous benchmark's .7 m
                                # clearance-ball design budget so the regulator
                                # gains remain fixed for the two-cylinder study.
                                # Every actual passage uses its own DSM in the
                                # QP; this budget does not specify any path.
                                reserve=min(cap,.5*.7**2)-info['initial_parameter_energy']
                                if reserve<=0: continue
                                A=np.array([[-mu,-mu,0,0],[mu*P,-k1,1,0],[0,-1,-k2,1],[0,0,-1,-k3]])
                                B=np.array([1,-1,-k1-mu*P,-1-k2*(k1+mu*P)])
                                ss=np.linalg.solve(A,B)
                                gain=np.sqrt(P*ss[0]**2+np.dot(ss[1:],ss[1:]))
                                score=np.sqrt(2*reserve)/gain
                                info['known_linear_port_score']=float(score)
                                candidates.append((score,c,info))
    reserve,c,info=max(candidates,key=lambda row:row[0])
    if reserve<=0:
        raise RuntimeError('No nonempty certified initialization for original uncertainty bounds.')
    return c,info
