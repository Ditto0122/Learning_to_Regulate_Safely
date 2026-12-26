"""Causal interval updates for the vehicle. For safety and results see README."""
from engine import *
MAIN=replace(C,reserve_guard=.01,dt=.005,nsub=3)
GOALPOL=(np.zeros((88,3)),.01,3)
DELTA=1.e-8
PERIOD=.2
FREEZE=8.
# The allowance is a numerical padding for the normalized box.
PAD=1.e-8
ETA_S=1.e-7
@njit(cache=True)
def outer(G,p,center,half,delta_id):
    F=np.linalg.inv(G+delta_id*np.eye(9))
    m=F@p
    pad=delta_id*np.sum(np.abs(F),axis=1)+PAD
    return center+half*np.maximum(-1.,m-pad),center+half*np.minimum(1.,m+pad)

@njit(cache=True)
def advance(s,rho,truth,gains,lam,time_a,eps,limits,dt,nsub,center,half,Awin,a_int,active):
    # Scalarized core.rhs, plus nonoverlapping window integrals.
    h=dt/nsub
    x=s.copy()
    mu,k1,k2,k3,P=gains[:5]
    Az=P*(-mu*mu+k2*mu)
    Ae=-mu*mu*P-1-k1*k2
    Av=-k1-k2
    K=np.empty((4,25));q=np.empty(25)
    for i in range(nsub):
        for k in range(4):
            if k==0:q[:]=x
            else:
                for b in range(25):
                    q[b]=x[b]+h*(1. if k==3 else .5)*K[k-1,b]
            K[k,24]=0.
            for j in range(3):
                vel=q[3+j]; a=q[6+j]; eta=q[9+j]; g=q[21+j]
                hd=q[12+j];hc=q[15+j];hb=q[18+j]
                root=np.sqrt(vel*vel+eps**2); psi=vel*root
                e=q[j]-g; z=eta-e; z2=vel-(-k1*e+mu*P*z)
                fhat=-vel*hd-psi*hc+hb
                z3=a-(-fhat+Az*z+Ae*e+Av*vel)
                jac=Av+hd+hc*(root+vel*vel/root)
                K[k,12+j]=lam[j]*(-vel*z2+jac*vel*z3)
                K[k,15+j]=lam[j+3]*(-psi*z2+jac*psi*z3)
                K[k,18+j]=lam[j+6]*(z2-jac*z3)
                Dalpha2=Az*(-mu*z-mu*e)+Ae*vel+jac*(a+fhat)
                cmd=a+time_a[j]*(Dalpha2-(-vel*K[k,12+j]-psi*K[k,15+j]+K[k,18+j])-z2-k3*z3)
                applied=max(-limits[j],min(limits[j],cmd))
                K[k,j]=vel
                K[k,3+j]=a-vel*truth[j]-psi*truth[j+3]+truth[j+6]
                K[k,6+j]=(applied-a)/time_a[j]
                K[k,9+j]=-mu*eta+vel
                K[k,21+j]=rho[j]
                d=mu*P*z*z+k1*e*e+k2*z2*z2+k3*z3*z3
                nu=P*z-e-(k1+mu*P)*z2-(1+k2*(k1+mu*P))*z3
                K[k,24]+=-d+nu*rho[j]+z3*(applied-cmd)/time_a[j]
                if active:
                    w=(h/6.)*(2. if k==1 or k==2 else 1.)
                    Awin[j,j]-=w*vel*half[j]
                    Awin[j,j+3]-=w*psi*half[j+3]
                    Awin[j,j+6]+=w*half[j+6]
                    a_int[j]+=w*(a-vel*center[j]-psi*center[j+3]+center[j+6])
        for b in range(25):
            x[b]+=h*(K[0,b]+2*K[1,b]+2*K[2,b]+K[3,b])/6.
    return x


@njit(cache=True,inline="always")
def dot3(x,y):
    return x[0]*y[0]+x[1]*y[1]+x[2]*y[2]

@njit(cache=True,inline="always")
def admissible(x,y,z,A,b,tol):
    for t in range(len(b)):
        if A[t,0]*x+A[t,1]*y+A[t,2]*z < b[t]-tol:return False
    return True

@njit(cache=True,inline="always")
def cross3(p,q):
    return p[1]*q[2]-p[2]*q[1],p[2]*q[0]-p[0]*q[2],p[0]*q[1]-p[1]*q[0]

@njit(cache=True)
def velocity(nom,A,b):
    """3D Euclidean projection using at most three active constraints.
    The formula for the triple uses the three columns of the inverse.
    """
    m=len(b);tol=2.e-9
    B=np.empty_like(A);rhs=np.empty_like(b);beta=np.empty_like(b)
    n=0
    for i in range(m):
        row=A[i]
        length=np.sqrt(dot3(row,row))
        if length<1.e-11:
            if b[i]>tol:return np.zeros(3),False
            continue
        for j in range(3):B[n,j]=row[j]/length
        rhs[n]=b[i]/length
        beta[n]=rhs[n]-dot3(B[n],nom)
        n+=1
    rhs=rhs[:n]
    if n==0 or beta[:n].max()<=tol:return nom.copy(),True
    a,d,e=nom
    for i in range(n):
        if beta[i]<-tol:continue
        u=B[i];k1=beta[i]
        x=a+k1*u[0];y=d+k1*u[1];z=e+k1*u[2]
        if admissible(x,y,z,B,rhs,tol):return np.array([x,y,z]),True
    for i in range(n):
        u=B[i]
        for j in range(i+1,n):
            v=B[j];c=dot3(u,v);det=1.-c*c
            if det<1.e-10:continue
            k1=(beta[i]-c*beta[j])/det;k2=(beta[j]-c*beta[i])/det
            if min(k1,k2)<-tol:continue
            x=a+k1*u[0]+k2*v[0];y=d+k1*u[1]+k2*v[1];z=e+k1*u[2]+k2*v[2]
            if admissible(x,y,z,B,rhs,tol):return np.array([x,y,z]),True
    for i in range(n):
        u=B[i]
        for j in range(i+1,n):
            v=B[j];cc=cross3(u,v)
            for k in range(j+1,n):
                w=B[k];det=dot3(cc,w)
                if abs(det)<1.e-9:continue
                aa=cross3(v,w);bb=cross3(w,u)
                x=(aa[0]*beta[i]+bb[0]*beta[j]+cc[0]*beta[k])/det
                y=(aa[1]*beta[i]+bb[1]*beta[j]+cc[1]*beta[k])/det
                z=(aa[2]*beta[i]+bb[2]*beta[j]+cc[2]*beta[k])/det
                disp=(x,y,z)
                if min(dot3(aa,disp)/det,dot3(bb,disp)/det,dot3(cc,disp)/det)<-tol:continue
                if admissible(x+a,y+d,z+e,B,rhs,tol):return np.array([a+x,d+y,e+z]),True
    return np.zeros(3),False

@njit(cache=True)
def pack(mem,G,pg,Awin,bwin,clock,phase):
    j=0
    for k in range(3):
        for a in range(k,9,3):
            for b0 in range(a,9,3):
                mem[j]=10.*G[a,b0]
                j+=1
        for a in range(k,9,3):
            mem[j]=10.*pg[a]
            mem[j+1]=10.*Awin[k,a]
            j+=2
        mem[j]=10.*bwin[k]
        j+=1
    mem[39]=clock
    mem[40]=phase

@njit(cache=True)
def actor_features(s,mem,target,atoms,scale):
    g=s[21:24]
    e=g-target
    d=np.linalg.norm(e)
    f=np.empty(88)
    f[:3]=e
    m=d/np.sqrt(1+d*d)
    f[3]=m
    for i in range(len(atoms)):
        dx=g[0]-atoms[i,0];dy=g[1]-atoms[i,1];h2=atoms[i,2]**2
        f[4+i]=m*np.exp(-.5*(dx*dx+dy*dy)/h2)
    f[22:43]=s[:21];f[22:25]-=target
    f[43]=s[24]
    f[44:85]=mem
    f[85:88]=s[:3]-g
    f[22:]*=scale*m
    f*=d*d/(d*d+4.)
    return f

@njit(cache=True,nogil=True)
def rollout(s0,params,target,low,high,obstacle,gains,lam,ta,eps,cap,kappa,decay,rate,
            guard,limits,kg,rmax,Q,R,dt,nsub,steps,atoms,w,scale,mode,delete,kind,delta_id,interval,cut,center,half):
    s=s0.copy();total=0.;cost_prev=0.;last_out=-1
    min_dsm=1e9; min_clear=1e9;min_box=1e9;peak=0.;failures=0;minS=1e9
    active=0;low_time=0.;lag=0.;max_defect=0.;defect_count=0
    hist=np.zeros((steps+1,54+41+3))
    prejump=np.empty((cut//interval,66))
    G=np.zeros((9,9));pg=np.zeros(9)
    Awin=np.zeros((3,9));a_int=np.zeros(3);start_v=s[3:6].copy()
    rank=0;outer_radius=1.
    for i in range(steps+1):
        u,_,Z,d,nu=regulator(s,gains,lam,ta,eps)
        pre=s[24]
        reset=i>0 and i<=cut and i%interval==0
        if reset:
            z=prejump[i//interval-1]
            z[:25]=s
            pack(z[25:],G,pg,Awin,s[3:6]-start_v-a_int,interval*dt,(i//interval-1)/40.)
            bwin=s[3:6]-start_v-a_int
            G+=Awin.T@Awin
            pg+=Awin.T@bwin
            low_t,high_t=outer(G,pg,center,half,delta_id)
            lo_j,hi_j=outer(Awin.T@Awin,Awin.T@bwin,center,half,delta_id)
            if kind==1:
                low_t,high_t=lo_j,hi_j
            else:
                low_t=np.maximum(low_t,lo_j)
                high_t=np.minimum(high_t,hi_j)
                # Audit the same state and direction with only the latest record.
                hist[i,51]=energy0(Z,gains)+.5*np.sum((s[12:21]-np.minimum(np.maximum(s[12:21],lo_j),hi_j))**2/lam)
                hist[i,52]=min(pre,ETA_S+energy0(Z,gains)+.5*np.sum(np.maximum((s[12:21]-lo_j)**2,(s[12:21]-hi_j)**2)/lam))
                hist[i,53]=energy0(Z,gains)+.5*np.sum((s[12:21]-np.minimum(np.maximum(s[12:21],low_t),high_t))**2/lam)
                if np.max(low_t-high_t)>0:raise ValueError("Empty intersection")
            ub=.5*np.sum(np.maximum((s[12:21]-low_t)**2,(s[12:21]-high_t)**2)/lam)
            if kind!=0:
                s[24]=min(pre,energy0(Z,gains)+ub+ETA_S)
            # Diagnostics do not enter feedback, monitor or regression.
            hist[i,46]=np.max(np.abs(Awin@((params-center)/half)-bwin))
            hist[i,47]=max(0.,np.max(low_t-params),np.max(params-high_t))
            rank=int(np.sum(np.linalg.eigvalsh(G)>1.e-12))
            outer_radius=np.max((high_t-low_t)/(2*half))
            hist[i,50]=np.min(np.linalg.eigvalsh(G))
            start_v=s[3:6].copy();Awin[:,:]=0.;a_int[:]=0.
        g=s[21:24];S=s[24]
        A,b,delta=reference_constraints(s,gains,lam,ta,eps,low,high,obstacle,cap,kappa,decay,rate,True,guard)
        # Lossless packing of the measured state and sufficient statistics.
        mem=hist[i,54:95]
        if i<cut:
            pack(mem,G,pg,Awin,s[3:6]-start_v-a_int,(i%interval)*dt,i//interval/40.)
        else:
            pack(mem,G,pg,Awin,np.zeros(3),0.,cut//interval/40.)
        hist[i,95:98]=nu
        if mode==5:
            # Diagnostic only. Add the same learned residual to the projected seed.
            nom=-rmax*np.tanh(kg*(g-target)/rmax)
            inc=actor_features(s,mem,target,atoms,scale)@w
            if inc[0]!=0. or inc[1]!=0. or inc[2]!=0.:
                nom,valid=velocity(nom,A,b)
                assert valid
                nom=nom+inc
        elif mode==4:
            nom=-rmax*np.tanh(kg*(g-target)/rmax)+actor_features(s,mem,target,atoms,scale)@w
        else:
            nom=-rmax*np.tanh(kg*(g-target)/rmax)
        nh=6+len(obstacle)
        if delete==1:
            b[nh:2*nh]=-1.e6;A[nh:2*nh,:]=0.
        if delete==2:
            b[2*nh]=-1.e6;A[2*nh,:]=0.
        rho,ok=velocity(nom,A,b)
        if not ok:failures+=1;rho=np.zeros(3)
        defect=np.max(b-A@rho)
        max_defect=max(max_defect,defect)
        defect_count+=int(defect>1e-7)
        active+=int(np.linalg.norm(rho-nom)>1e-3)
        e2=np.sum((g-target)**2); z2=np.dot(Z,Z)
        res=delta/np.maximum(delta+S,.03)
        util=np.abs(u)/limits
        cost=.5*Q*np.dot(s[:3]-target,s[:3]-target)+.5*R*np.dot(rho,rho)
        err=np.linalg.norm(s[:3]-target)
        if err>=.06:last_out=i
        if i>0:
            total+=.5*dt*(cost+cost_prev)
            low_time+=.5*dt*(int(res[-1]<.2)+lag)
        lag=1. if res[-1]<.2 else 0.
        cost_prev=cost
        clearance=100.;refclear=100.
        for ob in obstacle:
            clearance=min(clearance,np.linalg.norm(s[:2]-ob[:2])-ob[2])
            refclear=min(refclear,np.linalg.norm(g[:2]-ob[:2])-ob[2])
        box=min(np.min(s[:3]-low),np.min(high-s[:3]))
        min_box=min(min_box,box);min_clear=min(min_clear,clearance)
        min_dsm=min(min_dsm,np.min(delta));peak=max(peak,np.max(util))
        # Truth enters the plant and this offline audit only.
        minS=min(minS,S-energy0(Z,gains)-.5*np.sum((s[12:21]-params)**2/lam))
        hist[i,0]=dt*i;hist[i,1:4]=s[:3];hist[i,4:7]=g;hist[i,7]=S
        hist[i,8]=np.min(delta);hist[i,9]=cost;hist[i,10]=np.max(util)
        hist[i,11:36]=s; hist[i,36:39]=rho
        hist[i,39]=delta[-1];hist[i,40]=np.min(delta[:-1])
        hist[i,41]=refclear; hist[i,42]=clearance
        hist[i,43]=pre
        hist[i,44]=energy0(Z,gains)+.5*np.sum((s[12:21]-params)**2/lam)
        hist[i,45]=pre-S
        hist[i,48]=rank
        hist[i,49]=outer_radius
        if i<steps:
            s=advance(s,rho,params,gains,lam,ta,eps,limits,dt,nsub,center,half,Awin,a_int,i<cut)
    final_v=np.linalg.norm(s[3:6])
    return (total,(last_out+1)*dt if last_out<steps else -1.,err,final_v,min_clear,min_box,
            min_dsm,peak,failures,minS,active/(steps+1),low_time,max_defect,defect_count),hist,prejump



def stream(policy,params=TRAIN_TRUTH,pos=None,delete=0,cfg=MAIN,task=TASK,cap=CAP,kind=2,delta_id=DELTA,period=PERIOD,freeze=FREEZE):
    st=initial_state(cfg,task,cap,position=pos)
    st[24]+=ETA_S
    metrics,h,prejump=rollout(st,params,task.target,task.low,task.high,task.obstacle,cfg.gains,cfg.lam,
        cfg.time_a,cfg.eps,cap,cfg.kappa,cfg.decay,cfg.rate,cfg.reserve_guard,cfg.limits,cfg.local_gain,
        cfg.rate_max,cfg.q_goal,cfg.r_action,cfg.dt,cfg.nsub,round(cfg.duration/cfg.dt),ATOMS,*policy,delete,kind,delta_id,round(period/cfg.dt),round(freeze/cfg.dt),cfg.estimate0,.5*(cfg.theta_high-cfg.theta_low))
    fields='J45 ts pos_error final_speed clearance box min_dsm max_util qp_fail min_gap changed_frac low_time max_residual cbf_steps'.split()
    row=dict(zip(fields,metrics))
    row['success']=bool(row['ts']>=0 and row['final_speed']<.025 and row['clearance']>=0 and row['box']>=0
        and row['max_util']<=1+1e-8 and row['qp_fail']==0)
    row['dsm_ok']=row['min_dsm']>=-1e-8
    ix=np.where(h[:,10]>1+1.e-8)[0]
    row.update(min_input=h[:,39].min(),min_output=h[:,40].min(),min_ref=h[:,41].min(),
        clip_time=h[ix[0],0] if len(ix) else -1.)
    B=h[:,7]-h[:,44]
    row.update(J45=np.trapezoid(h[:,9],h[:,0]),Iq=np.trapezoid(np.sum((h[:,1:4]-task.target)**2,axis=1),h[:,0]),
        B0=B[0],meanB=np.trapezoid(B,h[:,0])/h[-1,0],endB=B[-1],R=h[:,45].sum(),first=h[round(period/cfg.dt),45],
        resets=int(sum(h[:,45]>1.e-12)),err=h[:,46].max(),miss=h[:,47].max(),rank=h[-1,48],width=h[-1,49],
        min_before=np.min(h[:,8]-h[:,45]))
    return row,h,prejump
