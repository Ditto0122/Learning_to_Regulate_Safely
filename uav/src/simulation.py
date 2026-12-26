"""Task data, certified initial state and base cost used by the vehicle study."""
import numpy as np
from core import regulator, energy0, geometry, thresholds


class Task:
    def __init__(self,name,start,target,obstacle=None,low=None,high=None):
        self.name=name;self.start=np.array(start,dtype=float);self.target=np.array(target,dtype=float)
        self.low=np.array([-3,-2,.6] if low is None else low,dtype=float)
        self.high=np.array([3,2,2.4] if high is None else high,dtype=float)
        self.obstacle=np.empty((0,3)) if obstacle is None else np.asarray(obstacle,dtype=float).reshape(-1,3)
        if np.any(self.obstacle[:,2]<=0):raise ValueError('Cylinder radii must be positive')

    def clearance(self,p):
        p=np.asarray(p)
        if not len(self.obstacle):return np.full(p.shape[:-1],100.)
        return np.min(np.linalg.norm(p[...,None,:2]-self.obstacle[:,:2],axis=-1)-self.obstacle[:,2],axis=-1)

    def features_geometry(self,g):
        h,_,_=geometry(g,self.low,self.high,self.obstacle)
        return h

    def save(self,path):
        np.savez_compressed(path,start=self.start,target=self.target,
                            low=self.low,high=self.high,obstacle=self.obstacle)


def initial_state(cfg,task,cap,position=None,velocity=None):
    p=task.start if position is None else np.asarray(position)
    v=np.zeros(3) if velocity is None else np.asarray(velocity)
    s=np.zeros(25);s[:3]=p;s[3:6]=v;s[12:21]=cfg.estimate0;s[21:24]=p
    # Actual initial propulsion is known zero; not the unknown equilibrium -b.
    _,_,Z,_,_=regulator(s,cfg.gains,cfg.lam,cfg.time_a,cfg.eps)
    E=.5*np.sum(np.maximum((cfg.theta_low-s[12:21])**2,(cfg.theta_high-s[12:21])**2)/cfg.lam)
    s[24]=energy0(Z,cfg.gains)+E
    gamma,_=thresholds(s[21:24],task.low,task.high,task.obstacle,cap)
    h,_,_=geometry(s[21:24],task.low,task.high,task.obstacle)
    if np.min(h)<0 or np.min(gamma-s[24])<-1e-10:
        raise ValueError(f'Uncertified initialization for {task.name}: S={s[24]}, minDelta={np.min(gamma-s[24])}')
    return s


