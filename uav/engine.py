"""Reference features and task data for one policy update."""
from pathlib import Path
import os,sys,json,csv
from dataclasses import replace
from concurrent.futures import ThreadPoolExecutor
BASE=Path(__file__).resolve().parent
sys.path.insert(0,str(BASE/'src'))
import tempfile
CACHE=tempfile.TemporaryDirectory(dir=BASE)
os.environ['NUMBA_CACHE_DIR']=CACHE.name
for n in ('OPENBLAS_NUM_THREADS','NUMBA_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[n]='1'
import numpy as np
from numba import njit
from config import Config, certified_cap
from simulation import Task, initial_state
from core import regulator, reference_constraints, energy0

doc=json.loads((BASE/'config.json').read_text())
C=Config(**doc['config'])
CAP=doc['certificate']['cap']
D=np.load(BASE/'task03.npz')
TASK=Task('passage',D['start'],D['target'],D['obstacle'],D['low'],D['high'])
ATOMS=np.array([(x,y,1.45) for x in np.linspace(-4.,4.,6) for y in (-1.5,0.,1.5)])
THETAS=np.loadtxt(BASE/'robustness_parameters_offline.csv',delimiter=',',skiprows=1)
OFF=np.array([[0.,0.,0.],[.1,.1,0.],[-.1,.1,0.],[.1,-.1,0.],[-.1,-.1,0.]])
TRAIN_TRUTH=np.array([.27,.14,.24,.052,.027,.047,.18,-.14,.12])
VSTART=np.array([[.09,.02,0],[-.08,-.04,0]])+TASK.start


@njit(cache=True)
def features(g,S,goal,atoms):
    # Basis: squared distance times a low-order context and horizontal RBFs.
    e=g-goal
    r2=np.dot(e,e); r=np.sqrt(r2+1e-8)
    x=np.zeros(6+len(atoms)); jac=np.zeros((len(x),4))
    x[0]=1.; x[1]=r/5.; jac[1,:3]=e/(5*r)
    x[2]=S; jac[2,3]=1.
    x[3]=e[1]; jac[3,1]=1.
    x[4]=e[2]; jac[4,2]=1.
    x[5]=S*r/5.;jac[5,:3]=S*e/(5*r);jac[5,3]=r/5.
    for i in range(len(atoms)):
        dx=g[0]-atoms[i,0];dy=g[1]-atoms[i,1];h2=atoms[i,2]**2
        a=np.exp(-.5*(dx*dx+dy*dy)/h2)
        x[6+i]=a;jac[6+i,0]=-dx*a/h2;jac[6+i,1]=-dy*a/h2
    jac*=r2
    for j in range(3):jac[:,j]+=2*e[j]*x
    return r2*x,jac


def write(name,rows):
    with (BASE/name).open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys());writer.writeheader();writer.writerows(rows)
def brief(r):
    return {k:round(r[k],6) for k in ['J45','ts','min_dsm','min_input','min_output','max_util','clearance','qp_fail','min_ref']}
