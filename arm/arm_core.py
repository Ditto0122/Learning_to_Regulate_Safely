"""Known-inertia planar 2R arm with parameter-affine uncertain drift.

The integral critic and governor operate on measured states. The model
comparison additionally uses the training parameters in its differential loss.
State: q(2), v(2), eta(2), theta_hat(6), g(2), S(1).
"""
import numpy as np
from numba import njit

# Analyze x2=v/VSCALE: B1=VSCALE*I and B2=M^{-1}/VSCALE.
# A coordinate normalization within the manuscript construction, not a
# modified physical model. Lambda/VSCALE^2=5 preserves adaptation speed.
VSCALE=3.
MU, PM, K1, K2, LAM = 2., .01, 2., 3., 45.
LOW = np.array([.8,.8,.1,.1,-.15,-.15])
HIGH = np.array([1.2,1.2,.3,.3,.15,.15])
ESTIMATE0 = .5*(LOW+HIGH)
TRUTH = np.array([1.15,.85,.28,.12,.12,-.10])
LIMITS = np.array([16.,10.])
QLIMITS = np.array([2.6,2.8])
RATE = .8
GUARD = 2.e-5
PARABOLA_A=.35
PARABOLA_B=1.45
START = np.array([2.2,0.])
TARGET = np.array([-2.2,0.])
STATE_NAMES = ['q1','q2','v1','v2','eta1','eta2','kappa_hat1','kappa_hat2',
               'd_hat1','d_hat2','b_hat1','b_hat2','g1','g2','S']
CV = np.sqrt(K1*K1 + MU*MU*PM + VSCALE*VSCALE)
AE = K1*K1-VSCALE*VSCALE-MU*MU*PM
AZ0 = -MU*PM*(K1+MU)
AZ2 = -K1-K2
CB = np.sqrt(AE*AE+AZ0*AZ0/PM+VSCALE*VSCALE*AZ2*AZ2)
MROW = np.array([np.hypot(2.68,.6133333333333333),np.hypot(.6133333333333333,.2133333333333333)])
COR = .4*CV*CV*np.array([(1.+np.sqrt(5.))/2.,1.])
