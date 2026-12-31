"""Checks of docs/research/optimisation-mechanics.md (worked example, dual-segment slope formula, Set Cover down-repair upper bound) on small random covering LPs. python tools/stage4_verify_math.py"""
import numpy as np
from scipy.optimize import linprog
# worked example
A=np.array([[1,1,0,1,1],[0,1,1,1,1],[1,0,1,1,1]],float); c=np.array([1,1,1,1.6,1.65]); b=np.ones(3)
def lp(lb,ub):
    r=linprog(c,A_ub=-A,b_ub=-b,bounds=list(zip(lb,ub)),method="highs"); return r.fun,r.x,-r.ineqlin.marginals
v,x,y=lp([0]*5,[1]*5); print("parent",v,x,y)
cv,_,_=lp([0]*5,[0,1,1,1,1]); print("child x1=0",cv)
def Dbox(yv,lb,ub):
    r=c-A.T@yv; return b@yv+np.minimum(np.array(lb)*r,np.array(ub)*r).sum()
ts=np.linspace(0,.5,501); Dt=[Dbox(np.array([.5+t,.5-t,.5+t]),[0]*5,[0,1,1,1,1]) for t in ts]
print("endpoints",Dt[0],Dt[-1],"max",max(Dt),"at t",ts[int(np.argmax(Dt))])
# slope formula vs finite differences on random covering LPs
rng=np.random.default_rng(0); errs=[]; tested=0
for trial in range(300):
    m,n=8,14; A=(rng.random((m,n))<.35).astype(float); A[np.arange(m),rng.integers(0,n,m)]=1; c=rng.uniform(1,2,n); b=np.ones(m)
    r=linprog(c,A_ub=-A,b_ub=-b,bounds=[(0,1)]*n,method="highs"); x=r.x; y=-r.ineqlin.marginals; v=r.fun
    rc=c-A.T@y; F=np.flatnonzero((x>1e-6)&(x<1-1e-6))
    if len(F)==0: continue
    j=F[0]
    for d in (0.0,1.0):
        lb=np.zeros(n); ub=np.ones(n); lb[j]=ub[j]=d
        yo=y+rng.normal(0,.3,m); yo=np.maximum(yo,0); p=yo-y
        # restrict to step keeping y>=0: alpha small
        h=-A.T@p; s=A@x-b; Z=np.flatnonzero(np.abs(rc)<1e-9)
        slope=(d-x[j])*h[j]-s@p-sum(x[i]*h[i]-min(0*h[i],1*h[i]) for i in Z if i!=j)
        a=1e-6
        Dbox2=lambda yy: b@yy+np.minimum(lb*(c-A.T@yy),ub*(c-A.T@yy)).sum()
        fd=(Dbox2(y+a*p)-Dbox2(y))/a
        errs.append(abs(fd-slope)); tested+=1
print("slope formula vs finite difference: tested",tested,"max err",max(errs))


rng=np.random.default_rng(1); viol=0; infeas=0; N=0; ratio=[]
for trial in range(400):
    m,n=10,18; A=(rng.random((m,n))<.3).astype(float); A[np.arange(m),rng.integers(0,n,m)]=1; c=rng.uniform(1,2,n); b=np.ones(m)
    r=linprog(c,A_ub=-A,b_ub=-b,bounds=[(0,1)]*n,method="highs"); x=r.x; v=r.fun
    for j in np.flatnonzero((x>1e-6)&(x<1-1e-6)):
        ub=np.ones(n); ub[j]=0
        rc_=linprog(c,A_ub=-A,b_ub=-b,bounds=list(zip(np.zeros(n),ub)),method="highs")
        if rc_.status!=0: continue
        xr=x.copy(); xr[j]=0; cov=A@xr; need=np.ones(n)
        for i in np.flatnonzero(cov<1-1e-12):
            ks=np.flatnonzero(A[i]>0); ks=ks[ks!=j]
            for k in ks: need[k]=max(need[k],1/cov[i])
        xr=np.minimum(xr*need,1.0)
        N+=1; infeas+=int((A@xr<1-1e-9).any()); H=c@xr-v; g=rc_.fun-v
        viol+=int(H<g-1e-9); ratio.append(H/max(g,1e-9))
print("down children",N,"repair infeasible",infeas,"H < true gain",viol,"median H/g",np.median(ratio))
