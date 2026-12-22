"""After the fact: keep pairs where both wraps lie on an exported crossing (within TOL turns), so that mesh placement noise cannot flip the count.
usage: t1_clean.py HITS.npy STORE [mesh|turn]"""
import numpy as np,json,sys
from pathlib import Path
h=np.load(sys.argv[1]); r,m1,m2,T1,T2,t1,t2,d,tr,z=h.T; root=Path(sys.argv[2]); man=json.load(open(root/'manifest.json'))
L=lambda n:[np.load(root/s['name']/(n+'.npy')) for s in man['shards']]
t=np.concatenate(L('crossing_t')).astype(float); l=np.concatenate(L('crossing_level')).astype(float); off=np.r_[0,np.cumsum(np.concatenate([np.diff(v) for v in L('crossing_offsets')]))]
r=r.astype(int); lev=np.array([np.interp([a,b],t[off[q]:off[q+1]],l[off[q]:off[q+1]]) for q,a,b in zip(r,t1,t2)])
if sys.argv[3]=='mesh': k=np.abs(m1-m2)==1; want=np.full(len(r),2.); o=np.sign(tr)*np.sign(m2-m1)
else:
    dT=T2-T1; k=(m1==m2)&(np.abs(dT-np.round(dT))<.2)&(np.abs(np.round(dT))==1); want=np.full(len(r),1.); o=np.sign(tr)
q=(lev[:,1]-lev[:,0])*o; ph=lev[k].ravel(); c=np.angle(np.mean(np.exp(2j*np.pi*ph)))/(2*np.pi); R=np.abs(np.mean(np.exp(2j*np.pi*ph)))
print(f'pairs {k.sum()}, mean phase of the mesh {c:+.2f} turns, concentration {R:.2f}; all pairs right {np.mean(np.round(q[k])==want[k]):.4f}')
f=np.abs((lev-c+.5)%1-.5).max(1)
for tol in (.1,.15,.2,.25):
    s=k&(f<tol); v,n=np.unique(np.round(q[s]),return_counts=True); print(f'  both within {tol}: {s.sum()} pairs ({s.sum()/k.sum():.0%}), right {np.mean(np.round(q[s])==want[s]):.4f}',dict(zip(v.astype(int).tolist(),n.tolist())))
