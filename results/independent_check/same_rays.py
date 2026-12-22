"""Same rays, both models: how many sheets does v3 count per 1 published winding, by distance from the umbilicus?"""
import numpy as np,json
from pathlib import Path
B=Path(__file__).parent.parent.parent
u=json.load(open(B/'data/p4/umbilicus.json')); P=(u.get('control_points') or u.get('points')) if isinstance(u,dict) else u
U=np.array(sorted((q['z'],q['y'],q['x']) if isinstance(q,dict) else (q[2],q[1],q[0]) for q in P),float)
def load(p):
    man=json.load(open(p/'manifest.json')); L=lambda n:[np.load(p/s['name']/(n+'.npy')) for s in man['shards']]
    return np.concatenate(L('ray_origin_zyx')),np.concatenate(L('ray_step_zyx')),np.concatenate(L('crossing_t')).astype(float),np.concatenate(L('crossing_level')).astype(float),np.r_[0,np.cumsum(np.concatenate([np.diff(v) for v in L('crossing_offsets')]))]
a,b=load(B/'data/p4/winding_inference'),load(B/'data/p4/store_p4_samerays')
key=lambda S:np.concatenate([S[0],S[1]],1).astype('<f4').tobytes(); ka=np.concatenate([a[0],a[1]],1).astype('<f4').view('V24').ravel(); kb=np.concatenate([b[0],b[1]],1).astype('<f4').view('V24').ravel()
ia={k.tobytes():i for i,k in enumerate(ka)}; J=np.array([ia.get(k.tobytes(),-1) for k in kb]); print('v3 rays',len(kb),'matched to a published ray',(J>=0).sum())
rng=np.random.default_rng(0); pick=rng.choice(np.flatnonzero(J>=0),200000,replace=False); out=[]
for i in pick:
    j=J[i]; ta,la=a[2][a[4][j]:a[4][j+1]],a[3][a[4][j]:a[4][j+1]]; tb,lb=b[2][b[4][i]:b[4][i+1]],b[3][b[4][i]:b[4][i+1]]
    lo,hi=max(ta[0],tb[0]),min(ta[-1],tb[-1])
    k=np.flatnonzero((ta>=lo)&(ta<=hi))
    if len(k)<4: continue
    m=len(k)//2; m0=k[m-1]; m1=k[m]; d=abs(np.interp(ta[k[-1]],tb,lb)-np.interp(ta[k[0]],tb,lb)); w=abs(la[k[-1]]-la[k[0]]); d1=abs(np.interp(ta[m1],tb,lb)-np.interp(ta[m0],tb,lb)); w1=abs(la[m1]-la[m0])
    p=a[0][j]+ta[m0]*a[1][j]; r=np.hypot(p[1]-np.interp(p[0],U[:,0],U[:,1]),p[2]-np.interp(p[0],U[:,0],U[:,2])); out.append((p[0],r,w,d,w1,d1,(ta[k[-1]]-ta[k[0]])/w))
o=np.array(out); np.save(B/'check/data/same_rays.npy',o)
print('radius | rays | sheets counted by v3 per published winding (median, mean) | single steps equal | published spacing, voxels')
for lo in range(0,3600,400):
    k=(o[:,1]>=lo)&(o[:,1]<lo+400)
    if k.sum()>50: q=o[k]; print(f'{lo:5d}-{lo+400:5d} {k.sum():7d}  {np.median(q[:,3]/q[:,2]):.2f} {q[:,3].sum()/q[:,2].sum():.2f}  {np.mean(np.round(q[:,5])==q[:,4]):.3f}  {np.median(q[:,6]):.1f}')
q=o; print('all',len(q),round(q[:,3].sum()/q[:,2].sum(),3),'single steps equal',np.mean(np.round(q[:,5])==q[:,4]).round(3))
