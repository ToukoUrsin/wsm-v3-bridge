import csv,json,numpy as np
from pathlib import Path
B=Path(__file__).parent.parent.parent; u=json.load(open(B/'data/p4/umbilicus.json')); P=(u.get('control_points') or u.get('points')) if isinstance(u,dict) else u
U=np.array(sorted((q['z'],q['y'],q['x']) if isinstance(q,dict) else (q[2],q[1],q[0]) for q in P),float)
for f in ('pairs_samerays','pairs_ownrays'):
    R=list(csv.DictReader(open(B/f'ready/wsm-v3-bridge/results/pairs_paris4/{f}.csv'))); n=[k[:-2] for k in R[0] if k.endswith('_d')]; g=lambda k:np.array([float(r[k]) if r[k] not in('','nan') else np.nan for r in R])
    z,y,x=g('az'),g('ay'),g('ax'); r=np.hypot(y-np.interp(z,U[:,0],U[:,1]),x-np.interp(z,U[:,0],U[:,2])); a,b=np.round(g(n[0]+'_d')),np.round(g(n[1]+'_d')); m=np.isfinite(a)&np.isfinite(b); c=np.array([q['collection'] for q in R])
    for lo,hi in ((0,1200),(1200,1600),(1600,9999)):
        k=m&(r>=lo)&(r<hi); print(f,lo,hi,'pairs',k.sum(),'groups',len(set(c[k])),'published',np.mean(a[k]==1).round(3),'v3',np.mean(b[k]==1).round(3),'| disagree',(k&(a!=b)).sum(),': published right',(k&(a!=b)&(a==1)).sum(),'v3 right',(k&(a!=b)&(b==1)).sum())
h=np.load(B/'check/data/same_rays.npy'); k=h[:,1]>=1600; print('share of sampled rays beyond 1600 voxels',k.mean().round(3),'single steps equal there',np.mean(np.round(h[k,5])==h[k,4]).round(3))
