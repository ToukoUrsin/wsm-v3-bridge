import numpy as np,json,pickle,sys
from pathlib import Path
from scipy.spatial import cKDTree
A=pickle.load(open('data/atlas.pkl','rb')); rng=np.random.default_rng(5)
for sc in ('PHerc0358','PHerc0125','PHerc1447'):
    Q=[a for a in A if a['scroll']==sc]
    if not Q: print(sc,'no patches'); continue
    if len(Q)>150: Q=[Q[i] for i in rng.choice(len(Q),150,replace=False)]
    root=Path('data/packs')/sc/'winding_inference'; man=json.load(open(root/'manifest.json')); L=lambda n:np.concatenate([np.load(root/s['name']/(n+'.npy')) for s in man['shards']])
    o,s,t,l,off=L('ray_origin_zyx').astype(float),L('ray_step_zyx').astype(float),L('crossing_t').astype(float),L('crossing_level').astype(float),np.load(root/'shard_0/crossing_offsets.npy')
    f,e=t[off[:-1]],t[off[1:]-1]; E0,E1=o+f[:,None]*s,o+e[:,None]*s; lo_,hi_=np.minimum(E0,E1),np.maximum(E0,E1); D=[];cov=0;SP=[];np_=0;C=[]
    for a in Q:
        p=a['p']; ok=(p>0).all(-1); p=p[ok]; np_+=1
        lo,hi=p.min(0)-2,p.max(0)+2; R=np.flatnonzero(((hi_>lo)&(lo_<hi)).all(1)); 
        if not len(R): continue
        n=np.floor(e[R]-f[R]).astype(int)*2+1; ray=np.repeat(R,n); k=np.arange(len(ray))-np.repeat(np.cumsum(n)-n,n); tt=f[ray]+k*.5; X=o[ray]+tt[:,None]*s[ray]
        d,j=cKDTree(p).query(X,distance_upper_bound=1.6); g=np.isfinite(d); 
        if not g.any(): continue
        cov+=1
        for r in np.unique(ray[g]):
            m=g&(ray==r); th=tt[m][np.argmin(d[m])]; c=t[off[r]:off[r+1]]; i=np.argmin(np.abs(c-th)); D.append(c[i]-th); SP.append(np.median(np.diff(c)))
    D,SP=np.array(D),np.array(SP); fr=np.abs(D)/SP
    print(f'{sc}: patches {np_}, met by a ray {cov}, hits {len(D)}; distance to the nearest crossing: median {np.median(np.abs(D)):.2f}, 90 % {np.percentile(np.abs(D),90):.2f} voxels; signed median {np.median(D):+.2f}; within 3 voxels {np.mean(np.abs(D)<=3):.1%}; sheet spacing {np.median(SP):.1f}; chance level median {np.median(SP)/4:.1f}')
