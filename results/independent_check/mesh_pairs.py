"""Rays of winding stores against published meshes: does the level step equal the number of turns between two hits?
usage: mesh_pairs.py UMBILICUS.json DIV MAXRAYS --mesh NAME=DIR[:wrap] ... --store NAME=DIR ..."""
import json, sys, argparse
from pathlib import Path
import numpy as np, tifffile
from scipy.spatial import cKDTree
p=argparse.ArgumentParser(); p.add_argument('umb'); p.add_argument('div',type=float); p.add_argument('maxrays',type=int)
p.add_argument('--mesh',action='append'); p.add_argument('--store',action='append'); p.add_argument('--up',type=int,default=4); p.add_argument('--thr',type=float,default=3.0); p.add_argument('--z',type=float,nargs=2,default=[-1e9,1e9])
a=p.parse_args()
u=json.load(open(a.umb)); P=(u.get('control_points') or u.get('points')) if isinstance(u,dict) else u
U=np.array(sorted((q['z'],q['y'],q['x']) if isinstance(q,dict) else (q[2],q[1],q[0]) for q in P),float)
cen=lambda z:np.stack([np.interp(z,U[:,0],U[:,1]),np.interp(z,U[:,0],U[:,2])],-1)
pts=[];turn=[];mid=[]
for m,spec in enumerate(a.mesh):
    name,d=spec.split('=',1); wrap=None
    if ':' in d: d,wrap=d.rsplit(':',1); wrap=float(wrap)
    x,y,z=[tifffile.imread(f'{d}/{k}.tif').astype(np.float32) for k in 'xyz']
    ok=(x>0)&(y>0)&(z>0); G=np.stack([z,y,x],-1)/a.div
    th=np.arctan2(G[...,1]-cen(G[...,0])[...,0],G[...,2]-cen(G[...,0])[...,1])
    # which grid axis runs around the roll?
    s=[np.nanmedian(np.abs(np.angle(np.exp(1j*np.diff(np.where(ok,th,np.nan),axis=k))))) for k in (0,1)]
    if s[0]>s[1]: G,ok,th=G.transpose(1,0,2),ok.T,th.T
    T=np.full(th.shape,np.nan); prev=None
    for r in range(len(th)):
        c=np.flatnonzero(ok[r])
        if len(c)<20: continue
        t=np.unwrap(th[r,c]); row=np.full(th.shape[1],np.nan); row[c]=t
        if prev is not None:
            dd=np.nanmedian(row-prev)
            if np.isfinite(dd): row-=2*np.pi*np.round(dd/(2*np.pi))
        T[r]=row; prev=np.where(np.isnan(row),prev if prev is not None else np.nan,row)
    span=(np.nanmax(T)-np.nanmin(T))/(2*np.pi)
    ok&=np.isfinite(T)&(G[...,0]>=a.z[0])&(G[...,0]<a.z[1])
    n=a.up; q=ok[:-1,:-1]&ok[1:,:-1]&ok[:-1,1:]&ok[1:,1:]
    # no cell across a jump
    e=np.maximum(np.linalg.norm(G[1:,:-1]-G[:-1,:-1],axis=-1),np.linalg.norm(G[:-1,1:]-G[:-1,:-1],axis=-1)); q&=e<3*np.median(e[q])
    i,j=np.nonzero(q)
    for f in np.arange(n)/n:
        for g in np.arange(n)/n:
            w=[(1-f)*(1-g),f*(1-g),(1-f)*g,f*g]; ij=[(i,j),(i+1,j),(i,j+1),(i+1,j+1)]
            pts.append(sum(k*G[v] for k,v in zip(w,ij)).astype(np.float32)); turn.append(sum(k*T[v] for k,v in zip(w,ij))/(2*np.pi)); mid.append(np.full(len(i),m,np.int16))
    print(f'mesh {name}: grid {th.shape}, turns spanned {span:.2f}, cell edge {np.median(e[q]):.1f} voxels, sense {np.sign(np.nanmedian(np.diff(T,axis=1)))}',flush=True)
wraps=[float(s.rsplit(':',1)[1]) if ':' in s.split('=',1)[1] else None for s in a.mesh]
pts=np.concatenate(pts);turn=np.concatenate(turn);mid=np.concatenate(mid); tree=cKDTree(pts); lo,hi=pts.min(0)-5,pts.max(0)+5
print('mesh points',len(pts),flush=True)
for spec in a.store:
    name,d=spec.split('=',1); root=Path(d); man=json.loads((root/'manifest.json').read_text()); L=lambda n:[np.load(root/s['name']/(n+'.npy')) for s in man['shards']]
    o=np.concatenate(L('ray_origin_zyx')).astype(float); s=np.concatenate(L('ray_step_zyx')).astype(float); t=np.concatenate(L('crossing_t')).astype(float); l=np.concatenate(L('crossing_level')).astype(float)
    off=np.r_[0,np.cumsum(np.concatenate([np.diff(v) for v in L('crossing_offsets')]))]; f,e=t[off[:-1]],t[off[1:]-1]
    ends=[o+f[:,None]*s,o+e[:,None]*s]; near=np.all((np.maximum(*ends)>lo)&(np.minimum(*ends)<hi),1); rng=np.random.default_rng(1); idx=np.flatnonzero(near)
    if len(idx)>a.maxrays: idx=np.sort(rng.choice(idx,a.maxrays,replace=False))
    # outward sign by the radius
    rad=lambda q:np.linalg.norm(q[:,1:]-cen(q[:,0]),axis=1); trend=(rad(ends[1])-rad(ends[0]))/np.maximum((e-f)*np.linalg.norm(s,axis=1),1e-9)
    R=[]
    for c in range(0,len(idx),2000):
        I=idx[c:c+2000]; n=np.floor((e-f)[I]).astype(int)+1; ray=np.repeat(I,n); k=np.arange(len(ray))-np.repeat(np.cumsum(n)-n,n); tt=f[ray]+k
        X=o[ray]+tt[:,None]*s[ray]; m=np.all((X>lo)&(X<hi),1); X,ray,tt=X[m],ray[m],tt[m]
        if not len(X): continue
        dist,j=tree.query(X,distance_upper_bound=a.thr,workers=2); g=np.isfinite(dist)
        if not g.any(): continue
        ray,tt,dist,j=ray[g],tt[g],dist[g],j[g]; br=np.r_[True,(np.diff(ray)!=0)|(np.diff(tt)>1.5)]; grp=np.cumsum(br)-1
        order=np.lexsort((dist,grp)); first=order[np.r_[True,np.diff(grp[order])!=0]]
        R.append(np.stack([ray[first],tt[first],mid[j[first]],turn[j[first]],dist[first]],1))
    R=np.concatenate(R); same=R[1:,0]==R[:-1,0]; A,B=R[:-1][same],R[1:][same]; r=A[:,0].astype(int)
    lev=np.array([np.interp([ta,tb],t[off[q]:off[q+1]],l[off[q]:off[q+1]]) for q,ta,tb in zip(r,A[:,1],B[:,1])]); d=(lev[:,1]-lev[:,0])*np.sign(trend[r])
    zz=o[r,0]+A[:,1]*s[r,0]
    print(f'== {name}: rays near mesh {near.sum()}, used {len(idx)}, pairs of consecutive hits {len(A)}')
    out=np.stack([r,A[:,2],B[:,2],A[:,3],B[:,3],A[:,1],B[:,1],d,trend[r],zz],1); np.save(Path(__file__).parent.parent/'data'/f'hits_{name}.npy',out)
    dT=B[:,3]-A[:,3]; W=np.array([w if w is not None else np.nan for w in wraps])
    if np.isfinite(W).all():
        for (p1,p2) in sorted({(int(min(x,y)),int(max(x,y))) for x,y in zip(A[:,2],B[:,2]) if x!=y}):
            mm=((A[:,2]==p1)&(B[:,2]==p2))|((A[:,2]==p2)&(B[:,2]==p1)); sg=np.sign(B[mm,2]-A[mm,2])*np.sign(trend[r][mm]); want=(W[p2]-W[p1]); q=d[mm]*sg
            v,cn=np.unique(np.round(q),return_counts=True); print(f'  w{W[p1]:.0f}->w{W[p2]:.0f}: want {want:+.0f}, right {np.mean(np.round(q)==want):.4f} of {mm.sum()}, median {np.median(q):.2f}; counts',dict(zip(v.astype(int).tolist(),cn.tolist())))
    else:
        g=(A[:,2]==B[:,2])&(np.abs(dT-np.round(dT))<0.2)&(np.abs(np.round(dT))>=1); k=np.abs(np.round(dT[g])); q=d[g]*np.sign(trend[r][g]); 
        for w in np.unique(k)[:4]: 
            h=k==w; v,cn=np.unique(np.round(q[h]),return_counts=True); print(f'  turns {w:.0f}: right {np.mean(np.round(q[h])==w):.4f} of {h.sum()}, median {np.median(q[h]):.2f}; counts',dict(zip(v.astype(int).tolist(),cn.tolist())))
