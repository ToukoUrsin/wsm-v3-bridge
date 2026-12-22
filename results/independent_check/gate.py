"""Own numpy copy of villa's shell rule (fit_spiral.ShellPolarMap + winding_supervision), main adbc99aab."""
import numpy as np,json,sys,tifffile
from pathlib import Path
from scipy import ndimage as N
sh,store,umb,z0,z1=sys.argv[1],Path(sys.argv[2]),sys.argv[3],int(sys.argv[4]),int(sys.argv[5])
u=json.load(open(umb)); P=(u.get('control_points') or u.get('points')) if isinstance(u,dict) else u
U=np.array(sorted((q['z'],q['y'],q['x']) if isinstance(q,dict) else (q[2],q[1],q[0]) for q in P),float); cen=lambda z:(np.interp(z,U[:,0],U[:,1]),np.interp(z,U[:,0],U[:,2]))
x,y,z=[tifffile.imread(f'{sh}/{k}.tif').astype(float) for k in 'xyz']; m=(x>0)&(y>0)&(z>0); x,y,z=x[m],y[m],z[m]
rows=np.unique(np.round(z)); print('median distance between shell rows',np.median(np.diff(rows)))
a,b=z0-160,z1+160; k=(z>=a)&(z<=b); x,y,z=x[k],y[k],z[k]; cy,cx=cen(z); th=np.arctan2(y-cy,x-cx)%(2*np.pi); r=np.hypot(y-cy,x-cx)
nz=b-a+1; S=np.zeros((nz,720)); C=np.zeros((nz,720)); zi=np.rint(z-a).astype(int).clip(0,nz-1); ti=np.floor(th/(2*np.pi)*720).astype(int)%720; np.add.at(S,(zi,ti),r); np.add.at(C,(zi,ti),1)
v=C>0; print(f'occupied {v.mean():.1%}'); R=np.where(v,S/np.maximum(C,1),0); idx=N.distance_transform_edt(~np.tile(v,(1,3)),return_distances=False,return_indices=True); F=np.tile(R,(1,3))[idx[0],idx[1]]
F=N.gaussian_filter(F,(4,1),mode=('nearest','wrap'))[:,720:1440]; Q=N.gaussian_filter(v.astype(np.float32),(4,1),mode=('nearest','wrap')); Q/=Q.max()
man=json.load(open(store/'manifest.json')); L=lambda n:[np.load(store/s['name']/(n+'.npy')) for s in man['shards']]
o=np.concatenate(L('ray_origin_zyx')).astype(float); s=np.concatenate(L('ray_step_zyx')).astype(float); t=np.concatenate(L('crossing_t')).astype(float); n=np.concatenate([np.diff(q) for q in L('crossing_offsets')]); off=np.r_[0,np.cumsum(n)]
za=o[:,0]+t[off[:-1]]*s[:,0]; zb=o[:,0]+t[off[1:]-1]*s[:,0]; el=np.flatnonzero((n>=4)&(np.maximum(za,zb)>=z0)&(np.minimum(za,zb)<z1)); g=np.random.default_rng(3); q=g.choice(el,200000)
sep=3+np.floor(g.random(len(q))*(np.minimum(n[q]-1,15)-2)).astype(int); st=np.floor(g.random(len(q))*(n[q]-sep)).astype(int); X=o[q,None]+t[off[q][:,None]+np.stack([st,st+sep],1)][...,None]*s[q,None]
cy,cx=cen(X[...,0]); th=np.arctan2(X[...,1]-cy,X[...,2]-cx)%(2*np.pi); rr=np.hypot(X[...,1]-cy,X[...,2]-cx)
W=lambda A:N.map_coordinates(np.c_[A,A[:,:1]],[X[...,0]-a,th/(2*np.pi)*720],order=1,mode='nearest'); inz=(X[...,0]>=a)&(X[...,0]<=b); fz=((X[...,0]>=z0)&(X[...,0]<z1)).all(1)
for c in (.25,0.):
    use=(inz&(W(Q)>=c)&(rr<=W(F))).all(1); print(f'shell_min_confidence {c}: used {use.mean():.1%} of relative pairs (inside the fit window only: {use[fz].mean():.1%})')
