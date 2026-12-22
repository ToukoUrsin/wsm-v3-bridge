"""README figure: python figure.py fig.npz pairs_samerays.csv pairs_ownrays.csv out.png"""
import sys,csv,numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'text.color':'#191919','axes.labelcolor':'#666666','xtick.color':'#666666','ytick.color':'#191919'})
d=np.load(sys.argv[1]); z,y0,x0,n=d['meta']; R=d['rays']; e=(x0,x0+n,y0+n,y0)
f=plt.figure(figsize=(17,7.2),facecolor='white'); G=f.add_gridspec(1,4,width_ratios=[1,1,.2,.8],wspace=.05,left=.035,right=.985,top=.86,bottom=.09)
a=f.add_subplot(G[0]); a.imshow(d['ct'],cmap='gray',extent=e); a.set_title('Scan: PHerc0358, z %d'%z,loc='left',fontsize=12)
b=f.add_subplot(G[1]); b.imshow(d['band'],cmap='gray',extent=e,vmax=330)
for i in np.unique(R[:,0]):
    q=R[R[:,0]==i]; b.plot(q[:,2],q[:,1],'-',c='#9c9c9c',lw=.8)
C={0:'#338ced',1:'#e76624',2:'#00a888'}
for k in C: q=R[np.mod(R[:,3],3)==k]; b.scatter(q[:,2],q[:,1],s=15,c=C[k],edgecolors='#191919',linewidths=.4,zorder=3)
b.set_title('v3 through the exporter: one dot per sheet passage',loc='left',fontsize=12)
b.text(0,-.06,'The three colours follow each other from winding to winding. Rays laid in this slice for display.',transform=b.transAxes,fontsize=9.5,color='#666666')
for q in(a,b): q.set_xlim(x0,x0+n); q.set_ylim(y0+n,y0); q.set_xticks([]); q.set_yticks([])
c=f.add_subplot(G[3]); rng=np.random.default_rng(0); rows=[]; heads=[]
for file,key,head in((sys.argv[2],'v3_same_rays_d','Same rays'),(sys.argv[3],'v3_own_rays_d','Own rays, no fit needed')):
    r=list(csv.DictReader(open(file))); g=lambda k:np.array([float(x[k]) for x in r]); w=g('human'); p,v=g('published_d'),g(key); m=~np.isnan(p)&~np.isnan(v); heads.append(f'{head}: {m.sum():,} pairs')
    u,inv=np.unique(np.array([x['collection'] for x in r]),return_inverse=True); D=[np.bincount(rng.integers(0,len(u),len(u)),minlength=len(u))[inv]*m for _ in range(4000)]
    for name,x,col in(('Published store',p,'#f47230'),('v3 store',v,'#257de0')):
        o=np.round(x)==w; rows.append((name,100*o[m].mean(),np.percentile([100*(k*o).sum()/k.sum() for k in D],[2.5,97.5]),col))
Y=[3.3,2.7,1.3,.7]
for h,yy in zip(heads,(3.85,1.85)): c.text(92,yy,h,fontsize=11,color='#666666')
for yy,(name,s,ci,col) in zip(Y,rows):
    c.plot(ci,[yy]*2,c=col,lw=2); c.scatter([s],[yy],s=80,c=col,zorder=3,edgecolors='white',linewidths=2); c.text(ci[1]+.12,yy,'%.1f %%'%s,va='center',fontsize=12,color='#191919')
c.axvline(97,c='#666666',lw=1,ls=(0,(3,3))); c.text(97.08,.12,'bar we set\nbeforehand',fontsize=9.5,color='#666666'); c.set_ylim(0,4.2); c.set_xlim(92,98.4); c.set_yticks(Y,[q[0] for q in rows]); c.set_xlabel('right winding step, % of pairs (line: 95 % interval)'); c.xaxis.grid(True,c='#e6e6e6',lw=.8); c.set_axisbelow(True); c.tick_params(length=0)
for q in c.spines.values(): q.set_visible(False)
c.set_title('Check on PHercParis4, public human pairs',loc='left',fontsize=12)
f.suptitle('Winding inference for scrolls that had none, level with the published store on human pairs',x=.035,ha='left',fontsize=15,fontweight='bold')
f.savefig(sys.argv[4],dpi=110,facecolor='white')
