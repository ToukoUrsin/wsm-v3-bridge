"""docs/more_scrolls.png: scan and exported passages for two further scrolls"""
import sys,numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
f,A=plt.subplots(1,4,figsize=(24,6.6),facecolor='white'); C={0:'#338ced',1:'#e76624',2:'#00a888'}
for k,(name,p) in enumerate((a.split('=') for a in sys.argv[2:])):
    d=np.load(p); z,y0,x0,n=d['meta']; R=d['rays']; e=(x0,x0+n,y0+n,y0); a,b=A[2*k],A[2*k+1]
    a.imshow(d['ct'],cmap='gray',extent=e); a.set_title(f'Scan: {name}, z {z}',loc='left',fontsize=13); b.imshow(d['band'],cmap='gray',extent=e,vmax=330); b.set_title(f'{name}: exported sheet passages',loc='left',fontsize=13)
    for i in np.unique(R[:,0]): q=R[R[:,0]==i]; b.plot(q[:,2],q[:,1],'-',c='#9c9c9c',lw=.8)
    for c in C: q=R[np.mod(R[:,3],3)==c]; b.scatter(q[:,2],q[:,1],s=15,c=C[c],edgecolors='#191919',linewidths=.4,zorder=3)
    for q in(a,b): q.set_xlim(x0,x0+n); q.set_ylim(y0+n,y0); q.set_xticks([]); q.set_yticks([])
plt.tight_layout(); plt.savefig(sys.argv[1],dpi=70,facecolor='white')
