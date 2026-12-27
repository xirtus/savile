"""Widths up each flat piece, and how much wider than the body the worn cloth is, height by height.
  python3 tools/cloth_against_body.py CM_PER_UV GARMENT_WITH_BODY.glb   (CM_PER_UV is printed by flat_pieces.py)"""
import sys
from flat_pieces import load
import numpy as np
def isl(P,T,U):
    par=np.arange(len(P))
    def fd(x):
        while par[x]!=x: par[x]=par[par[x]];x=par[x]
        return x
    k={}
    for i in range(len(P)):
        q=(tuple(np.round(U[i],4)),tuple(np.round(P[i],2)));k.setdefault(q,i);par[fd(i)]=fd(k[q])
    for t in T: par[fd(t[0])]=fd(t[1]);par[fd(t[1])]=fd(t[2])
    return np.array([fd(i) for i in range(len(P))])
def ring(P,T,y,ok):
    s=[]
    for t in T:
        p=P[t]
        for a,b in((0,1),(1,2),(2,0)):
            if (p[a][1]>y)!=(p[b][1]>y):
                q=p[a]+(p[b]-p[a])*(y-p[a][1])/(p[b][1]-p[a][1])
                if ok(q):s.append((q[0],q[2]))
    if len(s)<6:return 0
    s=sorted(set(s))
    def h(it):
        o=[]
        for q in it:
            while len(o)>1 and (o[-1][0]-o[-2][0])*(q[1]-o[-1][1])-(o[-1][1]-o[-2][1])*(q[0]-o[-1][0])<=0:o.pop()
            o.append(q)
        return sum(np.hypot(o[i+1][0]-o[i][0],o[i+1][1]-o[i][1]) for i in range(len(o)-1))
    return h(s)+h(s[::-1])
for f,sc in ((sys.argv[2],float(sys.argv[1])),):
    M=load(f);g=[m for m in M if m[3] is not None][0];b=[m for m in M if m is not g][0]
    _,P,T,U=g
    r=isl(P,T,U);A=np.linalg.norm(np.cross(P[T[:,1]]-P[T[:,0]],P[T[:,2]]-P[T[:,0]]),axis=1)
    print('==',f)
    big=sorted(set(r),key=lambda i:-A[r[T[:,0]]==i].sum())[:8]
    for i in big:
        m=r==i;p=P[m]; 
        if abs(p[:,0].mean())>2 and p[:,0].mean()<0:continue
        u=U[m]*sc; ax=1 if np.ptp(u[:,1])>np.ptp(u[:,0]) else 0
        # orient so up is worn up
        s=np.sign(np.corrcoef(u[:,ax],p[:,1])[0,1]);v=u[:,ax]*s;v-=v.min();w=u[:,1-ax]
        print(' piece z',round(p[:,2].mean(),1),'flat',np.round([np.ptp(w),v.max()],1),'worn y',np.round([p[:,1].min(),p[:,1].max()],0))
        print('   h: left right width',end=' ')
        tt=T[r[T[:,0]]==i];uu=np.stack([U[:,1-ax]*sc,U[:,ax]*sc*s],1);lo=(U[m][:,ax]*sc*s).min();cx=w.min()
        for y in np.linspace(1,v.max()-.5,22):
            x=[]
            for t in tt:
                q=uu[t];q=q-[cx,lo]
                for a,c in((0,1),(1,2),(2,0)):
                    if (q[a][1]>y)!=(q[c][1]>y):x.append(q[a][0]+(q[c][0]-q[a][0])*(y-q[a][1])/(q[c][1]-q[a][1]))
            if x:print(f'{y:.0f}:{min(x):.1f}-{max(x):.1f}={max(x)-min(x):.1f}',end=' ')
        print()
    _,Q,S,_=b
    print(' worn vs body, whole girth above the crotch, one leg below')
    for y in range(20,150,5):
        leg=y<78;ok=(lambda q:q[0]>0.0) if leg else (lambda q:abs(q[0])<21)
        a,c=ring(P,T,y,ok),ring(Q,S,y,ok)
        if a and c:print(f'  {y}: {a:.1f}/{c:.1f}={a/c-1:+.2f}',end='')
    print()
