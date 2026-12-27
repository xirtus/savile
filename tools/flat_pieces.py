"""Flat pieces of a garment model (.glb) from its UVs: size of each, stretch flat against worn, outline picture.
  python3 tools/flat_pieces.py OUT.jpg GARMENT.glb ...   (needs numpy, pillow; keep the models out of this repository)"""
import sys,json,struct,numpy as np
from PIL import Image,ImageDraw
def load(f):
    b=open(f,'rb').read(); n=struct.unpack('<I',b[12:16])[0]; j=json.loads(b[20:20+n]); B=b[28+n:]
    T={5126:'f4',5125:'u4',5123:'u2',5121:'u1'};N={'SCALAR':1,'VEC2':2,'VEC3':3,'VEC4':4}
    def acc(i):
        a=j['accessors'][i];v=j['bufferViews'][a['bufferView']];o=v.get('byteOffset',0)+a.get('byteOffset',0);t=np.dtype('<'+T[a['componentType']]);k=N[a['type']]
        st=v.get('byteStride',t.itemsize*k)
        if st==t.itemsize*k:return np.frombuffer(B,t,a['count']*k,o).reshape(-1,k)
        return np.stack([np.frombuffer(B,t,k,o+st*i) for i in range(a['count'])])
    out=[]
    for m in j['meshes']:
        for p in m['primitives']:
            a=p['attributes'];out.append((m['name'],acc(a['POSITION']).astype(float),acc(p['indices']).reshape(-1,3).astype(int),acc(a['TEXCOORD_0']).astype(float) if 'TEXCOORD_0' in a else None))
    return out
if __name__=='__main__':
  ims=[]
  for f in sys.argv[2:]:
    for name,P,T,U in load(f):
        if U is None: continue
        # islands
        par=list(range(len(P)))
        def fd(x):
            while par[x]!=x: par[x]=par[par[x]];x=par[x]
            return x
        key={};
        for i,u in enumerate(np.round(U,5)):
            k=tuple(u)+tuple(np.round(P[i],3)); key.setdefault(k,i); par[fd(i)]=fd(key[k])
        for t in T: par[fd(t[0])]=fd(t[1]);par[fd(t[1])]=fd(t[2])
        r=np.array([fd(i) for i in range(len(P))]);A3=np.linalg.norm(np.cross(P[T[:,1]]-P[T[:,0]],P[T[:,2]]-P[T[:,0]]),axis=1)/2
        u=U[T];d1=u[:,1]-u[:,0];d2=u[:,2]-u[:,0];A2=np.abs(d1[:,0]*d2[:,1]-d1[:,1]*d2[:,0])/2
        s=np.sqrt(A3.sum()/A2.sum()); ratio=A2*s*s/np.maximum(A3,1e-9)
        w=A3/A3.sum();o=np.argsort(ratio);c=np.cumsum(w[o]);q=[ratio[o][np.searchsorted(c,x)] for x in(.05,.25,.5,.75,.95)]
        print(name,'islands',len(set(r)),'cm per uv',round(s,1),'flat/worn area 5,25,50,75,95%',np.round(q,2))
        big=sorted(set(r),key=lambda i:-A3[r[T[:,0]]==i].sum())[:14]
        for i in big:
            m=r==i;print('   ',np.count_nonzero(m),'area',int(A3[r[T[:,0]]==i].sum()),'flat cm',np.round((U[m].max(0)-U[m].min(0))*s,1),'worn',np.round(P[m].min(0),0),np.round(P[m].max(0),0))
        im=Image.new('RGB',(800,800),'white');d=ImageDraw.Draw(im);L=U.min(0);H=(U.max(0)-L).max()
        E={}
        for t in T:
            for k in range(3):
                e=(key[tuple(np.round(U[t[k]],5))+tuple(np.round(P[t[k]],3))],key[tuple(np.round(U[t[(k+1)%3]],5))+tuple(np.round(P[t[(k+1)%3]],3))]);e=(min(e),max(e));E[e]=E.get(e,0)+1
        for (a,b),n in E.items():
            if n==1:
                x=(U[a]-L)/H*790+5;y=(U[b]-L)/H*790+5;d.line([tuple(x),tuple(y)],fill='navy')
        d.text((8,8),name,fill='red');ims.append(im)
  o=Image.new('RGB',(800*min(3,len(ims)),800*((len(ims)+2)//3)),'white')
  for i,m in enumerate(ims):o.paste(m,(800*(i%3),800*(i//3)))
  o.save(sys.argv[1],quality=88)
