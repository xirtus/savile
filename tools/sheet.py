"""Front and back of many garment models on one sheet.  python3 tools/sheet.py OUT.jpg A.glb B.glb ..."""
import json,struct,glob,io,sys,os,numpy as np
from PIL import Image,ImageDraw
CT={5121:'u1',5123:'<u2',5125:'<u4',5126:'<f4'}; N={'SCALAR':1,'VEC2':2,'VEC3':3,'VEC4':4}
def one(path,h=520,w=430):
    b=open(path,'rb').read(); l=struct.unpack('<I',b[12:16])[0]; J=json.loads(b[20:20+l]); B=b[20+l+8:]
    ext=J.get('extensionsRequired',[])
    if any('draco' in e or 'meshopt' in e for e in ext): print(path,ext); return None
    def acc(i):
        a=J['accessors'][i]; v=J['bufferViews'][a['bufferView']]; o=v.get('byteOffset',0)+a.get('byteOffset',0); n=N[a['type']]; t=np.dtype(CT[a['componentType']]); st=v.get('byteStride',t.itemsize*n)
        if st==t.itemsize*n: return np.frombuffer(B,t,a['count']*n,o).reshape(-1,n)
        r=np.frombuffer(B,'u1',st*(a['count']-1)+t.itemsize*n,o); ix=np.arange(a['count'])[:,None]*st+np.arange(t.itemsize*n); return r[ix].copy().view(t).reshape(-1,n)
    P=[];C=[];S=[];F=0; rng=np.random.default_rng(1)
    for m in J['meshes']:
        for p in m['primitives']:
            v=acc(p['attributes']['POSITION']).astype('f4'); f=acc(p['indices']).reshape(-1,3).astype(int); F+=len(f)
            mat=J['materials'][p.get('material',0)].get('pbrMetallicRoughness',{}); tex=mat.get('baseColorTexture'); 
            a=v[f[:,0]];e1=v[f[:,1]]-a;e2=v[f[:,2]]-a; nr=np.cross(e1,e2); ar=np.linalg.norm(nr,axis=1)
            k=rng.choice(len(f),1500000,p=ar/ar.sum()); r=rng.random((len(k),2)).astype('f4'); fl=r.sum(1)>1; r[fl]=1-r[fl]
            P.append(a[k]+e1[k]*r[:,:1]+e2[k]*r[:,1:]); S.append(nr[k]/np.maximum(ar[k],1e-12)[:,None])
            if tex:
                uv=acc(p['attributes']['TEXCOORD_0']); q=uv[f[k]]; q=q[:,0]+(q[:,1]-q[:,0])*r[:,:1]+(q[:,2]-q[:,0])*r[:,1:]
                t=J['textures'][tex['index']]; si=t.get('source',t.get('extensions',{}).get('EXT_texture_webp',{}).get('source')); im=J['images'][si]; bv=J['bufferViews'][im['bufferView']]
                T=np.asarray(Image.open(io.BytesIO(B[bv.get('byteOffset',0):][:bv['byteLength']])).convert('RGB')); y=(q[:,1]%1*T.shape[0]).astype(int)%T.shape[0]; x=(q[:,0]%1*T.shape[1]).astype(int)%T.shape[1]; C.append(T[y,x])
            else: C.append(np.full((len(k),3),170,'u1'))
    P=np.concatenate(P);C=np.concatenate(C);S=np.concatenate(S); lo,hi=P.min(0),P.max(0); s=min((h-40)/(hi[1]-lo[1]),(w-20)/max(hi[0]-lo[0],hi[2]-lo[2])); c=(lo+hi)/2
    out=Image.new('RGB',(2*w,h),(60,64,74))
    for i,g in enumerate((1,-1)):
        x=((P[:,0]-c[0])*g*s+w/2).astype(int); y=(h/2+10-(P[:,1]-c[1])*s).astype(int); z=P[:,2]*g; o=np.argsort(z); L=S@np.array([-.35*g,.5,.8*g]); lit=(.45+.65*abs(L))[:,None]
        I=np.full((h,w,3),(60,64,74),'u1'); ok=(x>=0)&(x<w)&(y>=0)&(y<h); o=o[ok[o]]; I[y[o],x[o]]=np.clip(C[o]*lit[o],0,255).astype('u1'); out.paste(Image.fromarray(I),(i*w,0))
    ImageDraw.Draw(out).text((6,4),os.path.basename(path)[:44]+'  %d tris'%F,fill='white'); return out
L=sys.argv[2:]
I=[]
for p in L:
    try: i=one(p)
    except Exception as e: print(p,repr(e)); continue
    if i: I.append(i)
W=Image.new('RGB',(3*860,((len(I)+2)//3)*520))
for k,i in enumerate(I): W.paste(i,(k%3*860,k//3*520))
W.save(sys.argv[1],quality=88)
