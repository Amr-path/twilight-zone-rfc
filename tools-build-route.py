import numpy as np, json, warnings
warnings.filterwarnings('ignore')
from PIL import Image, ImageDraw
from scipy import ndimage as ndi
from skimage.morphology import skeletonize
m=np.array(Image.open('mask.png'))>0
lab,n=ndi.label(m);sizes=ndi.sum(m,lab,range(1,n+1));m=lab==(np.argmax(sizes)+1)
sk=skeletonize(m)
N8=[(-1,-1),(-1,0),(-1,1),(0,-1),(0,1),(1,-1),(1,0),(1,1)]
def build(sk):
    pts=set(zip(*np.nonzero(sk)))
    nb=lambda p:[(p[0]+a,p[1]+b) for a,b in N8 if (p[0]+a,p[1]+b) in pts]
    nodes=[p for p in pts if len(nb(p))!=2]
    nodeset=set(nodes);nid={};clusters=[]
    for p in nodes:
        if p in nid:continue
        stack=[p];cid=len(clusters);cl=[]
        while stack:
            q=stack.pop()
            if q in nid:continue
            nid[q]=cid;cl.append(q)
            stack+=[r for r in nb(q) if r in nodeset and r not in nid]
        clusters.append(cl)
    centers=[tuple(np.mean(c,axis=0)) for c in clusters]
    edges=[];visited=set()
    for p in nodes:
        for q in nb(p):
            if q in nodeset or (p,q) in visited:continue
            path=[p,q];prev=p;cur=q;seen={p,q}
            while cur not in nodeset:
                nx=[r for r in nb(cur) if r not in seen]
                if not nx:break
                # prefer node pixels
                nn=[r for r in nx if r in nodeset]
                prev,cur=cur,(nn[0] if nn else nx[0]);path.append(cur);seen.add(cur)
            if cur in nodeset:
                visited.add((cur,path[-2]))
                edges.append([nid[p],nid[cur],path])
            else:
                edges.append([nid[p],None,path])
    return centers,edges
centers,edges=build(sk)
for it in range(5):
    cnt={}
    for a,b,p in edges:
        cnt[a]=cnt.get(a,0)+1
        if b is not None:cnt[b]=cnt.get(b,0)+1
    changed=False
    for a,b,p in edges:
        spur=(b is None) or cnt.get(a,0)==1 or cnt.get(b,0)==1
        if spur and len(p)<30:
            for (y,x) in p[1:-1] if b is not None else p[1:]: sk[y,x]=False
            if cnt.get(a,0)==1: sk[p[0]]=False
            if b is not None and cnt.get(b,0)==1: sk[p[-1]]=False
            changed=True
    sk=skeletonize(sk)
    lab,n=ndi.label(sk,structure=np.ones((3,3)));sizes=ndi.sum(sk,lab,range(1,n+1));sk=lab==(np.argmax(sizes)+1)
    centers,edges=build(sk)
    print('it',it,len(centers),len(edges))
    if not changed:break
def rdp(pts,eps):
    if len(pts)<3:return pts
    ax,ay=pts[0];bx,by=pts[-1];dx,dy=bx-ax,by-ay;L=np.hypot(dx,dy)
    ds=[abs(dx*(y-ay)-dy*(x-ax))/L if L else np.hypot(x-ax,y-ay) for x,y in pts]
    i=int(np.argmax(ds))
    if ds[i]>eps:return rdp(pts[:i+1],eps)[:-1]+rdp(pts[i:],eps)
    return [pts[0],pts[-1]]
nodes=[[round(float(c[1]),1),round(float(c[0]),1)] for c in centers]
out=[];seen=set()
for a,b,p in edges:
    if b is None:continue
    xy=[(int(x),int(y)) for y,x in p]
    key=tuple(sorted([xy[1],xy[-2]]))+(min(a,b),max(a,b))
    if key in seen:continue
    seen.add(key)
    xy=rdp(xy,1.5)
    pts=[nodes[a]]+[[float(x),float(y)] for x,y in xy[1:-1]]+[nodes[b]]
    if a==b and len(pts)<6:continue
    out.append([a,b,pts])
used=sorted({e[0] for e in out}|{e[1] for e in out});remap={o:i for i,o in enumerate(used)}
G={'n':[nodes[o] for o in used],'e':[[remap[a],remap[b],p] for a,b,p in out]}
print('final nodes',len(G['n']),'edges',len(G['e']),'pts',sum(len(e[2]) for e in G['e']))
json.dump(G,open('route.json','w'),separators=(',',':'))
im=Image.open('/mnt/user-data/uploads/71a93025-image.jpg').convert('RGB');d=ImageDraw.Draw(im)
for i,(a,b,p) in enumerate(G['e']):
    d.line([tuple(q) for q in p],fill=(0,0,255),width=3)
    mx,my=p[len(p)//2];d.text((mx+3,my),str(i),fill=(0,120,0))
for i,(x,y) in enumerate(G['n']):d.ellipse([x-4,y-4,x+4,y+4],fill=(255,0,200));d.text((x+5,y-12),str(i),fill=(200,0,0))
im.save('graph.png')
