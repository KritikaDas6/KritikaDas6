import numpy as np, cv2, math
from PIL import Image, ImageDraw, ImageFont
from pathlib import Path
OUT=Path(__file__).parent
W,H=1080,360
# One persistent 3D mesh, Y is vertical. Each frame rotates the mesh about Y.
faces=[]; colors=[]
def surface(fn, nu,nv,color):
    u,v=np.meshgrid(np.linspace(0,1,nu+1),np.linspace(0,1,nv+1),indexing='ij')
    p=fn(u,v)
    q=np.stack([p[:-1,:-1],p[1:,:-1],p[1:,1:],p[:-1,1:]],axis=2).reshape(-1,4,3)
    faces.extend(q); colors.extend(np.broadcast_to(color,(len(q),3)))
def tube(fn,rad,color,n=30,m=12):
    def f(u,v):
        c=fn(u); d=fn(np.minimum(u+.001,1))-fn(np.maximum(u-.001,0)); d/=np.maximum(np.linalg.norm(d,axis=-1,keepdims=True),1e-9)
        ref=np.broadcast_to([0,0,1],d.shape); a=np.cross(d,ref); a/=np.maximum(np.linalg.norm(a,axis=-1,keepdims=True),1e-9); b=np.cross(d,a)
        r=rad(u) if callable(rad) else np.full_like(u,rad)
        return c+r[...,None]*(a*np.cos(v[...,None]*2*np.pi)+b*np.sin(v[...,None]*2*np.pi))
    surface(f,n,m,color)
def xyz(x,y,z): return np.stack(np.broadcast_arrays(x,y,z),axis=-1)
def ellipsoid(center,r,color):
    surface(lambda u,v:xyz(center[0]+r[0]*np.sin(np.pi*u)*np.cos(2*np.pi*v),center[1]+r[1]*np.cos(np.pi*u),center[2]+r[2]*np.sin(np.pi*u)*np.sin(2*np.pi*v)),16,20,color)
# Stalk and ovary
tube(lambda t:xyz(.05+.13*t,1.38+.35*t,.04*t),.033,[125,122,63],16,12)
ellipsoid([.05,1.23,0],[.115,.23,.11],[119,146,55])
tube(lambda t:xyz(.05*(1-t),1.15-.64*t,0*t),lambda t:.105+.1*t,[221,39,77],28,24)
# Purple overlapping corolla petals. Curved bell, with a rolled edge.
for k in range(4):
    a=k*np.pi/2+np.pi/4
    def petal(u,v,a=a):
        s=2*v-1; angle=a+s*(.16+.67*np.sin(np.pi*u*.83)); r=.13+.48*np.sin(u*np.pi*.65)-.10*u*u + .085*(1-s*s)*np.sin(np.pi*u); y=.54-.93*u+.12*s*s*u+.075*np.cos(s*np.pi)*u**5
        return xyz(r*np.cos(angle),y,r*np.sin(angle))
    surface(petal,28,24,[159,22,117])
# Four pink sepals, tapering and sweeping outward and upward
for k in range(4):
    a=k*np.pi/2
    def sepal(u,v,a=a):
        s=2*v-1; r=.13+1.08*u; width=.30*np.sin(np.pi*u)**.72+.035*(1-u); y=.57-.20*np.sin(np.pi*u)+.64*u**4+.13*s*s*np.sin(np.pi*u); w=width*s
        return xyz(r*np.cos(a)-w*np.sin(a),y,r*np.sin(a)+w*np.cos(a))
    surface(sepal,32,20,[233,40,79])
# hanging filaments and anthers
for k in range(8):
    a=k*np.pi/4+.2; end=-1.28-.12*np.sin(k*2.1); r=.20+.16*(k%3)/2
    def stem(t,a=a,end=end,r=r):
        rr=.08+r*t**1.4; return xyz(rr*np.cos(a),-.17+(end+.17)*t,rr*np.sin(a))
    tube(stem,.016,[230,78,127],24,8); c=stem(np.array(1.)); ellipsoid(c,[.043,.079,.041],[155,69,94])
tube(lambda t:xyz(.045*t,-.25-1.26*t,.08*t),.019,[236,99,144],28,10)
ellipsoid([.045,-1.51,.08],[.047,.063,.047],[230,174,100])
F=np.array(faces); C=np.array(colors,dtype=float)
# Fixed, light sunset backdrop, with perspective room grid throughout.
y,x=np.mgrid[0:H,0:W]; t=x/(W-1); q=y/(H-1)
a=np.array([255,248,235]); b=np.array([235,184,206]); bg=a[None,None,:]*(1-t[...,None])+b[None,None,:]*t[...,None]; glow=np.exp(-((t-.53)**2/.12+(q-.29)**2/.9)); bg=bg*(1-.24*glow[...,None])+np.array([255,174,137])*.24*glow[...,None]; bg=np.uint8(bg)
im=Image.fromarray(bg); overlay=Image.new('RGBA',(W,H)); d=ImageDraw.Draw(overlay); vx,vy=825,180
for s in [0.13,.24,.40,.66,1.08,1.7,2.7,4.2]:
    dx,dy=345*s,180*s; d.rectangle((vx-dx,vy-dy,vx+dx,vy+dy),outline=(255,255,255,137),width=1)
for xx,yy in [(0,0),(0,H),(W,0),(W,H),(0,90),(0,270),(W,90),(W,270),(300,0),(520,0),(825,0),(300,H),(520,H),(825,H)]: d.line((xx,yy,vx,vy),fill=(255,255,255,126),width=1)
im=Image.alpha_composite(im.convert('RGBA'),overlay).convert('RGB'); d=ImageDraw.Draw(im)
font='/usr/share/fonts/truetype/lato/Lato-Regular.ttf'; bold='/usr/share/fonts/truetype/lato/Lato-Heavy.ttf'; mono='/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf'
def f(p,s):return ImageFont.truetype(p,s)
d.text((54,53),'C R E A T I N G  B E Y O N D  T H E  S C R E E N',font=f(mono,13),fill='#926674')
d.text((50,89),'Kritika Das',font=f(bold,76),fill='#422b40');d.rounded_rectangle((55,177,192,182),3,fill='#da8d99')
d.text((55,202),'Computer Science @ UC Berkeley',font=f(font,29),fill='#563d50')
d.rounded_rectangle((55,260,449,299),radius=19,fill='#fff2e7');d.ellipse((69,275,77,283),fill='#e98e70');d.text((88,270),'Software Engineer · Builder · Creator',font=f(mono,15),fill='#563d50')
base=np.array(im)
# Smooth normals from face geometry, double-sided petals. Orthographic camera with slight elevation.
frames=[]; N=72
for i in range(N):
    ang=2*np.pi*i/N; ca,sa=np.cos(ang),np.sin(ang); R=np.array([[ca,0,sa],[0,1,0],[-sa,0,ca]])
    P=F@R.T; elev=.10; ce,se=np.cos(elev),np.sin(elev); P=P@np.array([[1,0,0],[0,ce,-se],[0,se,ce]]).T
    normals=np.cross(P[:,1]-P[:,0],P[:,3]-P[:,0]); normals/=np.maximum(np.linalg.norm(normals,axis=1,keepdims=True),1e-10); normals*=np.where(normals[:,2:3]<0,-1,1)
    light=np.array([-.48,.65,.59]); light/=np.linalg.norm(light); diffuse=np.maximum(0,normals@light); half=light+np.array([0,0,1]);half/=np.linalg.norm(half); spec=np.maximum(0,normals@half)**19
    shade=.46+.66*diffuse; col=np.clip(C*shade[:,None]+spec[:,None]*62+np.array([13,3,8]),0,255).astype('uint8')
    # 2x antialias locally; depth sorted faces in a fixed view.
    S=2; scale=88*S; screen=np.round(np.stack([P[:,:,0]*scale+170*S,-P[:,:,1]*scale+177*S],axis=-1)).astype('int32'); local=np.zeros((H*S,340*S,3),np.uint8); mask=np.zeros((H*S,340*S),np.uint8)
    for j in np.argsort(P[:,:,2].mean(axis=1)):
        cv2.fillConvexPoly(local,screen[j],tuple(map(int,col[j])),lineType=cv2.LINE_8);cv2.fillConvexPoly(mask,screen[j],255,lineType=cv2.LINE_8)
    local=cv2.resize(local,(340,H),interpolation=cv2.INTER_AREA); mask=cv2.resize(mask,(340,H),interpolation=cv2.INTER_AREA).astype(float)/255
    out=base.copy(); crop=out[:,655:995]; crop[:]=np.uint8(np.clip(local+crop*(1-mask[...,None]),0,255)); frames.append(Image.fromarray(out))
    if i%18==0: print(i,flush=True)
frames[0].save(OUT/'banner-preview.png'); frames[0].save(OUT/'banner.gif',save_all=True,append_images=frames[1:],duration=65,loop=0,disposal=1,optimize=True)
