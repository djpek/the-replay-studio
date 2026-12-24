# What hands, gloves, cloths and cables leave on Alcantara: each stroke lays the nap its own way, over whatever was there.
import cairocffi as C, numpy as np, random, math, cv2
N=2048; MM=N/1200.0                       # the picture is 1.2 m wide
random.seed(29); np.random.seed(29)
s=C.ImageSurface(C.FORMAT_ARGB32,N,N); g=C.Context(s)
g.set_source_rgb(.5,.5,.5); g.paint(); g.set_line_cap(C.LINE_CAP_BUTT)
def bez(p,t): 
    a,b,c,d=p; u=1-t
    return (u**3*a[0]+3*u*u*t*b[0]+3*u*t*t*c[0]+t**3*d[0], u**3*a[1]+3*u*u*t*b[1]+3*u*t*t*c[1]+t**3*d[1])
def stroke(x,y,ang,L,bend,w,v,op,fray=.25):
    """x,y start (mm), direction, length, sideways bend, width (mm), lightness, how firmly"""
    dx,dy=math.cos(ang),math.sin(ang); nx,ny=-dy,dx
    p=[(x,y),(x+dx*L/3+nx*bend,y+dy*L/3+ny*bend),(x+dx*L*2/3+nx*bend,y+dy*L*2/3+ny*bend),(x+dx*L,y+dy*L)]
    pts=[bez(p,i/60) for i in range(61)]
    nrm=[]
    for i in range(61):
        a=pts[max(i-1,0)]; b=pts[min(i+1,60)]; d=math.hypot(b[0]-a[0],b[1]-a[1]) or 1
        nrm.append((-(b[1]-a[1])/d,(b[0]-a[0])/d))
    n=max(3,int(w/0.9)); walk=0
    for k in range(n):                                  # fibres side by side, each its own shade and length
        o=(k/(n-1)-.5)*w; walk=.8*walk+random.gauss(0,.025)
        edge=1-abs(2*k/(n-1)-1)**6
        e0=int(random.random()*4+ (1-math.sqrt(max(0,1-(2*k/(n-1)-1)**2)))*w*.5/L*60)
        e1=60-int(random.random()**2*60*fray)
        c=min(1,max(0,v+walk+(0.05 if v>.5 else -.05)*(1 if k in(0,n-1) else 0)))
        for ox,oy in ((-N/MM,0),(0,0),(N/MM,0),(0,-N/MM),(0,N/MM)):
            if not(-200<x+ox<1400 and -200<y+oy<1400): continue
            for j0,j1,al in ((e0,max(e0+1,e1-12),1),(max(e0+1,e1-12),max(e0+2,e1-6),.66),(max(e0+2,e1-6),e1,.33)):
                if j1<=j0: continue
                g.set_source_rgba(c,c,c,op*al*(.5+.5*edge)); g.set_line_width(1.25*MM)
                for j in range(j0,j1+1):
                    q=pts[min(j,60)]; m=nrm[min(j,60)]
                    X,Y=(q[0]+m[0]*o+ox)*MM,(q[1]+m[1]*o+oy)*MM
                    (g.move_to if j==j0 else g.line_to)(X,Y)
                g.stroke()
R=random.random; U=random.uniform
def shade(a): return .5+(a if R()<.5 else -a)
for i in range(16):                                     # wiped down with a cloth / the side of a hand
    stroke(U(0,1200),U(0,1200),U(-.5,.5)+(math.pi if R()<.5 else 0),U(300,650),U(-110,110),U(55,95),shade(U(.07,.16)),.8)
for i in range(26):                                     # fingers of one hand, dragged together
    x,y,a,L,b=U(0,1200),U(0,1200),U(0,2*math.pi),U(60,220),U(-40,40); v=shade(U(.14,.3))
    for f in range(random.choice((2,3,4,4))):
        h=f*U(19,23)
        stroke(x-math.sin(a)*h+U(-9,9),y+math.cos(a)*h+U(-9,9),a+f*.03,L*U(.75,1.1),b,U(11,15),v+U(-.03,.03),.8)
for i in range(34):                                     # one finger
    stroke(U(0,1200),U(0,1200),U(0,2*math.pi),U(50,260),U(-60,60),U(10,15),shade(U(.15,.33)),.85)
for i in range(22):                                     # a cable, a belt, a tool's edge
    stroke(U(0,1200),U(0,1200),U(0,2*math.pi),U(90,420),U(-14,14),U(2.5,5),shade(U(.2,.36)),.8,.15)
a=np.ndarray((N,N,4),np.uint8,s.get_data())[:,:,0].astype(np.float32)
a=cv2.GaussianBlur(a,(0,0),1.1)
cv2.imwrite('alcantara_marks.png',np.clip(a,0,255).astype(np.uint8))
