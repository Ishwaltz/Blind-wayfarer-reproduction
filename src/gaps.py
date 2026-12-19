"""Geometry-only portal catalog and conservative full-footprint local certificates.
No code in this module is imported by the running baseline controllers.
"""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import json, math, heapq
from pathlib import Path
import numpy as np
from scipy.ndimage import distance_transform_edt
from numba import njit
from runner import OUT, CONFIG
# Circumscribed square radius, plus half-diagonal of a pixel square, plus nearest-cell interpolation bound.
BODY_RADIUS=math.sqrt(32)
SAFETY_RADIUS=BODY_RADIUS+math.sqrt(2)  # 7.0711 px. Conservative at every continuous query.
ENTRANCE_OFFSET=8.

def project(p,a,b):
    v=b-a; t=np.clip(np.dot(p-a,v)/np.dot(v,v),0,1)
    return a+t*v,float(t)

def cross2(a,b): return a[0]*b[1]-a[1]*b[0]

def raw_portals(layout):
    meta=json.loads((OUT/'geometry'/f'layout_{layout:04d}'/'metadata.json').read_text())
    seg=np.asarray([s['pixels'] for s in meta['segments']]); portals=[]
    for i in range(0,len(seg),2):
        a,b=seg[i,1],seg[i+1,0]
        portals.append(dict(source=f'hole_{i//2:02d}',a=a,b=b,category='non_corner',reason='deliberate interior hole in a single straight barrier',segment_ids=[i,i+1]))
    # Junction candidates are outer ends of a parent barrier, not the endpoints of its ordinary hole.
    for i in range(0,len(seg),2):
      for idx,endidx in [(i,0),(i+1,1)]:
        p=seg[idx,endidx]; v=seg[idx,endidx]-seg[idx,1-endidx]
        vn=v/np.linalg.norm(v)
        if min(p[0]-127.5,897.5-p[0],p[1]-120,890-p[1])<16: continue
        choices=[]
        for j,(a,b) in enumerate(seg):
          if j//2==i//2: continue
          w=b-a; wn=w/np.linalg.norm(w)
          angle=math.degrees(math.acos(np.clip(abs(np.dot(vn,wn)),0,1)))
          if angle<30: continue
          q,t=project(p,a,b); distance=np.linalg.norm(q-p)
          if not (8<distance<=80): continue
          # Supporting barriers must form a local interrupted T/L connection.
          det=cross2(vn,wn)
          extension=cross2(a-p,wn)/det
          intersection=p+extension*vn
          _,tj=project(intersection,a,b)
          if abs(extension)>80 or np.linalg.norm(intersection-(a+tj*w))>8: continue
          if np.dot(q-p,vn)<-8: continue
          choices.append((distance,j,q,angle))
        if choices:
          distance,j,q,angle=min(choices,key=lambda x:x[0])
          # One nearest plausible barrier per outer endpoint prevents arbitrary pairs.
          portals.append(dict(source=f'junction_{idx:02d}_{endidx}_{j:02d}',a=p,b=q,category='corner',reason=f'interrupted barrier junction; axes differ by {angle:.1f} degrees; outer endpoint to nearest compatible barrier',segment_ids=[idx,j]))
    # Remove geometrically duplicate junction portals (reciprocal endpoint proposals).
    keep=[]
    for p in portals:
      if any(np.linalg.norm((p['a']+p['b']-q['a']-q['b'])/2)<8 and (np.linalg.norm(p['a']-q['a'])+np.linalg.norm(p['b']-q['b'])<20 or np.linalg.norm(p['a']-q['b'])+np.linalg.norm(p['b']-q['a'])<20) for q in keep): continue
      a,b=p['a'],p['b']; mid=(a+b)/2
      # Start-clearing strips are known white overlays, not ordinary passages.
      if min(a[0],b[0])<607 and max(a[0],b[0])>418 and min(a[1],b[1])<770 and max(a[1],b[1])>700:
        p['category']='artificial_start';p['reason']='portal intersects the generator white start-clearing region'
      elif min(a[0],b[0])<143.5 or max(a[0],b[0])>881.5 or min(a[1],b[1])<136 or max(a[1],b[1])>874:
        p['category']='map_edge';p['reason']='opening adjacent to artificial axes extent, not an interior barrier passage'
      keep.append(p)
    # Deliberate holes influenced by a third nearby barrier have ambiguous topology.
    for p in keep:
      if p['category']!='non_corner':continue
      mid=(p['a']+p['b'])/2
      for j,(a,b) in enumerate(seg):
        if j in p['segment_ids']:continue
        q,_=project(mid,a,b)
        if np.linalg.norm(mid-q)<16:
          p['category']='ambiguous';p['reason']='ordinary hole overlaps a third-barrier neighborhood';break
    return keep

def occupancy(walls,trees):
    occ=walls.copy()
    # Rasterize all cells intersecting a tree disk conservatively.
    for (x,y),r,*_ in trees:
        lo_x=max(0,int(x-r-1));hi_x=min(1000,int(x+r+2));lo_y=max(0,int(y-r-1));hi_y=min(1000,int(y+r+2))
        yy,xx=np.mgrid[lo_y:hi_y,lo_x:hi_x]
        occ[lo_y:hi_y,lo_x:hi_x] |= (xx-x)**2+(yy-y)**2<=(r+math.sqrt(.5))**2
    return occ

@njit(cache=True)
def clearance_at(dt,x,y):
    ix=int(round(x));iy=int(round(y))
    if ix<0 or iy<0 or iy>=dt.shape[0] or ix>=dt.shape[1]:return 0.
    return dt[iy,ix]

@njit(cache=True)
def segment_safe(dt,ax,ay,bx,by):
    d=math.hypot(bx-ax,by-ay);n=max(1,int(math.ceil(d/.5)))
    for k in range(n+1):
        t=k/n
        if clearance_at(dt,ax+(bx-ax)*t,ay+(by-ay)*t)<SAFETY_RADIUS+.25:return False
    return True

@njit(cache=True)
def nominal_maneuver(dt,x,y,angle,tx,ty,ex,ey,budget):
    """Pure nominal primitive rollout: rotations in 2-degree increments, forward 1px.
    Uses a circumscribed swept square certificate (thus every intermediate turn is safe).
    Returns success, approach travel, full travel, turns, final pose.
    """
    travel=0.;approach=0.;turns=0
    for phase in range(2):
      gx,gy=(tx,ty) if phase==0 else (ex,ey)
      for k in range(150):
        d=math.hypot(gx-x,gy-y)
        if d<=.8:break
        desired=math.degrees(math.atan2(-(gy-y),gx-x))
        diff=(desired-angle+180)%360-180
        nt=int(round(diff/2.))
        angle=(angle+2*nt)%360;turns+=abs(nt)
        if clearance_at(dt,x,y)<SAFETY_RADIUS+.25:return False,0.,0.,0,x,y,angle
        nx=x+math.cos(math.radians(angle));ny=y-math.sin(math.radians(angle))
        if not segment_safe(dt,x,y,nx,ny):return False,0.,0.,0,x,y,angle
        x=nx;y=ny;travel+=1
        if phase==0 and travel>budget:return False,0.,0.,0,x,y,angle
      else:return False,0.,0.,0,x,y,angle
      if phase==0:approach=travel
    return True,approach,travel,turns,x,y,angle

@njit(cache=True)
def candidate_maneuver(dt,pose,a,b,radius):
    x,y,angle=pose
    vx,vy=b[0]-a[0],b[1]-a[1];length=math.hypot(vx,vy)
    ux,uy=vx/length,vy/length;nx,ny=-uy,ux
    along=(x-a[0])*ux+(y-a[1])*uy
    signed=(x-a[0])*nx+(y-a[1])*ny
    side=1. if signed>=0 else -1.
    bestd=1e30
    best=np.zeros(12)
    # Search actual nearby entrance lanes, not only the midpoint of a wide opening.
    center=min(max(along,8.),length-8.)
    for delta in (0.,-2.,2.,-4.,4.,-8.,8.,-12.,12.,-16.,16.,-24.,24.):
      s=center+delta
      if s<8 or s>length-8:continue
      px,py=a[0]+s*ux,a[1]+s*uy
      tx,ty=px+side*8*nx,py+side*8*ny
      ex,ey=px-side*8*nx,py-side*8*ny
      dist=math.hypot(x-tx,y-ty)
      if dist>radius or dist>=bestd:continue
      if not segment_safe(dt,tx,ty,ex,ey):continue
      ok,app,total,turns,fx,fy,fa=nominal_maneuver(dt,x,y,angle,tx,ty,ex,ey,2*radius)
      if ok:
        bestd=dist
        best=np.array([dist,app,total,turns,tx,ty,ex,ey,side,clearance_at(dt,px,py)-BODY_RADIUS,fx,fy])
    return bestd<1e29,best

@njit(cache=True)
def crossing_rows(states,a,b):
    """Cross the finite portal with ≥8px side-to-side center excursion; returns endpoint rows."""
    vx,vy=b[0]-a[0],b[1]-a[1];length=math.hypot(vx,vy);ux,uy=vx/length,vy/length;nx,ny=-uy,ux
    side=0;crossed=False;result=np.zeros(len(states),np.int8)
    for i in range(len(states)):
      x,y=states[i,2],states[i,3];s=(x-a[0])*ux+(y-a[1])*uy;d=(x-a[0])*nx+(y-a[1])*ny
      if i>0:
        ox,oy=states[i-1,2],states[i-1,3];od=(ox-a[0])*nx+(oy-a[1])*ny
        if od*d<=0 and abs(d-od)>1e-9:
          frac=od/(od-d);cx=ox+frac*(x-ox);cy=oy+frac*(y-oy)
          cs=(cx-a[0])*ux+(cy-a[1])*uy
          crossed=8<=cs<=length-8
      if d>=8:
        if side==-1 and crossed:result[i]=1
        side=1;crossed=False
      elif d<=-8:
        if side==1 and crossed:result[i]=1
        side=-1;crossed=False
      # Excursions around an endpoint cannot be credited as portal traversal.
      if s<0 or s>length:crossed=False
    return result

def build_catalog(layout,geometry):
    walls=np.load(OUT/geometry['wall_path'])['wall']
    occ=occupancy(walls,geometry['trees']);dt=distance_transform_edt(~occ).astype(np.float32)
    portals=raw_portals(layout)
    for i,p in enumerate(portals):
      p['gap_id']=f'{geometry["geometry_id"][:16]}_g{i:03d}'
      p['geometry_id']=geometry['geometry_id'];p['layout']=layout
      a,b=p['a'],p['b'];length=np.linalg.norm(b-a);u=(b-a)/length;n=np.array([-u[1],u[0]])
      lanes=[];min_clear=[]
      for s in np.arange(8,length-7,2):
        m=a+s*u
        if segment_safe(dt,*(m+8*n),*(m-8*n)):
          lanes.append(float(s));min_clear.append(float(clearance_at(dt,*m)-BODY_RADIUS))
      p['span_px']=float(length);p['certified_lanes']=lanes
      p['certified']=bool(lanes);p['clearance_px']=max(min_clear) if min_clear else None
      p['a']=a.tolist();p['b']=b.tolist()
    return portals,occ,dt
