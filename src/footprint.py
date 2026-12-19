"""Archived footprint intersection test, isolated from the gap-analysis pipeline."""
import math
from numba import njit

@njit(cache=True)
def footprint_collision(wall,trees,x,y,angle,padding=0.):
    c=math.cos(math.radians(angle));s=math.sin(math.radians(angle));half=4.+padding
    extent=half*(abs(c)+abs(s))
    xmin=max(0,int(math.floor(x-extent-1)));xmax=min(999,int(math.ceil(x+extent)))
    ymin=max(0,int(math.floor(y-extent-1)));ymax=min(999,int(math.ceil(y+extent)))
    bound=half+.5*(abs(c)+abs(s))
    for iy in range(ymin,ymax+1):
      for ix in range(xmin,xmax+1):
       if wall[iy,ix]:
        dx=ix+.5-x;dy=iy+.5-y
        if abs(dx)<=extent+.5 and abs(dy)<=extent+.5 and abs(dx*c-dy*s)<=bound and abs(dx*s+dy*c)<=bound:return True
    for j in range(len(trees)):
      dx=trees[j,0]-x;dy=trees[j,1]-y
      qx=max(abs(dx*c-dy*s)-half,0.);qy=max(abs(dx*s+dy*c)-half,0.)
      if qx*qx+qy*qy<trees[j,2]**2:return True
    return False
