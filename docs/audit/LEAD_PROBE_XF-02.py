import numpy as np, sys; sys.path.insert(0,'.')
from ivn.canal import simplify_control_points_bsr as rdp, _segment_to_segments_distance_mm as sd
rng=np.random.default_rng(0)
def brute(p0,p1,q0,q1,n=801):
    s=np.linspace(0,1,n); A=p0+s[:,None]*(p1-p0); B=q0+s[:,None]*(q1-q0)
    return np.min(np.linalg.norm(A[:,None]-B[None],axis=2))
worst=0
for _ in range(300):
    p0,p1,q0,q1=rng.normal(0,10,(4,3))
    if _%50==0: q1=q0+(p1-p0)*rng.uniform(.2,2)  # parallel
    worst=max(worst,abs(sd(p0,p1,q0[None],q1[None])[0]-brute(p0,p1,q0,q1)))
print('segdist max err vs brute (mm):',round(worst,4))
# RDP on IAN-like curve 60 mm, 0.2 mm samples, with loop bump
t=np.linspace(0,60,301); pts=np.c_[t, 8*np.sin(t/15), -3*np.cos(t/9)]
k=rdp(pts)
idx=[int(np.argmin(np.linalg.norm(pts-q,axis=1))) for q in k]
maxdev=0
for a,b in zip(idx,idx[1:]):
    d=pts[b]-pts[a]; L=np.linalg.norm(d)
    for p in pts[a:b+1]:
        u=np.clip(np.dot(p-pts[a],d)/L**2,0,1); maxdev=max(maxdev,np.linalg.norm(p-pts[a]-u*d))
chords=np.linalg.norm(np.diff(k,axis=0),axis=1)
print('rdp kept',len(k),'max dev',round(maxdev,3),'max chord',round(chords.max(),3))
