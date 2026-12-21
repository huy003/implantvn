import numpy as np, sys
sys.path.insert(0,'.')
from ivn.geom.dicom_io import Volume
from ivn.bone_limits import detect_bone_limits_bsr
s=0.3; n=120
k,j,i=np.mgrid[0:n,0:n,0:n]; x=i*s; z=k*s
low=(np.abs(x-18)<=3)&(z>=5)&(z<=18)      # lower ridge width 6, crest z=18
up=(np.abs(x-18)<=6)&(z>=19)&(z<=31)      # distractor width 12 above (gap 1 mm)
d=np.where(low|up,1500.0,-1000.0).astype(np.float32)
v=Volume(d,np.diag([s,s,s,1.0]),(s,s,s),'p')
c=[18.7,18.0,18.0]
for jf in ('lower','upper',0,1):
    r=detect_bone_limits_bsr(v,c,jf)
    print(jf, None if r is None else (np.round(r.bl_dir_lps,3).tolist(), np.round(r.limits_mm,2).tolist(), 'width',round(r.limits_mm[1]-r.limits_mm[0],2)))
