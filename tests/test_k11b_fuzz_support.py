"""Randomised phantom generator for K11b regression tests (independent audit probe, K11bR)."""
import math, sys, numpy as np
from ivn.geom.dicom_io import Volume
from ivn.sinus import implant_sinus_first_floor_protrusion_upper_bound_mm as F, SinusError

def rot(rng):
    q=rng.normal(size=4); q/=np.linalg.norm(q); w,x,y,z=q
    return np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],[2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],[2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])

def fuzz_run(seed, rotate, mincav_vox, extent=24.0):
    rng=np.random.default_rng(seed)
    sp=rng.choice([0.25,0.3,0.4,0.5],3) if rng.random()<.5 else np.repeat(rng.choice([0.25,0.3,0.4,0.5]),3)
    sp=np.asarray(sp,float)
    R3=rot(rng) if rotate else np.eye(3)
    n_i=[int(extent/s) for s in sp]  # i,j,k
    lin=R3@np.diag(sp)
    ctr=np.zeros(3)+rng.uniform(-.3,.3,3)
    aff=np.eye(4); aff[:3,:3]=lin
    aff[:3,3]=ctr-lin@(np.array(n_i)/2.0)
    shape=(n_i[2],n_i[1],n_i[0])
    vol=Volume(data=np.zeros(shape,np.float32),affine=aff,spacing=tuple(sp),series_uid='x')
    # slab frame
    tilt=rng.uniform(0,35); az=rng.uniform(0,2*np.pi)
    nrm=np.array([math.sin(math.radians(tilt))*math.cos(az),math.sin(math.radians(tilt))*math.sin(az),math.cos(math.radians(tilt))])
    # layers
    mv=max(sp)*mincav_vox
    nl=rng.integers(1,3)
    cur=rng.uniform(-8,-1)
    layers=[]
    first=True
    for i in range(nl):
        th=rng.uniform(mv,4.0) if (i==0 and rng.random()<.5) else rng.uniform(mv,9.0)
        if i==0 and rng.random()<0.35: th=rng.uniform(mv,2.0)
        layers.append((cur,cur+th)); cur=cur+th+rng.uniform(mv,4.0)
    layers.append((cur,cur+15))
    layers=layers if nl>1 else [layers[0],layers[-1]] if rng.random()<.5 else layers[:1]
    def bone_at(P):
        s=P@nrm
        b=np.zeros(len(P),bool)
        for lo,hi in layers: b|=(s>=lo)&(s<=hi)
        return b
    nk,nj,ni=shape
    K,J,I=np.meshgrid(np.arange(nk),np.arange(nj),np.arange(ni),indexing='ij')
    ijk=np.stack([I,J,K],-1).reshape(-1,3).astype(float)
    P=(aff[:3,:3]@ijk.T).T+aff[:3,3]
    bone=bone_at(P).reshape(shape)
    # implant
    ax_t=rng.uniform(0,25); ax_a=rng.uniform(0,2*np.pi)
    # axis near slab normal
    helper=np.array([1,0,0.]) if abs(nrm[0])<.9 else np.array([0,1,0.])
    u=np.cross(nrm,helper);u/=np.linalg.norm(u);v=np.cross(nrm,u)
    ax=math.cos(math.radians(ax_t))*nrm+math.sin(math.radians(ax_t))*(math.cos(ax_a)*u+math.sin(ax_a)*v)
    Lm=rng.uniform(6,13); r=rng.uniform(1.5,2.5)
    lat=rng.uniform(-3,3,2)
    # platform: along crest of first layer minus/plus offset
    top=layers[0][0]
    p0=nrm*(top+rng.choice([-3,-1,0,0.3,1,2,4])*rng.random()) + lat[0]*u+lat[1]*v
    # recentre so cylinder inside FOV
    p0=p0-0 
    # GT
    ts=np.linspace(0,Lm,int(Lm/0.01)+1)
    rr=np.concatenate([[0],r*np.sqrt(np.linspace(0.04,1,5))]); angs=np.linspace(0,2*np.pi,24,endpoint=False)
    offs=[np.zeros(3)]+[rad*(math.cos(a)*u+math.sin(a)*v) for rad in rr[1:] for a in angs]
    gt=0.0
    for off in offs:
        pts=p0+off+ts[:,None]*ax
        b=bone_at(pts)
        idx=np.flatnonzero(b)
        if idx.size==0: g=Lm
        else:
            i0=idx[0]; j=i0
            while j<len(b) and b[j]: j+=1
            g=Lm-ts[min(j,len(ts)-1)] if j<len(b) else 0.0
        gt=max(gt,g)
    try:
        ub=F(bone,vol,platform_lps=tuple(p0),axis_lps=tuple(ax),length_mm=Lm,radius_mm=r,bone_affine=aff)
    except SinusError as e:
        return ('err',None,gt,seed)
    return ('ok',ub,gt,seed)

