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
    # K11c: cylinder cross-section is perpendicular to the AXIS (not to the slab normal)
    h2=np.array([1,0,0.]) if abs(ax[0])<.9 else np.array([0,1,0.])
    ua=np.cross(ax,h2);ua/=np.linalg.norm(ua);va=np.cross(ax,ua)
    offs=[np.zeros(3)]+[rad*(math.cos(a)*ua+math.sin(a)*va) for rad in rr[1:] for a in angs]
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



def pocket_cases(seed, n_iter):
    """Closed lateral void ("pocket") near the crest on tilted flat crests (K11bR2 F4 probe).
    Yields (ub or None, gt) per case; None = SinusError (fail closed)."""
    rng = np.random.default_rng(seed)
    for it in range(n_iter):
        sp=np.repeat(rng.choice([0.25,0.3,0.4,0.5]),3).astype(float); ext=26.; n=[int(ext/s) for s in sp]
        aff=np.diag([*sp,1.]); aff[:3,3]=-np.array(n)*sp/2
        shape=(n[2],n[1],n[0]); vol=Volume(data=np.zeros(shape,np.float32),affine=aff,spacing=tuple(sp),series_uid='p')
        K,J,I=np.meshgrid(np.arange(shape[0]),np.arange(shape[1]),np.arange(shape[2]),indexing='ij')
        P=np.stack([I,J,K],-1).reshape(-1,3)*sp+aff[:3,3]
        tl=rng.uniform(0,50);az=rng.uniform(0,6.28)
        nrm=np.array([math.sin(math.radians(tl))*math.cos(az),math.sin(math.radians(tl))*math.sin(az),math.cos(math.radians(tl))])
        crest=rng.uniform(-1,1)
        Lm=rng.uniform(8,13); r=rng.uniform(2.0,3.5)
        ax=np.array([0,0,1.]); u=np.array([1,0,0.]); v=np.array([0,1,0.])
        p0=np.array([0,0,rng.uniform(-1,0.5)])
        # pocket: sphere void
        pr=rng.uniform(0.4,0.9); depth=rng.uniform(1,5); rad=rng.uniform(0,r*1.0); ang=rng.uniform(0,6.28)
        pc=p0+np.array([rad*math.cos(ang),rad*math.sin(ang),depth])
        def bone_at(X): return ((X@nrm)>=crest)&(np.linalg.norm(X-pc,axis=1)>=pr)
        bone=bone_at(P).reshape(shape)
        inpock=(np.linalg.norm(P-pc,axis=1)<pr).sum()
        ts=np.linspace(0,Lm,int(Lm/.01)+1)
        offs=[np.zeros(3)]+[rd*(math.cos(t)*u+math.sin(t)*v) for rd in r*np.sqrt(np.linspace(.04,1,8)) for t in np.linspace(0,6.28,48,endpoint=False)]
        gt=0
        thin=False  # a first bone run (before a floor) thinner than one voxel: invisible (assumption G)
        for off in offs:
            b=bone_at(p0+off+ts[:,None]*ax); idx=np.flatnonzero(b)
            if idx.size==0: g=Lm
            else:
                j=idx[0]
                while j<len(b) and b[j]: j+=1
                if j<len(b) and (j-idx[0])*.01 < sp[0]: thin=True
                g=Lm-ts[j] if j<len(b) else 0
            gt=max(gt,g)

        try:
            ub = F(bone, vol, platform_lps=tuple(p0), axis_lps=tuple(ax), length_mm=Lm, radius_mm=r, bone_affine=aff)
        except SinusError:
            yield None, gt, thin
            continue
        yield ub, gt, thin
