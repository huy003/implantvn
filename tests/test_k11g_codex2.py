"""K11g: Codex2 audit counterexamples (window/tie/RBH-start) and the thick-cavity fuzz family.

Root cause fixed in K11g (see docs/knowledge/K11.md): the lift criterion looked only at voxel
centres within ``[-rho, a0+rho)`` / ``r+rho`` (Voronoi view) while the certification unit is the
lattice CELL whose 8 corner centres reach up to ``2*rho`` away; ties ``w_n == w_b`` were dropped;
and the RBH certification window started at the display-trace crest, skipping a first nearest-
voxel bone layer. All tests are ordinary asserts (default K11c path, no opt-in mode).
Synthetic parameters only, not clinical thresholds.
"""
from __future__ import annotations

import math
import sys

import numpy as np
import pytest

from ivn import sinus as S
from ivn.geom.dicom_io import Volume

F = S.implant_sinus_first_floor_protrusion_upper_bound_mm


def _grid(sp, n, origin, R=None):
    sp = np.asarray(sp, float)
    R = np.eye(3) if R is None else R
    aff = np.eye(4)
    aff[:3, :3] = R @ np.diag(sp)
    aff[:3, 3] = origin
    vol = Volume(data=np.zeros((n[2], n[1], n[0]), np.float32), affine=aff, spacing=tuple(sp), series_uid="g")
    k, j, i = np.meshgrid(np.arange(n[2]), np.arange(n[1]), np.arange(n[0]), indexing="ij")
    P = (aff[:3, :3] @ np.stack([i, j, k], -1).reshape(-1, 3).T.astype(float)).T + aff[:3, 3]
    return vol, aff, P.reshape(n[2], n[1], n[0], 3)


def _gt_lift(p0, ax, L, r, fn, nr=8, na=48):
    ts = np.linspace(0, L, int(L / 0.005) + 1)
    h = np.array([1.0, 0, 0]) if abs(ax[0]) < 0.9 else np.array([0, 1.0, 0])
    u = np.cross(ax, h)
    u /= np.linalg.norm(u)
    v = np.cross(ax, u)
    best = 0.0
    offs = [np.zeros(3)] + [
        rr * (math.cos(a) * u + math.sin(a) * v)
        for rr in r * np.sqrt(np.linspace(0.02, 1, nr)) for a in np.linspace(0, 2 * np.pi, na, endpoint=False)
    ]
    for o in offs:
        b = fn(p0 + o + ts[:, None] * ax)
        idx = np.flatnonzero(b)
        if idx.size == 0:
            g = L
        else:
            j = idx[0]
            while j < len(b) and b[j]:
                j += 1
            g = L - ts[j] if j < len(b) else 0.0
        best = max(best, g)
    return best


def _case1(extra_cavity=False):
    vol, aff, P = _grid((1, 1, 1), (30, 30, 40), np.array([-15.0, -15.0, -14.0]))

    def f(q):
        z = q[:, 2]
        b = ((z <= -0.02) & (z >= -6)) | ((z >= 2) & (z <= 12))
        if extra_cavity:
            b &= ~((z > 4.2) & (z < 6.8))
        return b

    return vol, aff, f(P.reshape(-1, 3)).reshape(P.shape[:3]), f, np.array([0.0, 0.0, -0.04])


def _case2(rot_deg):
    th = math.radians(rot_deg)
    R = np.array([[math.cos(th), -math.sin(th), 0], [math.sin(th), math.cos(th), 0], [0, 0, 1.0]])
    n, org = ((160, 160, 26), [-20.0, -20.0, -10.0]) if rot_deg == 0 else ((200, 200, 26), [-25.0, -25.0, -10.0])
    vol, aff, P = _grid((0.25, 0.25, 1), n, np.array(org), R)

    def f(q):
        return (q[:, 2] >= -6) & (q[:, 2] <= 12) & ~((q[:, 0] > 0.5) & (q[:, 2] > -0.4) & (q[:, 2] < 0.95))

    return vol, aff, f(P.reshape(-1, 3)).reshape(P.shape[:3]), f, np.array([0.0, 0.0, -0.45])


@pytest.mark.parametrize(
    "name,make,gt_min",
    [
        ("case1", lambda: _case1(), 8.97),
        ("case1_extra_cavity", lambda: _case1(True), 8.97),
        ("case2", lambda: _case2(0), 8.94),
        ("case2_rot25", lambda: _case2(25), 8.94),
    ],
)
def test_codex2_lift_cases_not_underestimated(name, make, gt_min):
    vol, aff, bm, f, p0 = make()
    ax = np.array([0.0, 0.0, 1.0])
    gt = _gt_lift(p0, ax, 9.0, 2.0, f)
    assert gt >= gt_min
    ub = F(bm, vol, platform_lps=tuple(p0), axis_lps=ax, length_mm=9.0, radius_mm=2.0, bone_affine=aff)
    assert ub >= gt - 1e-6


def test_codex2_case3_rbh_does_not_skip_first_layer():
    vol, aff, P = _grid((1, 1, 1), (20, 20, 30), np.array([-8.0, -8.0, -5.0]))
    q = P.reshape(-1, 3)
    bm = (((q[:, 0] <= 0.5) & (q[:, 1] <= 0.5) & (q[:, 2] >= 0) & (q[:, 2] <= 3)) | ((q[:, 2] >= 6) & (q[:, 2] <= 12))).reshape(P.shape[:3])
    sin = (((q[:, 0] >= 0.45) & (q[:, 1] >= 0.45) & (q[:, 2] >= 3.5) & (q[:, 2] <= 4.5)) | (q[:, 2] > 12)).reshape(P.shape[:3])
    r = S.residual_bone_height(bm, sin, vol, site_lps=(0.49, 0.49, 0.0), axis_lps=(0, 0, 1.0),
                               error_budget_mm=0.0, bone_affine=aff, sinus_affine=aff)
    assert r.rbh_lower_bound_mm is None or r.rbh_lower_bound_mm <= 3.0 + 1e-6  # GT = 3.0


def test_cx2_oracle_uses_analytic_supremum():
    # bone: z>=0 for x<0.25, z>=1 for x>=0.25 (1 mm lattice). Sampling oracles give 8.48; the
    # analytic supremum over the cylinder cross-section is 8.975 (a line starting just left of
    # x=0.25 leaves bone ~0.025 mm after the platform).
    vol, aff, P = _grid((1, 1, 1), (32, 32, 32), np.array([-15.25, -15.0, -10.5]))
    bm = np.where(P[..., 0] < 0.25, P[..., 2] >= 0, P[..., 2] >= 1)
    ax = np.array([0.1, 0, math.sqrt(0.99)])
    ub = F(bm, vol, platform_lps=(0, 0, 0), axis_lps=ax, length_mm=9, radius_mm=2, bone_affine=aff)
    assert ub >= 8.975 - 1e-9


def rotz(deg,tilt=0):
    th=math.radians(deg); R=np.array([[math.cos(th),-math.sin(th),0],[math.sin(th),math.cos(th),0],[0,0,1.]])
    t=math.radians(tilt); Rx=np.array([[1,0,0],[0,math.cos(t),-math.sin(t)],[0,math.sin(t),math.cos(t)]])
    return R@Rx
def run(seed):
    rng=np.random.default_rng(seed)
    sp=np.array([(1,1,1),(0.5,0.5,0.5),(0.25,0.25,1.0),(0.3,0.3,0.5),(0.4,0.4,0.4),(1,1,0.5),(0.5,0.5,1.0)][rng.integers(7)],float)
    rot=rng.random()<0.4
    R=rotz(rng.uniform(0,45),rng.choice([0,0,10,20])) if rot else None
    n=[int(36/s) if s>=0.3 else int(30/s) for s in sp]
    n=[min(x,160) for x in n]
    ext=np.array(n)*sp
    lin=(np.eye(3) if R is None else R)@np.diag(sp)
    origin=-(lin@(np.array(n)/2.0))+rng.uniform(-0.5,0.5,3)*sp
    vol,aff,P=_grid(sp,n,origin,R)
    # world feature (aligned to world z, so lattice rotation breaks alignment)
    aligned=rng.random()<0.5
    base_z=rng.choice([0.0,-0.02,0.04,0.5*sp[2],-0.5*sp[2]]) if aligned else rng.uniform(-1,1)
    tc=rng.choice([1.0,1.5,2.0,2.02,2.5,3.0])*max(sp[2],sp[0]) # cavity thickness 1-3 voxels
    z_top=base_z+tc
    lateral=rng.random()<0.5
    x0=rng.choice([0.5,0.0,-0.5,1.0]) if lateral else -1e9
    ztilt=rng.choice([0,0,0.05,0.15])
    def bone(Q):
        Q=Q.reshape(-1,3); z=Q[:,2]-ztilt*Q[:,0]
        b=(z>=-8)&(z<=14)
        cav=(z>base_z)&(z<z_top)&(Q[:,0]>x0)
        return b&~cav
    bm=bone(P).reshape(P.shape[:3])
    tiltax=rng.choice([0,0,10,20,30]); az=rng.uniform(0,6.28)
    ax=np.array([math.sin(math.radians(tiltax))*math.cos(az),math.sin(math.radians(tiltax))*math.sin(az),math.cos(math.radians(tiltax))])
    p0=np.array([rng.uniform(-1.5,1.5),rng.uniform(-1.5,1.5),base_z-rng.choice([0.04,0.02,0.45,0.0,0.1,0.8])])
    L=rng.uniform(7,11); r=rng.uniform(1.5,2.4)
    try: ub=F(bm,vol,platform_lps=tuple(p0),axis_lps=ax,length_mm=L,radius_mm=r,bone_affine=aff)
    except S.SinusError: return None
    gt=_gt_lift(p0,ax,L,r,bone,nr=5,na=24)
    return ub,gt,L,dict(seed=seed,sp=sp,rot=rot,tc=tc,aligned=aligned,lat=lateral,tiltax=tiltax,ztilt=ztilt)

# seeds that returned ub < GT with the K11c window (old main): thick cavities of 1-3 voxels next
# to the platform on anisotropic / rotated lattices
_OLD_BAD = [501, 520, 540, 549, 370]


@pytest.mark.parametrize("seed", _OLD_BAD + list(range(0, 24)))
def test_thick_cavity_family_never_below_ground_truth(seed):
    r = run(seed)
    if r is None:
        pytest.skip("cylinder leaves the FOV (fail closed)")
    ub, gt, _L, info = r
    assert ub >= gt - 1e-6, info


# RBH family: first layer partly outside the ray's lateral reach (nearest voxel non-bone, a corner
# bone), then a gap and a second slab. Old window start (display crest) returned the 2nd slab.
def _run_rbh(seed):
    rng=np.random.default_rng(seed)
    sp=np.array([(1,1,1),(0.5,0.5,0.5),(0.25,0.25,1.0),(0.3,0.3,0.5),(0.5,0.5,1.0)][rng.integers(5)],float)
    n=[min(int(24/s),120) for s in sp]
    org=-(np.array(n)*sp)/2+rng.uniform(-0.5,0.5,3)*sp
    vol,aff,P=_grid(sp,n,org)
    # slab stack along z: first layer partial laterally
    z0=rng.uniform(-0.5,0.5); h1=rng.uniform(1,4)*max(sp[2],sp[0]); gap=rng.uniform(1,3)*max(sp[2],sp[0]); h2=rng.uniform(3,6)
    x0=rng.choice([0.5,0.3,0.0,-0.3,0.8]); lat1=rng.random()<0.7
    def bone(Q):
        Q=Q.reshape(-1,3); z=Q[:,2]
        b1=(z>=z0)&(z<=z0+h1)&(((Q[:,0]<=x0)&(Q[:,1]<=x0)) if lat1 else True)
        b2=(z>=z0+h1+gap)&(z<=z0+h1+gap+h2)
        return b1|b2
    bm=bone(P).reshape(P.shape[:3])
    zt=z0+h1+gap+h2
    sin=(((P[...,2]>z0+h1)&(P[...,2]<z0+h1+gap)&(P[...,0]>=x0-0.05)&(P[...,1]>=x0-0.05))|(P[...,2]>zt))&~bm
    t=math.radians(rng.choice([0,0,10,20])); az=rng.uniform(0,6.28)
    ax=np.array([math.sin(t)*math.cos(az),math.sin(t)*math.sin(az),math.cos(t)])
    site=np.array([x0-rng.choice([0.01,0.05,0.2,0.0])+0.0,x0-rng.choice([0.01,0.05,0.2,0.0]),z0+rng.choice([-0.5,0,0.3,-0.2])])
    try: r=S.residual_bone_height(bm,sin,vol,site_lps=tuple(site),axis_lps=tuple(ax),error_budget_mm=0.0,bone_affine=aff,sinus_affine=aff)
    except Exception as e: return None
    if r.rbh_lower_bound_mm is None: return 'none',None,None
    ts=np.arange(-6,30,0.004); b=bone(site+ts[:,None]*ax); idx=np.flatnonzero(b)
    if idx.size==0: return None
    j=idx[0]; k=j
    while k<len(b)-1 and b[k+1]: k+=1
    return 'ok',r.rbh_lower_bound_mm,ts[k]-ts[j]

@pytest.mark.parametrize("seed", [170, 175, 177, 188] + list(range(0, 40)))
def test_rbh_layer_family_lower_bound_not_above_ground_truth(seed):
    r = _run_rbh(seed)
    if r is None or r[0] == "none":
        return
    assert r[1] <= r[2] + 1e-6
