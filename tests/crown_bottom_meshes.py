"""Mesh synthetic cho test K23R (trụ so-le, trụ có vai/rãnh). Không dữ liệu thật."""
import numpy as np
def strip(ringA, ringB, angA, angB, F):
    # merge triangulation of two rings (cyclic) by angle
    na, nb = len(ringA), len(ringB)
    i = j = 0; ia = ib = 0
    # start: B[0] vs A[0]
    while i < na or j < nb:
        a0, a1 = ringA[i % na], ringA[(i+1) % na]
        b0, b1 = ringB[j % nb], ringB[(j+1) % nb]
        ta = angA[(i+1) % na] + (2*np.pi if (i+1) >= na else 0)
        tb = angB[(j+1) % nb] + (2*np.pi if (j+1) >= nb else 0)
        if i >= na: F.append((a0, b0, b1)); j += 1
        elif j >= nb: F.append((a0, b0, a1)); i += 1
        elif ta <= tb: F.append((a0, b0, a1)); i += 1
        else: F.append((a0, b0, b1)); j += 1
def stagger_cyl(R, zs, nth, stag=True):
    V = [(0, 0, zs[0])]; rings = []; angs = []
    for k, z in enumerate(zs):
        off = 0.5 if (stag and k % 2) else 0.0
        th = 2*np.pi*(np.arange(nth)+off)/nth
        rings.append(list(range(len(V), len(V)+nth))); angs.append(th)
        V += [(R*np.cos(t), R*np.sin(t), z) for t in th]
    V.append((0, 0, zs[-1])); top = len(V)-1
    F = []
    for k in range(len(zs)-1):
        strip(rings[k], rings[k+1], angs[k], angs[k+1], F)
    for j in range(nth):
        F.append((0, rings[0][(j+1) % nth], rings[0][j])); F.append((top, rings[-1][j], rings[-1][(j+1) % nth]))
    V = np.array(V, float); F = np.array(F, np.int64)
    # orient outward via signed volume
    def vol(V, F):
        return np.einsum('ij,ij->i', V[F[:, 0]], np.cross(V[F[:, 1]], V[F[:, 2]])).sum()/6
    # fix per-face orientation: side faces normal radial
    n = np.cross(V[F[:, 1]]-V[F[:, 0]], V[F[:, 2]]-V[F[:, 0]]); c = V[F].mean(1)
    rad = np.stack([c[:, 0], c[:, 1], np.zeros(len(c))], 1)
    side = (np.abs(n[:, 2]) < 0.9*np.linalg.norm(n, axis=1))
    flip = side & (np.einsum('ij,ij->i', n, rad) < 0)
    F[flip] = F[flip][:, [0, 2, 1]]
    return V, F, rings


def shoulder_profile(r_low=3.0, r_up=2.5, zm=2.0, ztop=5.0, dz=0.2, dr=0.125):
    """Trụ có vai: thân r_low tới zm (margin ở góc lồi), vai phẳng vào r_up, thân trên."""
    prof = [(0, 0), (r_low, 0)]
    prof += [(r_low, z) for z in np.arange(dz, zm + 1e-9, dz)]
    prof += [(r, zm) for r in np.arange(r_low - dr, r_up - 1e-9, -dr)]
    prof += [(r_up, z) for z in np.arange(zm + dz, ztop + 1e-9, dz)]
    prof += [(0, ztop)]
    return np.round(np.array(prof, float), 9)
