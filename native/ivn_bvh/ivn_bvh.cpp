// Zero-dependency C++17 exact AABB-BVH & winding-number kernels:
//   - ivn_bvh_batch_unsigned_distance: exact Euclidean point-to-triangle unsigned distance
//     using a deterministic median-split AABB BVH (LEAF_SIZE = 4).
//   - ivn_bvh_winding_numbers: exact Van Oosterom-Strackee generalized winding numbers
//     with Neumaier compensated summation (zero approximation).
//   - ivn_bvh_batch_ray_first_hit: exact Moller-Trumbore first-hit raycast matching
//     ivn/guide_body.py:first_hits with conservatively padded AABB-BVH traversal.
//
// Reference:
//   - Ericson, "Real-Time Collision Detection", Section 5.1.5 (Voronoi regions).
//   - Van Oosterom & Strackee (1983), IEEE Trans. Biomed. Eng. (solid angle formula).
//   - Moller & Trumbore (1997), J. Graphics Tools (ray-triangle intersection).
//   - Ize (2013), JCGT "Robust BVH Ray Traversal" (conservative slab rounding).
//   - ImplantVN OSS reference: DentCraft/crates/dentcraft-mesh/src/bvh.rs (median split, LEAF_SIZE=4).
//   - ImplantVN degenerate/collinear roundoff scaling: ivn/mesh_offset.py (_CROSS_ROUNDOFF).
//
// Error codes returned by exported kernels:
//   0: success
//   1: null pointer for required buffer
//   2: invalid array count or negative n_threads
//   3: invalid scalar parameter (non-finite/non-positive max_dist or t_min/reach)
//   4: non-finite vertex coordinate
//   5: out-of-range face, own_vertex, or own_face index
//   6: non-finite query, origin, or direction coordinate
//   7: input size exceeds index capacity
//   8: internal failure (e.g. out of memory)

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <new>
#include <stdexcept>
#include <thread>
#include <vector>

#if defined(_WIN32)
#define IVN_BVH_API __declspec(dllexport)
#else
#define IVN_BVH_API __attribute__((visibility("default")))
#endif

namespace {

constexpr uint32_t kLeafSize = 4;
constexpr double kEps = std::numeric_limits<double>::epsilon();
constexpr double kCrossRoundoff = 64.0 * kEps;
constexpr double kNormalErrFactor = 8.0 * kEps;
constexpr double kMaxNormalCond2 = 1024.0;
constexpr double kFastHRelTol = 1e-13;
constexpr double kFastHRelTol2 = kFastHRelTol * kFastHRelTol;
constexpr double kExactSignMargin = 64.0 * kEps;
constexpr double kTwoProdMinNormal = 1e-290;
constexpr double kEdgeExactRelSq = 1e-20;
constexpr double kBoundPadFactor = 64.0 * kEps;
constexpr double kMinSqSafeMaxDist = 1e-150;
constexpr double kMaxSqSafeMaxDist = 1e150;
constexpr int64_t kMaxFaces = 1LL << 30;
constexpr int64_t kParallelMinQueries = 4096;
constexpr int kMaxStackDepth = 128;
constexpr double kSafeMinCoord = 1e-60;
constexpr double kSafeMaxCoord = 1e60;
constexpr double kMinSqSafeEdge2 = 1e-120;
constexpr double kTwoPi = 2.0 * 3.141592653589793238462643383279502884;
constexpr double kRayDetTol = 1e-14;
constexpr double kRayBaryTol = 1e-9;
constexpr double kRayBoxPadRel = 4e-9;
constexpr double kRayCoordPadFactor = 128.0 * kEps;
constexpr double kRaySlabPadLo = 1.0 - 16.0 * kEps;
constexpr double kRaySlabPadHi = 1.0 + 16.0 * kEps;
constexpr uint64_t kWindingParallelMinWork = 65536ULL;
constexpr int64_t kRayParallelMinQueries = 256;
constexpr int kMaxRayCands = 32;

static_assert(kLeafSize >= 2, "kLeafSize must be >= 2 for strict median halving");
// With mid = start + count / 2 and kMaxFaces = 2^30, max depth is <= 28 (stack <= 29).
static_assert(kMaxStackDepth >= 64, "kMaxStackDepth must exceed balanced tree depth");

struct alignas(64) BvhNode {
    double min_x;
    double min_y;
    double min_z;
    double max_x;
    double max_y;
    double max_z;
    uint32_t first;  // Leaf: offset in tris[]; Interior: left child index (right = first + 1).
    uint32_t count;  // Leaf: triangle count (1..kLeafSize); Interior: 0.
    uint32_t pad0;
    uint32_t pad1;
};
static_assert(sizeof(BvhNode) == 64 && alignof(BvhNode) == 64, "BvhNode must be 64 bytes");

struct Tri {
    double ax, ay, az;
    double bx, by, bz;
    double cx, cy, cz;
};

struct BuildTask {
    uint32_t node_idx;
    uint32_t start;
    uint32_t end;
};

struct StackItem {
    double dist;
    uint32_t node_idx;
    uint32_t pad;
};

struct ThreadJoinGuard {
    std::vector<std::thread>& workers;
    ~ThreadJoinGuard() noexcept {
        for (std::thread& w : workers) {
            if (w.joinable()) {
                w.join();
            }
        }
    }
};

inline double safe_midpoint(double lo, double hi) noexcept {
    return 0.5 * lo + 0.5 * hi;
}

inline double safe_vec_norm(double dx, double dy, double dz) noexcept {
    const double m = std::max(std::abs(dx), std::max(std::abs(dy), std::abs(dz)));
    if (!(m > 0.0)) {
        return 0.0;
    }
    if (!std::isfinite(m)) {
        return m;
    }
    const double sx = dx / m;
    const double sy = dy / m;
    const double sz = dz / m;
    return m * std::sqrt(sx * sx + sy * sy + sz * sz);
}

inline double safe_diff_pos(double a, double b) noexcept {
    if (a <= b) {
        return 0.0;
    }
    const double d = a - b;
    if (std::isfinite(d)) {
        return d;
    }
    // Finite a > b overflowing double exceeds every finite max_dist.
    return std::numeric_limits<double>::infinity();
}

inline double dot3(double ax, double ay, double az, double bx, double by, double bz) noexcept {
    return ax * bx + ay * by + az * bz;
}

inline double point_segment_dist_sq(
    double px, double py, double pz,
    double ax, double ay, double az,
    double bx, double by, double bz
) noexcept {
    const double abx = bx - ax;
    const double aby = by - ay;
    const double abz = bz - az;
    const double apx = px - ax;
    const double apy = py - ay;
    const double apz = pz - az;
    const double len2 = dot3(abx, aby, abz, abx, aby, abz);
    if (!(len2 > 0.0) || !std::isfinite(len2)) {
        return dot3(apx, apy, apz, apx, apy, apz);
    }
    double t = dot3(apx, apy, apz, abx, aby, abz) / len2;
    if (!(t > 0.0)) {
        t = 0.0;
    } else if (t > 1.0) {
        t = 1.0;
    }
    const double dx = apx - abx * t;
    const double dy = apy - aby * t;
    const double dz = apz - abz * t;
    return dot3(dx, dy, dz, dx, dy, dz);
}

inline double min_edge_dist_sq(
    double px, double py, double pz,
    const Tri& tri
) noexcept {
    const double d_ab = point_segment_dist_sq(
        px, py, pz, tri.ax, tri.ay, tri.az, tri.bx, tri.by, tri.bz);
    const double d_bc = point_segment_dist_sq(
        px, py, pz, tri.bx, tri.by, tri.bz, tri.cx, tri.cy, tri.cz);
    const double d_ca = point_segment_dist_sq(
        px, py, pz, tri.cx, tri.cy, tri.cz, tri.ax, tri.ay, tri.az);
    return std::min(d_ab, std::min(d_bc, d_ca));
}

inline double clamped_edge_residual_sq(
    double apx, double apy, double apz,
    double abx, double aby, double abz,
    double num, double denom
) noexcept {
    if (!(denom > 0.0) || !std::isfinite(denom)) {
        return dot3(apx, apy, apz, apx, apy, apz);
    }
    double t = num / denom;
    if (!(t > 0.0)) {
        t = 0.0;
    } else if (t > 1.0) {
        t = 1.0;
    }
    const double dx = apx - abx * t;
    const double dy = apy - aby * t;
    const double dz = apz - abz * t;
    return dot3(dx, dy, dz, dx, dy, dz);
}

struct Two {
    double hi;
    double lo;
};

struct Vec2 {
    Two x;
    Two y;
    Two z;
};

inline Two two_sum(double a, double b) noexcept {
    const double s = a + b;
    const double bb = s - a;
    const double e = (a - (s - bb)) + (b - bb);
    return Two{s, e};
}

inline Two two_diff(double a, double b) noexcept {
    const double s = a - b;
    const double bb = s - a;
    const double e = (a - (s - bb)) - (b + bb);
    return Two{s, e};
}

inline Two two_prod(double a, double b, bool& underflow, bool& overflow) noexcept {
    const double p = a * b;
    const double e = std::fma(a, b, -p);
    if (!std::isfinite(p) || !std::isfinite(e)) {
        overflow = true;
    } else if (std::abs(a) > 0.0 && std::abs(b) > 0.0 && std::abs(p) < kTwoProdMinNormal) {
        if (std::abs(p) < std::numeric_limits<double>::min()) {
            underflow = true;
        } else {
            const int ea = std::ilogb(a);
            const int eb = std::ilogb(b);
            const double ma = std::scalbn(a, -ea);
            const double mb = std::scalbn(b, -eb);
            const double pm = ma * mb;
            const double em = std::fma(ma, mb, -pm);
            if (std::abs(em) > 0.0 &&
                std::abs(std::scalbn(em, ea + eb)) < std::numeric_limits<double>::min()) {
                underflow = true;
            }
        }
    }
    return Two{p, e};
}

inline Vec2 two_diff_vec(
    double ax, double ay, double az,
    double bx, double by, double bz
) noexcept {
    return Vec2{two_diff(ax, bx), two_diff(ay, by), two_diff(az, bz)};
}

inline void scale_vec2(Vec2& v, int e) noexcept {
    v.x.hi = std::scalbn(v.x.hi, e);
    v.x.lo = std::scalbn(v.x.lo, e);
    v.y.hi = std::scalbn(v.y.hi, e);
    v.y.lo = std::scalbn(v.y.lo, e);
    v.z.hi = std::scalbn(v.z.hi, e);
    v.z.lo = std::scalbn(v.z.lo, e);
}

inline double vec2_max_abs_hi(const Vec2& v) noexcept {
    return std::max(std::abs(v.x.hi), std::max(std::abs(v.y.hi), std::abs(v.z.hi)));
}

inline double vec2_norm(const Vec2& v) noexcept {
    return safe_vec_norm(v.x.hi, v.y.hi, v.z.hi);
}

inline bool rescale_vec2_unit(Vec2& v, int& shift_exp) noexcept {
    const double s = vec2_max_abs_hi(v);
    if (!(s > 0.0) || !std::isfinite(s)) {
        return false;
    }
    const int e = -std::ilogb(s);
    if (e != 0) {
        scale_vec2(v, e);
    }
    shift_exp = e;
    return true;
}

template <size_t Cap>
struct Exp {
    double e[Cap];
    size_t len = 0;

    void grow_add(double b, bool& overflow) noexcept {
        if (!(std::abs(b) > 0.0)) {
            return;
        }
        if (!std::isfinite(b)) {
            overflow = true;
            return;
        }
        double q = b;
        size_t out = 0;
        for (size_t i = 0; i < len; ++i) {
            const Two s = two_sum(q, e[i]);
            if (!std::isfinite(s.hi) || !std::isfinite(s.lo)) {
                overflow = true;
                return;
            }
            q = s.hi;
            if (std::abs(s.lo) > 0.0) {
                if (out < Cap) {
                    e[out++] = s.lo;
                } else {
                    overflow = true;
                    return;
                }
            }
        }
        if (std::abs(q) > 0.0) {
            if (out < Cap) {
                e[out++] = q;
            } else {
                overflow = true;
                return;
            }
        }
        len = out;
    }

    // Exact value-preserving Shewchuk-style compression using unconditional two_sum.
    void compress(bool& overflow) noexcept {
        if (len <= 1) {
            if (len == 1 && !(std::abs(e[0]) > 0.0)) {
                len = 0;
            }
            return;
        }
        double q = e[len - 1];
        size_t bot = len;
        for (size_t i = len - 1; i > 0; --i) {
            const Two s = two_sum(q, e[i - 1]);
            if (!std::isfinite(s.hi) || !std::isfinite(s.lo)) {
                overflow = true;
                return;
            }
            if (std::abs(s.lo) > 0.0) {
                e[--bot] = s.hi;
                q = s.lo;
            } else {
                q = s.hi;
            }
        }
        e[--bot] = q;

        size_t top = 0;
        q = e[bot];
        for (size_t i = bot + 1; i < len; ++i) {
            const Two s = two_sum(e[i], q);
            if (!std::isfinite(s.hi) || !std::isfinite(s.lo)) {
                overflow = true;
                return;
            }
            if (std::abs(s.lo) > 0.0) {
                e[top++] = s.lo;
            }
            q = s.hi;
        }
        if (std::abs(q) > 0.0) {
            e[top++] = q;
        }
        len = top;
    }

    double approx() const noexcept {
        double sum = 0.0;
        for (size_t i = 0; i < len; ++i) {
            sum += e[i];
        }
        return sum;
    }

    int sign() const noexcept {
        if (len == 0) {
            return 0;
        }
        const double ms = e[len - 1];
        if (ms > 0.0) return 1;
        if (ms < 0.0) return -1;
        return 0;
    }

    double max_abs() const noexcept {
        double m = 0.0;
        for (size_t i = 0; i < len; ++i) {
            m = std::max(m, std::abs(e[i]));
        }
        return m;
    }

    void scale_pow2(int k) noexcept {
        for (size_t i = 0; i < len; ++i) {
            e[i] = std::scalbn(e[i], k);
        }
    }
};

template <size_t Cap>
inline void add_prod_two(
    Exp<Cap>& acc,
    Two a, Two b,
    bool neg,
    bool& underflow,
    bool& overflow
) noexcept {
    const double sgn = neg ? -1.0 : 1.0;
    const double ahi = sgn * a.hi;
    const double alo = sgn * a.lo;
    const bool has_alo = std::abs(alo) > 0.0;
    const bool has_blo = std::abs(b.lo) > 0.0;

    const Two p0 = two_prod(ahi, b.hi, underflow, overflow);
    acc.grow_add(p0.lo, overflow);
    acc.grow_add(p0.hi, overflow);
    if (has_blo) {
        const Two p1 = two_prod(ahi, b.lo, underflow, overflow);
        acc.grow_add(p1.lo, overflow);
        acc.grow_add(p1.hi, overflow);
    }
    if (has_alo) {
        const Two p2 = two_prod(alo, b.hi, underflow, overflow);
        acc.grow_add(p2.lo, overflow);
        acc.grow_add(p2.hi, overflow);
        if (has_blo) {
            const Two p3 = two_prod(alo, b.lo, underflow, overflow);
            acc.grow_add(p3.lo, overflow);
            acc.grow_add(p3.hi, overflow);
        }
    }
}

inline Exp<16> exact_cross_comp(
    Two a1, Two b1, Two a2, Two b2,
    bool& underflow,
    bool& overflow
) noexcept {
    Exp<16> r;
    add_prod_two(r, a1, b1, false, underflow, overflow);
    add_prod_two(r, a2, b2, true, underflow, overflow);
    r.compress(overflow);
    return r;
}

inline void exact_cross_two(
    const Vec2& u, const Vec2& v,
    Exp<16>& nx, Exp<16>& ny, Exp<16>& nz,
    bool& underflow,
    bool& overflow
) noexcept {
    nx = exact_cross_comp(u.y, v.z, u.z, v.y, underflow, overflow);
    ny = exact_cross_comp(u.z, v.x, u.x, v.z, underflow, overflow);
    nz = exact_cross_comp(u.x, v.y, u.y, v.x, underflow, overflow);
}

inline Exp<32> exact_dot_two(
    const Vec2& u, const Vec2& v,
    bool& underflow,
    bool& overflow
) noexcept {
    Exp<32> acc;
    add_prod_two(acc, u.x, v.x, false, underflow, overflow);
    add_prod_two(acc, u.y, v.y, false, underflow, overflow);
    add_prod_two(acc, u.z, v.z, false, underflow, overflow);
    acc.compress(overflow);
    return acc;
}

inline void add_two_mul_exp16(
    Exp<192>& acc,
    Two a, const Exp<16>& b,
    bool& underflow,
    bool& overflow
) noexcept {
    const bool has_alo = std::abs(a.lo) > 0.0;
    for (size_t i = 0; i < b.len; ++i) {
        const Two p0 = two_prod(a.hi, b.e[i], underflow, overflow);
        acc.grow_add(p0.lo, overflow);
        acc.grow_add(p0.hi, overflow);
        if (has_alo) {
            const Two p1 = two_prod(a.lo, b.e[i], underflow, overflow);
            acc.grow_add(p1.lo, overflow);
            acc.grow_add(p1.hi, overflow);
        }
    }
}

inline Exp<192> exact_dot_two_exp16(
    const Vec2& u,
    const Exp<16>& nx, const Exp<16>& ny, const Exp<16>& nz,
    bool& underflow,
    bool& overflow
) noexcept {
    Exp<192> acc;
    add_two_mul_exp16(acc, u.x, nx, underflow, overflow);
    add_two_mul_exp16(acc, u.y, ny, underflow, overflow);
    add_two_mul_exp16(acc, u.z, nz, underflow, overflow);
    acc.compress(overflow);
    return acc;
}

inline bool exact_rescale_vec_exp16(
    Exp<16>& vx, Exp<16>& vy, Exp<16>& vz,
    double& fx, double& fy, double& fz,
    int& shift_exp,
    bool& overflow
) noexcept {
    vx.compress(overflow);
    vy.compress(overflow);
    vz.compress(overflow);
    if (overflow) {
        return false;
    }
    fx = vx.approx();
    fy = vy.approx();
    fz = vz.approx();
    const double v_scale = std::max(std::abs(fx), std::max(std::abs(fy), std::abs(fz)));
    if (!(v_scale > 0.0) || !std::isfinite(v_scale)) {
        return false;
    }
    const int e_v = -std::ilogb(v_scale);
    const double max_term = std::max(vx.max_abs(), std::max(vy.max_abs(), vz.max_abs()));
    const double scaled_max = std::scalbn(max_term, e_v);
    if (!std::isfinite(scaled_max) || scaled_max > 1e150) {
        return false;
    }
    vx.scale_pow2(e_v);
    vy.scale_pow2(e_v);
    vz.scale_pow2(e_v);
    fx = vx.approx();
    fy = vy.approx();
    fz = vz.approx();
    shift_exp = e_v;
    return true;
}

inline double exact_segment_dist_two(
    const Vec2& sp,
    const Vec2& ep,
    const Vec2& se
) noexcept {
    const double seg_scale = std::max(
        vec2_max_abs_hi(sp),
        std::max(vec2_max_abs_hi(ep), vec2_max_abs_hi(se))
    );
    if (!(seg_scale > 0.0) || !std::isfinite(seg_scale)) {
        return 0.0;
    }
    Vec2 sp_s = sp;
    Vec2 ep_s = ep;
    Vec2 se_s = se;
    int e_seg = 0;
    if (seg_scale < 0.5 || seg_scale > 2.0) {
        e_seg = -std::ilogb(seg_scale);
        scale_vec2(sp_s, e_seg);
        scale_vec2(ep_s, e_seg);
        scale_vec2(se_s, e_seg);
    }

    bool start_uf = false;
    bool start_of = false;
    const Exp<32> d_start = exact_dot_two(sp_s, se_s, start_uf, start_of);
    if (!start_of && d_start.sign() <= 0) {
        return std::scalbn(vec2_norm(sp_s), -e_seg);
    }
    bool end_uf = false;
    bool end_of = false;
    const Exp<32> d_end = exact_dot_two(ep_s, se_s, end_uf, end_of);
    if (!end_of && d_end.sign() >= 0) {
        return std::scalbn(vec2_norm(ep_s), -e_seg);
    }
    const double se_norm = vec2_norm(se_s);
    if (!(se_norm > 0.0) || !std::isfinite(se_norm)) {
        return std::scalbn(vec2_norm(sp_s), -e_seg);
    }

    bool cross_uf = false;
    bool cross_of = false;
    Exp<16> cx, cy, cz;
    exact_cross_two(sp_s, se_s, cx, cy, cz, cross_uf, cross_of);
    double cfx = 0.0, cfy = 0.0, cfz = 0.0;
    int e_c = 0;
    if (!cross_of && exact_rescale_vec_exp16(cx, cy, cz, cfx, cfy, cfz, e_c, cross_of)) {
        if (!(cross_uf && e_c >= 930)) {
            const double d_line = std::scalbn(safe_vec_norm(cfx, cfy, cfz) / se_norm, -e_c);
            if (std::isfinite(d_line)) {
                return std::scalbn(d_line, -e_seg);
            }
        }
    } else if (!cross_of) {
        // Exact collinear point strictly inside segment [start, end].
        const double d_col = cross_uf ? std::min(vec2_norm(sp_s), vec2_norm(ep_s)) : 0.0;
        return std::scalbn(d_col, -e_seg);
    }

    const double sx = se_s.x.hi / se_norm;
    const double sy = se_s.y.hi / se_norm;
    const double sz = se_s.z.hi / se_norm;
    double t_len = dot3(sp_s.x.hi, sp_s.y.hi, sp_s.z.hi, sx, sy, sz);
    if (!(t_len > 0.0)) {
        t_len = 0.0;
    } else if (t_len > se_norm) {
        t_len = se_norm;
    }
    const double d_fb = safe_vec_norm(
        sp_s.x.hi - sx * t_len,
        sp_s.y.hi - sy * t_len,
        sp_s.z.hi - sz * t_len
    );
    return std::scalbn(d_fb, -e_seg);
}

inline double exact_min_edge_dist_two(
    const Vec2& ap, const Vec2& bp, const Vec2& cp,
    const Vec2& ab, const Vec2& bc, const Vec2& ac
) noexcept {
    const Vec2 ca{Two{-ac.x.hi, -ac.x.lo}, Two{-ac.y.hi, -ac.y.lo}, Two{-ac.z.hi, -ac.z.lo}};
    const double d_ab = exact_segment_dist_two(ap, bp, ab);
    const double d_bc = exact_segment_dist_two(bp, cp, bc);
    const double d_ca = exact_segment_dist_two(cp, ap, ca);
    return std::min(d_ab, std::min(d_bc, d_ca));
}

inline bool exact_edge_halfspace_positive(
    const Vec2& edge,
    const Vec2& delta,
    double nfx, double nfy, double nfz
) noexcept {
    Vec2 edge_s = edge;
    Vec2 delta_s = delta;
    int e_edge = 0;
    int e_delta = 0;
    if (!rescale_vec2_unit(edge_s, e_edge) || !rescale_vec2_unit(delta_s, e_delta)) {
        return false;
    }
    bool underflow = false;
    bool overflow = false;
    Exp<16> cx, cy, cz;
    exact_cross_two(edge_s, delta_s, cx, cy, cz, underflow, overflow);
    double cfx = 0.0, cfy = 0.0, cfz = 0.0;
    int e_c = 0;
    if (overflow || !exact_rescale_vec_exp16(cx, cy, cz, cfx, cfy, cfz, e_c, overflow)) {
        return false;
    }
    double uf_err = 0.0;
    if (underflow) {
        if (e_c >= 1020) {
            return false;
        }
        uf_err = 6.0 * std::scalbn(1.0, e_c - 1070);
    }
    const double d = dot3(cfx, cfy, cfz, nfx, nfy, nfz);
    const double abs_sum = std::abs(cfx * nfx) + std::abs(cfy * nfy) + std::abs(cfz * nfz);
    return std::isfinite(d) && std::isfinite(abs_sum) && (d > kExactSignMargin * abs_sum + uf_err);
}

// Exact Euclidean distance safe across all finite IEEE-754 float64 coordinates,
// extreme sliver aspect ratios, and extreme scales (subnormals to DBL_MAX).
// Uses power-of-2 rescaling + exact error-free TwoDiff/TwoProd Shewchuk expansions
// and always upper-bounds interior normal projection by exact closed-edge distance.
inline double point_triangle_dist_exact(
    double px, double py, double pz,
    const Tri& tri
) noexcept {
    double ax = tri.ax, ay = tri.ay, az = tri.az;
    double bx = tri.bx, by = tri.by, bz = tri.bz;
    double cx = tri.cx, cy = tri.cy, cz = tri.cz;

    double raw_scale = std::max(std::abs(ax), std::max(std::abs(ay), std::abs(az)));
    raw_scale = std::max(raw_scale, std::max(std::abs(bx), std::max(std::abs(by), std::abs(bz))));
    raw_scale = std::max(raw_scale, std::max(std::abs(cx), std::max(std::abs(cy), std::abs(cz))));
    raw_scale = std::max(raw_scale, std::max(std::abs(px), std::max(std::abs(py), std::abs(pz))));
    if (!(raw_scale > 0.0)) {
        return 0.0;
    }

    const int e1 = -std::ilogb(raw_scale);
    ax = std::scalbn(ax, e1); ay = std::scalbn(ay, e1); az = std::scalbn(az, e1);
    bx = std::scalbn(bx, e1); by = std::scalbn(by, e1); bz = std::scalbn(bz, e1);
    cx = std::scalbn(cx, e1); cy = std::scalbn(cy, e1); cz = std::scalbn(cz, e1);
    px = std::scalbn(px, e1); py = std::scalbn(py, e1); pz = std::scalbn(pz, e1);

    Vec2 ab = two_diff_vec(bx, by, bz, ax, ay, az);
    Vec2 ac = two_diff_vec(cx, cy, cz, ax, ay, az);
    Vec2 bc = two_diff_vec(cx, cy, cz, bx, by, bz);
    Vec2 ap = two_diff_vec(px, py, pz, ax, ay, az);
    Vec2 bp = two_diff_vec(px, py, pz, bx, by, bz);
    Vec2 cp = two_diff_vec(px, py, pz, cx, cy, cz);

    double d_scale = std::max(vec2_max_abs_hi(ab), std::max(vec2_max_abs_hi(ac), vec2_max_abs_hi(bc)));
    d_scale = std::max(d_scale, std::max(vec2_max_abs_hi(ap), std::max(vec2_max_abs_hi(bp), vec2_max_abs_hi(cp))));
    if (!(d_scale > 0.0)) {
        return 0.0;
    }

    int e2 = 0;
    if (d_scale < 0.5 || d_scale > 2.0) {
        e2 = -std::ilogb(d_scale);
        scale_vec2(ab, e2);
        scale_vec2(ac, e2);
        scale_vec2(bc, e2);
        scale_vec2(ap, e2);
        scale_vec2(bp, e2);
        scale_vec2(cp, e2);
    }

    const double d_edges = exact_min_edge_dist_two(ap, bp, cp, ab, bc, ac);
    double d_best = d_edges;

    Vec2 ab_n = ab;
    Vec2 ac_n = ac;
    int e_ab = 0;
    int e_ac = 0;
    if (rescale_vec2_unit(ab_n, e_ab) && rescale_vec2_unit(ac_n, e_ac)) {
        bool underflow = false;
        bool overflow = false;
        Exp<16> nx, ny, nz;
        exact_cross_two(ab_n, ac_n, nx, ny, nz, underflow, overflow);
        double nfx = 0.0, nfy = 0.0, nfz = 0.0;
        int e_n = 0;
        if (!overflow && exact_rescale_vec_exp16(nx, ny, nz, nfx, nfy, nfz, e_n, overflow) &&
            !(underflow && e_n >= 930)) {
            const bool vc_pos = exact_edge_halfspace_positive(ab, ap, nfx, nfy, nfz);
            const bool vb_pos = exact_edge_halfspace_positive(ap, ac, nfx, nfy, nfz);
            const bool va_pos = exact_edge_halfspace_positive(bc, bp, nfx, nfy, nfz);
            if (va_pos && vb_pos && vc_pos) {
                Vec2 ap_n = ap;
                int e_ap = 0;
                if (rescale_vec2_unit(ap_n, e_ap)) {
                    bool dot_uf = false;
                    bool dot_of = false;
                    const Exp<192> ap_dot_n = exact_dot_two_exp16(ap_n, nx, ny, nz, dot_uf, dot_of);
                    if (!dot_of && !(dot_uf && e_n >= 930)) {
                        const double n_norm = safe_vec_norm(nfx, nfy, nfz);
                        const double h = std::scalbn(std::abs(ap_dot_n.approx()) / n_norm, -e_ap);
                        if (std::isfinite(h) && h < d_best) {
                            d_best = h;
                        }
                    }
                }
            }
        }
    }

    return std::scalbn(d_best, -(e1 + e2));
}

inline double point_triangle_dist_safe(
    double px, double py, double pz,
    const Tri& tri
) noexcept {
    return point_triangle_dist_exact(px, py, pz, tri);
}

// Fast exact squared Euclidean distance from point (px, py, pz) to closed triangle tri.
// Uses Ericson (RTCD 5.1.5) Voronoi regions in local vertex coordinates with rigorous
// error bounds on the normal, barycentric determinants, and height projection. Any
// potential cancellation, near-plane query, or extreme scale falls back to exact
// Shewchuk-style expansion arithmetic (point_triangle_dist_exact).
inline double point_triangle_dist_sq(
    double px, double py, double pz,
    const Tri& tri
) noexcept {
    const double abx = tri.bx - tri.ax;
    const double aby = tri.by - tri.ay;
    const double abz = tri.bz - tri.az;

    const double acx = tri.cx - tri.ax;
    const double acy = tri.cy - tri.ay;
    const double acz = tri.cz - tri.az;

    const double apx = px - tri.ax;
    const double apy = py - tri.ay;
    const double apz = pz - tri.az;
    const double d1 = dot3(abx, aby, abz, apx, apy, apz);
    const double d2 = dot3(acx, acy, acz, apx, apy, apz);
    if (d1 <= 0.0 && d2 <= 0.0) {
        return dot3(apx, apy, apz, apx, apy, apz);
    }

    const double bcx = tri.cx - tri.bx;
    const double bcy = tri.cy - tri.by;
    const double bcz = tri.cz - tri.bz;
    const double bpx = px - tri.bx;
    const double bpy = py - tri.by;
    const double bpz = pz - tri.bz;
    const double d3 = dot3(abx, aby, abz, bpx, bpy, bpz);
    const double db = dot3(bcx, bcy, bcz, bpx, bpy, bpz);
    if (d3 >= 0.0 && db <= 0.0) {
        return dot3(bpx, bpy, bpz, bpx, bpy, bpz);
    }

    const double cpx = px - tri.cx;
    const double cpy = py - tri.cy;
    const double cpz = pz - tri.cz;
    const double d6 = dot3(acx, acy, acz, cpx, cpy, cpz);
    const double dc = dot3(bcx, bcy, bcz, cpx, cpy, cpz);
    if (d6 >= 0.0 && dc >= 0.0) {
        return dot3(cpx, cpy, cpz, cpx, cpy, cpz);
    }

    const double ab2 = dot3(abx, aby, abz, abx, aby, abz);
    const double ac2 = dot3(acx, acy, acz, acx, acy, acz);
    const double bc2 = dot3(bcx, bcy, bcz, bcx, bcy, bcz);
    const double max_edge2 = std::max(ab2, std::max(ac2, bc2));

    const double p1x = aby * acz;
    const double p2x = abz * acy;
    const double p1y = abz * acx;
    const double p2y = abx * acz;
    const double p1z = abx * acy;
    const double p2z = aby * acx;
    const double nx = p1x - p2x;
    const double ny = p1y - p2y;
    const double nz = p1z - p2z;
    const double n2 = dot3(nx, ny, nz, nx, ny, nz);

    const double sx = std::abs(p1x) + std::abs(p2x);
    const double sy = std::abs(p1y) + std::abs(p2y);
    const double sz = std::abs(p1z) + std::abs(p2z);
    const double s2 = sx * sx + sy * sy + sz * sz;

    if (!std::isfinite(max_edge2) || !std::isfinite(n2) || !std::isfinite(s2) ||
        (max_edge2 > 0.0 && max_edge2 < kMinSqSafeEdge2) ||
        !(n2 > 0.0) || s2 > kMaxNormalCond2 * n2) {
        const double d = point_triangle_dist_exact(px, py, pz, tri);
        return d * d;
    }

    const double ap2 = dot3(apx, apy, apz, apx, apy, apz);
    const double bp2 = dot3(bpx, bpy, bpz, bpx, bpy, bpz);
    const double cp2 = dot3(cpx, cpy, cpz, cpx, cpy, cpz);

    const double d4 = dot3(acx, acy, acz, bpx, bpy, bpz);
    const double vc = d1 * d4 - d3 * d2;
    const double err_vc = kCrossRoundoff * max_edge2 * std::max(ap2, bp2);
    if (!std::isfinite(vc) || !std::isfinite(err_vc) ||
        !(err_vc > std::numeric_limits<double>::min()) || std::abs(vc) <= err_vc) {
        const double d = point_triangle_dist_exact(px, py, pz, tri);
        return d * d;
    }
    if (vc < 0.0 && d1 >= 0.0 && d3 <= 0.0) {
        const double d2_ab = clamped_edge_residual_sq(apx, apy, apz, abx, aby, abz, d1, ab2);
        if (d2_ab <= kEdgeExactRelSq * ab2) {
            const double d = point_triangle_dist_exact(px, py, pz, tri);
            return d * d;
        }
        return d2_ab;
    }

    const double d5 = dot3(abx, aby, abz, cpx, cpy, cpz);
    const double vb = d5 * d2 - d1 * d6;
    const double err_vb = kCrossRoundoff * max_edge2 * std::max(ap2, cp2);
    if (!std::isfinite(vb) || !std::isfinite(err_vb) ||
        !(err_vb > std::numeric_limits<double>::min()) || std::abs(vb) <= err_vb) {
        const double d = point_triangle_dist_exact(px, py, pz, tri);
        return d * d;
    }
    if (vb < 0.0 && d2 >= 0.0 && d6 <= 0.0) {
        const double d2_ac = clamped_edge_residual_sq(apx, apy, apz, acx, acy, acz, d2, ac2);
        if (d2_ac <= kEdgeExactRelSq * ac2) {
            const double d = point_triangle_dist_exact(px, py, pz, tri);
            return d * d;
        }
        return d2_ac;
    }

    const double va = d3 * d6 - d5 * d4;
    const double err_va = kCrossRoundoff * max_edge2 * std::max(bp2, cp2);
    if (!std::isfinite(va) || !std::isfinite(err_va) ||
        !(err_va > std::numeric_limits<double>::min()) || std::abs(va) <= err_va) {
        const double d = point_triangle_dist_exact(px, py, pz, tri);
        return d * d;
    }
    if (va < 0.0 && db >= 0.0 && dc <= 0.0) {
        const double d2_bc = clamped_edge_residual_sq(bpx, bpy, bpz, bcx, bcy, bcz, db, bc2);
        if (d2_bc <= kEdgeExactRelSq * bc2) {
            const double d = point_triangle_dist_exact(px, py, pz, tri);
            return d * d;
        }
        return d2_bc;
    }

    if (va < 0.0 || vb < 0.0 || vc < 0.0) {
        const double d2_e = min_edge_dist_sq(px, py, pz, tri);
        if (d2_e <= kEdgeExactRelSq * max_edge2) {
            const double d = point_triangle_dist_exact(px, py, pz, tri);
            return d * d;
        }
        return d2_e;
    }

    // Interior projection: fast direct normal distance only when error bound guarantees
    // relative accuracy <= kFastHRelTol; otherwise use exact expansion arithmetic.
    const double n_dot_ap = dot3(apx, apy, apz, nx, ny, nz);
    const double n_dot_ap2 = n_dot_ap * n_dot_ap;
    const double h_err2 = (kNormalErrFactor * kNormalErrFactor) * s2 * ap2;
    if (!std::isfinite(n_dot_ap2) || !std::isfinite(h_err2) ||
        h_err2 > kFastHRelTol2 * n_dot_ap2) {
        const double d = point_triangle_dist_exact(px, py, pz, tri);
        return d * d;
    }
    const double dist_sq = n_dot_ap2 / n2;
    if (!std::isfinite(dist_sq)) {
        const double d = point_triangle_dist_exact(px, py, pz, tri);
        return d * d;
    }
    return dist_sq;
}

inline double aabb_dist_sq(const BvhNode& node, double px, double py, double pz) noexcept {
    const double dx = std::max(0.0, std::max(node.min_x - px, px - node.max_x));
    const double dy = std::max(0.0, std::max(node.min_y - py, py - node.max_y));
    const double dz = std::max(0.0, std::max(node.min_z - pz, pz - node.max_z));
    return dx * dx + dy * dy + dz * dz;
}

inline double safe_aabb_dist(const BvhNode& node, double px, double py, double pz) noexcept {
    const double dx = std::max(safe_diff_pos(node.min_x, px), safe_diff_pos(px, node.max_x));
    const double dy = std::max(safe_diff_pos(node.min_y, py), safe_diff_pos(py, node.max_y));
    const double dz = std::max(safe_diff_pos(node.min_z, pz), safe_diff_pos(pz, node.max_z));
    return safe_vec_norm(dx, dy, dz);
}

inline void pad_bound(double& lo, double& hi) noexcept {
    const double scale = std::max(std::abs(lo), std::abs(hi));
    const double pad = scale * kBoundPadFactor;
    if (std::isfinite(pad) && pad > 0.0) {
        const double plo = lo - pad;
        const double phi = hi + pad;
        if (std::isfinite(plo)) lo = plo;
        if (std::isfinite(phi)) hi = phi;
    }
}

inline void pad_bound_ray(double& lo, double& hi, double base_pad) noexcept {
    const double scale = std::max(std::abs(lo), std::abs(hi));
    const double half_span = 0.5 * hi - 0.5 * lo;
    const double span_pad = std::isfinite(half_span) && half_span > 0.0
        ? (2.0 * kRayBoxPadRel * half_span)
        : 0.0;
    const double coord_pad = scale * kRayCoordPadFactor;
    double pad = std::max(base_pad, std::max(span_pad, coord_pad));
    if (!std::isfinite(pad)) {
        pad = std::isfinite(span_pad) ? std::max(span_pad, coord_pad) : coord_pad;
    }
    if (std::isfinite(pad) && pad > 0.0) {
        const double plo = lo - pad;
        const double phi = hi + pad;
        if (std::isfinite(plo)) lo = plo;
        if (std::isfinite(phi)) hi = phi;
    }
}

void build_bvh_nodes_and_order(
    const double* vertices,
    const int64_t* faces,
    uint32_t n_faces,
    bool pad_for_rays,
    std::vector<BvhNode>& nodes,
    std::vector<uint32_t>& order
) {
    struct FaceBox {
        double min_x, min_y, min_z;
        double max_x, max_y, max_z;
        double cx, cy, cz;
    };

    std::vector<FaceBox> boxes(n_faces);
    order.resize(n_faces);
    double g_min_x = 0.0, g_min_y = 0.0, g_min_z = 0.0;
    double g_max_x = 0.0, g_max_y = 0.0, g_max_z = 0.0;
    for (uint32_t i = 0; i < n_faces; ++i) {
        const int64_t f0 = faces[static_cast<size_t>(i) * 3 + 0];
        const int64_t f1 = faces[static_cast<size_t>(i) * 3 + 1];
        const int64_t f2 = faces[static_cast<size_t>(i) * 3 + 2];

        const double ax = vertices[static_cast<size_t>(f0) * 3 + 0];
        const double ay = vertices[static_cast<size_t>(f0) * 3 + 1];
        const double az = vertices[static_cast<size_t>(f0) * 3 + 2];

        const double bx = vertices[static_cast<size_t>(f1) * 3 + 0];
        const double by = vertices[static_cast<size_t>(f1) * 3 + 1];
        const double bz = vertices[static_cast<size_t>(f1) * 3 + 2];

        const double cx = vertices[static_cast<size_t>(f2) * 3 + 0];
        const double cy = vertices[static_cast<size_t>(f2) * 3 + 1];
        const double cz = vertices[static_cast<size_t>(f2) * 3 + 2];

        FaceBox b;
        b.min_x = std::min(ax, std::min(bx, cx));
        b.min_y = std::min(ay, std::min(by, cy));
        b.min_z = std::min(az, std::min(bz, cz));
        b.max_x = std::max(ax, std::max(bx, cx));
        b.max_y = std::max(ay, std::max(by, cy));
        b.max_z = std::max(az, std::max(bz, cz));
        b.cx = safe_midpoint(b.min_x, b.max_x);
        b.cy = safe_midpoint(b.min_y, b.max_y);
        b.cz = safe_midpoint(b.min_z, b.max_z);
        boxes[i] = b;
        order[i] = i;
        if (i == 0) {
            g_min_x = b.min_x; g_min_y = b.min_y; g_min_z = b.min_z;
            g_max_x = b.max_x; g_max_y = b.max_y; g_max_z = b.max_z;
        } else {
            g_min_x = std::min(g_min_x, b.min_x);
            g_min_y = std::min(g_min_y, b.min_y);
            g_min_z = std::min(g_min_z, b.min_z);
            g_max_x = std::max(g_max_x, b.max_x);
            g_max_y = std::max(g_max_y, b.max_y);
            g_max_z = std::max(g_max_z, b.max_z);
        }
    }

    double ray_base_pad = 0.0;
    if (pad_for_rays) {
        const double dx = g_max_x - g_min_x;
        const double dy = g_max_y - g_min_y;
        const double dz = g_max_z - g_min_z;
        const double diag = safe_vec_norm(dx, dy, dz);
        if (std::isfinite(diag)) {
            ray_base_pad = kRayBoxPadRel * std::max(diag, 1.0);
        }
    }

    nodes.clear();
    nodes.reserve(static_cast<size_t>(n_faces));
    nodes.push_back(BvhNode{0, 0, 0, 0, 0, 0, 0, 0, 0, 0});

    std::vector<BuildTask> stack;
    stack.reserve(128);
    stack.push_back(BuildTask{0, 0, n_faces});

    while (!stack.empty()) {
        const BuildTask task = stack.back();
        stack.pop_back();

        const FaceBox& first_box = boxes[order[task.start]];
        double min_x = first_box.min_x;
        double min_y = first_box.min_y;
        double min_z = first_box.min_z;
        double max_x = first_box.max_x;
        double max_y = first_box.max_y;
        double max_z = first_box.max_z;

        double cmin_x = first_box.cx;
        double cmin_y = first_box.cy;
        double cmin_z = first_box.cz;
        double cmax_x = first_box.cx;
        double cmax_y = first_box.cy;
        double cmax_z = first_box.cz;

        for (uint32_t k = task.start + 1; k < task.end; ++k) {
            const FaceBox& b = boxes[order[k]];
            min_x = std::min(min_x, b.min_x);
            min_y = std::min(min_y, b.min_y);
            min_z = std::min(min_z, b.min_z);
            max_x = std::max(max_x, b.max_x);
            max_y = std::max(max_y, b.max_y);
            max_z = std::max(max_z, b.max_z);

            cmin_x = std::min(cmin_x, b.cx);
            cmin_y = std::min(cmin_y, b.cy);
            cmin_z = std::min(cmin_z, b.cz);
            cmax_x = std::max(cmax_x, b.cx);
            cmax_y = std::max(cmax_y, b.cy);
            cmax_z = std::max(cmax_z, b.cz);
        }

        if (pad_for_rays) {
            pad_bound_ray(min_x, max_x, ray_base_pad);
            pad_bound_ray(min_y, max_y, ray_base_pad);
            pad_bound_ray(min_z, max_z, ray_base_pad);
        } else {
            pad_bound(min_x, max_x);
            pad_bound(min_y, max_y);
            pad_bound(min_z, max_z);
        }

        BvhNode& node = nodes[task.node_idx];
        node.min_x = min_x;
        node.min_y = min_y;
        node.min_z = min_z;
        node.max_x = max_x;
        node.max_y = max_y;
        node.max_z = max_z;

        const uint32_t count = task.end - task.start;
        if (count <= kLeafSize) {
            node.first = task.start;
            node.count = count;
            continue;
        }

        const double ex = 0.5 * cmax_x - 0.5 * cmin_x;
        const double ey = 0.5 * cmax_y - 0.5 * cmin_y;
        const double ez = 0.5 * cmax_z - 0.5 * cmin_z;
        int axis = 0;
        if (ey > ex && ey >= ez) {
            axis = 1;
        } else if (ez > ex && ez > ey) {
            axis = 2;
        }

        const uint32_t mid = task.start + (count / 2);
        auto coord = [&boxes, axis](uint32_t idx) noexcept -> double {
            const FaceBox& b = boxes[idx];
            return (axis == 0) ? b.cx : ((axis == 1) ? b.cy : b.cz);
        };
        auto cmp = [&coord](uint32_t lhs, uint32_t rhs) noexcept -> bool {
            const double cl = coord(lhs);
            const double cr = coord(rhs);
            if (cl < cr) return true;
            if (cr < cl) return false;
            return lhs < rhs;
        };
        std::nth_element(
            order.begin() + static_cast<std::ptrdiff_t>(task.start),
            order.begin() + static_cast<std::ptrdiff_t>(mid),
            order.begin() + static_cast<std::ptrdiff_t>(task.end),
            cmp
        );

        if (nodes.size() > static_cast<size_t>(std::numeric_limits<uint32_t>::max()) - 2) {
            throw std::length_error("BVH node count exceeds uint32_t index capacity");
        }
        const uint32_t left_idx = static_cast<uint32_t>(nodes.size());
        nodes[task.node_idx].first = left_idx;
        nodes[task.node_idx].count = 0;
        nodes.push_back(BvhNode{0, 0, 0, 0, 0, 0, 0, 0, 0, 0});
        nodes.push_back(BvhNode{0, 0, 0, 0, 0, 0, 0, 0, 0, 0});

        stack.push_back(BuildTask{left_idx + 1, mid, task.end});
        stack.push_back(BuildTask{left_idx, task.start, mid});
    }
}

void build_bvh(
    const double* vertices,
    const int64_t* faces,
    uint32_t n_faces,
    std::vector<BvhNode>& nodes,
    std::vector<Tri>& tris
) {
    std::vector<uint32_t> order;
    build_bvh_nodes_and_order(vertices, faces, n_faces, false, nodes, order);

    // Store triangles contiguously in leaf order for cache-friendly traversal.
    tris.resize(n_faces);
    for (uint32_t k = 0; k < n_faces; ++k) {
        const size_t fi = static_cast<size_t>(order[k]);
        const size_t f0 = static_cast<size_t>(faces[fi * 3 + 0]) * 3;
        const size_t f1 = static_cast<size_t>(faces[fi * 3 + 1]) * 3;
        const size_t f2 = static_cast<size_t>(faces[fi * 3 + 2]) * 3;
        tris[k] = Tri{
            vertices[f0 + 0], vertices[f0 + 1], vertices[f0 + 2],
            vertices[f1 + 0], vertices[f1 + 1], vertices[f1 + 2],
            vertices[f2 + 0], vertices[f2 + 1], vertices[f2 + 2],
        };
    }
}

void query_range(
    const BvhNode* nodes,
    const Tri* tris,
    const double* queries,
    int64_t q_begin,
    int64_t q_end,
    double max_dist,
    double init_best_d2,
    double* out_dist
) noexcept {
    StackItem stack[kMaxStackDepth];
    const BvhNode& root = nodes[0];

    for (int64_t q = q_begin; q < q_end; ++q) {
        const size_t base = static_cast<size_t>(q) * 3;
        const double px = queries[base + 0];
        const double py = queries[base + 1];
        const double pz = queries[base + 2];

        double best_d2 = init_best_d2;
        const double root_d2 = aabb_dist_sq(root, px, py, pz);
        if (std::isfinite(best_d2) && root_d2 >= best_d2) {
            out_dist[q] = max_dist;
            continue;
        }

        int sp = 0;
        stack[sp++] = StackItem{root_d2, 0, 0};

        while (sp > 0) {
            const StackItem item = stack[--sp];
            if (std::isfinite(best_d2) && item.dist >= best_d2) {
                continue;
            }
            const BvhNode& node = nodes[item.node_idx];
            if (node.count > 0) {
                const uint32_t end = node.first + node.count;
                for (uint32_t k = node.first; k < end; ++k) {
                    const double d2 = point_triangle_dist_sq(px, py, pz, tris[k]);
                    if (d2 < best_d2) {
                        best_d2 = d2;
                    }
                }
                continue;
            }

            const uint32_t left_idx = node.first;
            const uint32_t right_idx = left_idx + 1;
            const double d_left = aabb_dist_sq(nodes[left_idx], px, py, pz);
            const double d_right = aabb_dist_sq(nodes[right_idx], px, py, pz);

            const bool push_left = !std::isfinite(best_d2) || d_left < best_d2;
            const bool push_right = !std::isfinite(best_d2) || d_right < best_d2;
            if (push_left && push_right) {
                if (d_left <= d_right) {
                    stack[sp++] = StackItem{d_right, right_idx, 0};
                    stack[sp++] = StackItem{d_left, left_idx, 0};
                } else {
                    stack[sp++] = StackItem{d_left, left_idx, 0};
                    stack[sp++] = StackItem{d_right, right_idx, 0};
                }
            } else if (push_left) {
                stack[sp++] = StackItem{d_left, left_idx, 0};
            } else if (push_right) {
                stack[sp++] = StackItem{d_right, right_idx, 0};
            }
        }

        double dist = std::isfinite(best_d2) ? std::sqrt(best_d2) : max_dist;
        if (!(dist < max_dist)) {
            dist = max_dist;
        }
        out_dist[q] = dist;
    }
}

void query_range_safe(
    const BvhNode* nodes,
    const Tri* tris,
    const double* queries,
    int64_t q_begin,
    int64_t q_end,
    double max_dist,
    double* out_dist
) noexcept {
    StackItem stack[kMaxStackDepth];
    const BvhNode& root = nodes[0];

    for (int64_t q = q_begin; q < q_end; ++q) {
        const size_t base = static_cast<size_t>(q) * 3;
        const double px = queries[base + 0];
        const double py = queries[base + 1];
        const double pz = queries[base + 2];

        double best_d = max_dist;
        const double root_d = safe_aabb_dist(root, px, py, pz);
        if (root_d >= best_d) {
            out_dist[q] = max_dist;
            continue;
        }

        int sp = 0;
        stack[sp++] = StackItem{root_d, 0, 0};

        while (sp > 0) {
            const StackItem item = stack[--sp];
            if (item.dist >= best_d) {
                continue;
            }
            const BvhNode& node = nodes[item.node_idx];
            if (node.count > 0) {
                const uint32_t end = node.first + node.count;
                for (uint32_t k = node.first; k < end; ++k) {
                    const double d = point_triangle_dist_safe(px, py, pz, tris[k]);
                    if (d < best_d) {
                        best_d = d;
                    }
                }
                continue;
            }

            const uint32_t left_idx = node.first;
            const uint32_t right_idx = left_idx + 1;
            const double d_left = safe_aabb_dist(nodes[left_idx], px, py, pz);
            const double d_right = safe_aabb_dist(nodes[right_idx], px, py, pz);

            const bool push_left = d_left < best_d;
            const bool push_right = d_right < best_d;
            if (push_left && push_right) {
                if (d_left <= d_right) {
                    stack[sp++] = StackItem{d_right, right_idx, 0};
                    stack[sp++] = StackItem{d_left, left_idx, 0};
                } else {
                    stack[sp++] = StackItem{d_left, left_idx, 0};
                    stack[sp++] = StackItem{d_right, right_idx, 0};
                }
            } else if (push_left) {
                stack[sp++] = StackItem{d_left, left_idx, 0};
            } else if (push_right) {
                stack[sp++] = StackItem{d_right, right_idx, 0};
            }
        }

        if (!(best_d < max_dist)) {
            best_d = max_dist;
        }
        out_dist[q] = best_d;
    }
}

struct WindingTri {
    double ax, ay, az;
    double bx, by, bz;
    double cx, cy, cz;
    double fnx, fny, fnz;
};

struct RayTri {
    double ax, ay, az;
    double e1x, e1y, e1z;
    double e2x, e2y, e2z;
    double fn_ux, fn_uy, fn_uz;
    int64_t f0, f1, f2;
    uint32_t orig_face;
    uint32_t pad0;
};

struct RayHitCand {
    double tt;
    double cos_val;
    int64_t face;
};

inline void neumaier_add(double& sum, double& comp, double val) noexcept {
    const double t = sum + val;
    if (std::abs(sum) >= std::abs(val)) {
        comp += (sum - t) + val;
    } else {
        comp += (val - t) + sum;
    }
    sum = t;
}

inline double solid_angle_face_safe(
    double px, double py, double pz,
    const WindingTri& tri
) noexcept {
    const double raw_ax = tri.ax - px;
    const double raw_ay = tri.ay - py;
    const double raw_az = tri.az - pz;
    const double raw_bx = tri.bx - px;
    const double raw_by = tri.by - py;
    const double raw_bz = tri.bz - pz;
    const double raw_cx = tri.cx - px;
    const double raw_cy = tri.cy - py;
    const double raw_cz = tri.cz - pz;

    double m = std::max(std::abs(raw_ax), std::max(std::abs(raw_ay), std::abs(raw_az)));
    m = std::max(m, std::max(std::abs(raw_bx), std::max(std::abs(raw_by), std::abs(raw_bz))));
    m = std::max(m, std::max(std::abs(raw_cx), std::max(std::abs(raw_cy), std::abs(raw_cz))));
    if (!(m > 0.0)) {
        return 0.0;
    }

    const int e_v = std::isfinite(m) ? -std::ilogb(m) : -1020;
    const double ax = std::scalbn(raw_ax, e_v);
    const double ay = std::scalbn(raw_ay, e_v);
    const double az = std::scalbn(raw_az, e_v);
    const double bx = std::scalbn(raw_bx, e_v);
    const double by = std::scalbn(raw_by, e_v);
    const double bz = std::scalbn(raw_bz, e_v);
    const double cx = std::scalbn(raw_cx, e_v);
    const double cy = std::scalbn(raw_cy, e_v);
    const double cz = std::scalbn(raw_cz, e_v);

    const double la = safe_vec_norm(ax, ay, az);
    const double lb = safe_vec_norm(bx, by, bz);
    const double lc = safe_vec_norm(cx, cy, cz);
    if (!(la > 0.0) || !(lb > 0.0) || !(lc > 0.0)) {
        return 0.0;
    }
    const double den = la * lb * lc +
                       dot3(ax, ay, az, bx, by, bz) * lc +
                       dot3(bx, by, bz, cx, cy, cz) * la +
                       dot3(cx, cy, cz, ax, ay, az) * lb;

    double raw_e1x = tri.bx - tri.ax;
    double raw_e1y = tri.by - tri.ay;
    double raw_e1z = tri.bz - tri.az;
    double raw_e2x = tri.cx - tri.ax;
    double raw_e2y = tri.cy - tri.ay;
    double raw_e2z = tri.cz - tri.az;
    int e_pre = 0;
    if (!std::isfinite(raw_e1x) || !std::isfinite(raw_e1y) || !std::isfinite(raw_e1z) ||
        !std::isfinite(raw_e2x) || !std::isfinite(raw_e2y) || !std::isfinite(raw_e2z)) {
        e_pre = -1;
        raw_e1x = std::scalbn(tri.bx, -1) - std::scalbn(tri.ax, -1);
        raw_e1y = std::scalbn(tri.by, -1) - std::scalbn(tri.ay, -1);
        raw_e1z = std::scalbn(tri.bz, -1) - std::scalbn(tri.az, -1);
        raw_e2x = std::scalbn(tri.cx, -1) - std::scalbn(tri.ax, -1);
        raw_e2y = std::scalbn(tri.cy, -1) - std::scalbn(tri.ay, -1);
        raw_e2z = std::scalbn(tri.cz, -1) - std::scalbn(tri.az, -1);
    }
    const double m1 = std::max(std::abs(raw_e1x), std::max(std::abs(raw_e1y), std::abs(raw_e1z)));
    const double m2 = std::max(std::abs(raw_e2x), std::max(std::abs(raw_e2y), std::abs(raw_e2z)));
    if (!(m1 > 0.0) || !(m2 > 0.0)) {
        return std::atan2(0.0, den);
    }
    const int e1s = std::isfinite(m1) ? -std::ilogb(m1) : -1020;
    const int e2s = std::isfinite(m2) ? -std::ilogb(m2) : -1020;
    const double e1x = std::scalbn(raw_e1x, e1s);
    const double e1y = std::scalbn(raw_e1y, e1s);
    const double e1z = std::scalbn(raw_e1z, e1s);
    const double e2x = std::scalbn(raw_e2x, e2s);
    const double e2y = std::scalbn(raw_e2y, e2s);
    const double e2z = std::scalbn(raw_e2z, e2s);
    const double fnx = e1y * e2z - e1z * e2y;
    const double fny = e1z * e2x - e1x * e2z;
    const double fnz = e1x * e2y - e1y * e2x;
    const double num_s = dot3(ax, ay, az, fnx, fny, fnz);
    const int shift = 2 * (e_v - e_pre) - e1s - e2s;
    const double num = std::scalbn(num_s, shift);
    return std::atan2(num, den);
}

inline double solid_angle_face_fast(
    double px, double py, double pz,
    const WindingTri& tri
) noexcept {
    const double ax = tri.ax - px;
    const double ay = tri.ay - py;
    const double az = tri.az - pz;
    const double bx = tri.bx - px;
    const double by = tri.by - py;
    const double bz = tri.bz - pz;
    const double cx = tri.cx - px;
    const double cy = tri.cy - py;
    const double cz = tri.cz - pz;
    const double la = std::sqrt(ax * ax + ay * ay + az * az);
    const double lb = std::sqrt(bx * bx + by * by + bz * bz);
    const double lc = std::sqrt(cx * cx + cy * cy + cz * cz);
    if (!(la > 0.0) || !(lb > 0.0) || !(lc > 0.0)) {
        return 0.0;
    }
    const double ab = ax * bx + ay * by + az * bz;
    const double bc = bx * cx + by * cy + bz * cz;
    const double ca = cx * ax + cy * ay + cz * az;
    const double num = ax * tri.fnx + ay * tri.fny + az * tri.fnz;
    const double den = la * lb * lc + ab * lc + bc * la + ca * lb;
    return std::atan2(num, den);
}

void winding_range(
    const WindingTri* tris,
    size_t n_faces,
    const double* queries,
    int64_t q_begin,
    int64_t q_end,
    bool fast_safe,
    double* out_winding
) noexcept {
    if (!fast_safe) {
        for (int64_t q = q_begin; q < q_end; ++q) {
            const size_t base = static_cast<size_t>(q) * 3;
            const double px = queries[base + 0];
            const double py = queries[base + 1];
            const double pz = queries[base + 2];
            double sum = 0.0;
            double comp = 0.0;
            for (size_t fi = 0; fi < n_faces; ++fi) {
                neumaier_add(sum, comp, solid_angle_face_safe(px, py, pz, tris[fi]));
            }
            out_winding[q] = (sum + comp) / kTwoPi;
        }
        return;
    }

    int64_t q = q_begin;
    for (; q + 3 < q_end; q += 4) {
        const size_t b0 = static_cast<size_t>(q + 0) * 3;
        const size_t b1 = static_cast<size_t>(q + 1) * 3;
        const size_t b2 = static_cast<size_t>(q + 2) * 3;
        const size_t b3 = static_cast<size_t>(q + 3) * 3;
        const double p0x = queries[b0 + 0], p0y = queries[b0 + 1], p0z = queries[b0 + 2];
        const double p1x = queries[b1 + 0], p1y = queries[b1 + 1], p1z = queries[b1 + 2];
        const double p2x = queries[b2 + 0], p2y = queries[b2 + 1], p2z = queries[b2 + 2];
        const double p3x = queries[b3 + 0], p3y = queries[b3 + 1], p3z = queries[b3 + 2];

        double s0 = 0.0, c0 = 0.0;
        double s1 = 0.0, c1 = 0.0;
        double s2 = 0.0, c2 = 0.0;
        double s3 = 0.0, c3 = 0.0;
        for (size_t fi = 0; fi < n_faces; ++fi) {
            const WindingTri& tri = tris[fi];
            neumaier_add(s0, c0, solid_angle_face_fast(p0x, p0y, p0z, tri));
            neumaier_add(s1, c1, solid_angle_face_fast(p1x, p1y, p1z, tri));
            neumaier_add(s2, c2, solid_angle_face_fast(p2x, p2y, p2z, tri));
            neumaier_add(s3, c3, solid_angle_face_fast(p3x, p3y, p3z, tri));
        }
        out_winding[q + 0] = (s0 + c0) / kTwoPi;
        out_winding[q + 1] = (s1 + c1) / kTwoPi;
        out_winding[q + 2] = (s2 + c2) / kTwoPi;
        out_winding[q + 3] = (s3 + c3) / kTwoPi;
    }

    for (; q < q_end; ++q) {
        const size_t base = static_cast<size_t>(q) * 3;
        const double px = queries[base + 0];
        const double py = queries[base + 1];
        const double pz = queries[base + 2];
        double sum = 0.0;
        double comp = 0.0;
        for (size_t fi = 0; fi < n_faces; ++fi) {
            neumaier_add(sum, comp, solid_angle_face_fast(px, py, pz, tris[fi]));
        }
        out_winding[q] = (sum + comp) / kTwoPi;
    }
}

inline bool slab_update(
    double bmin,
    double bmax,
    double orig,
    double dir,
    double inv_dir,
    bool finite_inv,
    double& tmin,
    double& tmax
) noexcept {
    if (finite_inv) {
        const double t1 = (bmin - orig) * inv_dir;
        const double t2 = (bmax - orig) * inv_dir;
        if (std::isnan(t1) || std::isnan(t2)) {
            return true;
        }
        const double smin = std::min(t1, t2);
        const double smax = std::max(t1, t2);
        if (smin > tmin) tmin = smin;
        if (smax < tmax) tmax = smax;
        return true;
    }
    if (!(std::abs(dir) > 0.0)) {
        return !(orig < bmin || orig > bmax);
    }
    const double t1 = (bmin - orig) / dir;
    const double t2 = (bmax - orig) / dir;
    if (std::isnan(t1) || std::isnan(t2)) {
        return true;
    }
    const double smin = std::min(t1, t2);
    const double smax = std::max(t1, t2);
    if (smin > tmin) tmin = smin;
    if (smax < tmax) tmax = smax;
    return true;
}

inline bool ray_aabb_intersect(
    const BvhNode& node,
    double ox, double oy, double oz,
    double dx, double dy, double dz,
    double inv_dx, double inv_dy, double inv_dz,
    bool finite_inv_x, bool finite_inv_y, bool finite_inv_z,
    double t_lo_bound,
    double t_hi_bound,
    double& out_t_near
) noexcept {
    double tmin = 0.0;
    double tmax = std::numeric_limits<double>::infinity();
    if (!slab_update(node.min_x, node.max_x, ox, dx, inv_dx, finite_inv_x, tmin, tmax)) {
        return false;
    }
    if (!slab_update(node.min_y, node.max_y, oy, dy, inv_dy, finite_inv_y, tmin, tmax)) {
        return false;
    }
    if (!slab_update(node.min_z, node.max_z, oz, dz, inv_dz, finite_inv_z, tmin, tmax)) {
        return false;
    }
    const double padded_min = (tmin >= 0.0) ? (tmin * kRaySlabPadLo) : (tmin * kRaySlabPadHi);
    const double padded_max = (tmax >= 0.0) ? (tmax * kRaySlabPadHi) : (tmax * kRaySlabPadLo);
    if (padded_min > padded_max) {
        return false;
    }
    if (padded_max < t_lo_bound || padded_min > t_hi_bound) {
        return false;
    }
    out_t_near = padded_min;
    return true;
}

inline bool ray_face_excluded(
    const RayTri& tri,
    int64_t ov,
    int64_t of_idx
) noexcept {
    if (ov >= 0 && (tri.f0 == ov || tri.f1 == ov || tri.f2 == ov)) {
        return true;
    }
    if (of_idx >= 0 && static_cast<int64_t>(tri.orig_face) == of_idx) {
        return true;
    }
    return false;
}

inline bool ray_triangle_hit(
    const RayTri& tri,
    double ox, double oy, double oz,
    double dx, double dy, double dz,
    double t_min,
    double reach,
    double& out_tt
) noexcept {
    const double pvx = dy * tri.e2z - dz * tri.e2y;
    const double pvy = dz * tri.e2x - dx * tri.e2z;
    const double pvz = dx * tri.e2y - dy * tri.e2x;
    const double det = tri.e1x * pvx + tri.e1y * pvy + tri.e1z * pvz;
    if (!(std::abs(det) > kRayDetTol)) {
        return false;
    }
    const double inv = 1.0 / det;
    const double tvx = ox - tri.ax;
    const double tvy = oy - tri.ay;
    const double tvz = oz - tri.az;
    const double u = (tvx * pvx + tvy * pvy + tvz * pvz) * inv;
    const double qvx = tvy * tri.e1z - tvz * tri.e1y;
    const double qvy = tvz * tri.e1x - tvx * tri.e1z;
    const double qvz = tvx * tri.e1y - tvy * tri.e1x;
    const double w = (dx * qvx + dy * qvy + dz * qvz) * inv;
    const double tt = (tri.e2x * qvx + tri.e2y * qvy + tri.e2z * qvz) * inv;
    if (u >= -kRayBaryTol && w >= -kRayBaryTol && (u + w) <= 1.0 + kRayBaryTol &&
        tt > t_min && tt <= reach) {
        out_tt = tt;
        return true;
    }
    return false;
}

inline bool better_exit_hit(
    double cand_cos,
    int64_t cand_face,
    double best_cos,
    int64_t best_face
) noexcept {
    if (best_face < 0) {
        return true;
    }
    if (cand_cos < best_cos) {
        return true;
    }
    if (!(best_cos < cand_cos) && cand_face < best_face) {
        return true;
    }
    return false;
}

void ray_range(
    const BvhNode* nodes,
    const RayTri* tris,
    const double* origins,
    const double* directions,
    const int64_t* own_vertex,
    const int64_t* own_face,
    int64_t r_begin,
    int64_t r_end,
    double t_min,
    double reach,
    double* out_t1,
    int64_t* out_face
) noexcept {
    StackItem stack[kMaxStackDepth];
    RayHitCand cands[kMaxRayCands];
    const BvhNode& root = nodes[0];
    const double inf = std::numeric_limits<double>::infinity();

    for (int64_t r = r_begin; r < r_end; ++r) {
        const size_t base = static_cast<size_t>(r) * 3;
        const double ox = origins[base + 0];
        const double oy = origins[base + 1];
        const double oz = origins[base + 2];
        const double dx = directions[base + 0];
        const double dy = directions[base + 1];
        const double dz = directions[base + 2];

        if (!(std::abs(dx) > 0.0 || std::abs(dy) > 0.0 || std::abs(dz) > 0.0)) {
            out_t1[r] = inf;
            out_face[r] = -1;
            continue;
        }

        const bool nz_x = std::abs(dx) > 0.0;
        const bool nz_y = std::abs(dy) > 0.0;
        const bool nz_z = std::abs(dz) > 0.0;
        const double inv_dx = nz_x ? (1.0 / dx) : 0.0;
        const double inv_dy = nz_y ? (1.0 / dy) : 0.0;
        const double inv_dz = nz_z ? (1.0 / dz) : 0.0;
        const bool fin_inv_x = nz_x && std::isfinite(inv_dx);
        const bool fin_inv_y = nz_y && std::isfinite(inv_dy);
        const bool fin_inv_z = nz_z && std::isfinite(inv_dz);

        double root_t_near = 0.0;
        if (!ray_aabb_intersect(
                root, ox, oy, oz, dx, dy, dz,
                inv_dx, inv_dy, inv_dz, fin_inv_x, fin_inv_y, fin_inv_z,
                t_min, reach, root_t_near)) {
            out_t1[r] = inf;
            out_face[r] = -1;
            continue;
        }

        const int64_t ov = (own_vertex != nullptr) ? own_vertex[r] : -1;
        const int64_t of_idx = (own_face != nullptr) ? own_face[r] : -1;

        double best_t1 = inf;
        int n_cands = 0;
        bool need_tie_rescan = false;

        int sp = 0;
        stack[sp++] = StackItem{root_t_near, 0, 0};

        while (sp > 0) {
            const StackItem item = stack[--sp];
            const double cur_limit = std::min(reach, best_t1 + t_min);
            if (item.dist > cur_limit) {
                continue;
            }
            const BvhNode& node = nodes[item.node_idx];
            if (node.count > 0) {
                const uint32_t end = node.first + node.count;
                for (uint32_t k = node.first; k < end; ++k) {
                    const RayTri& tri = tris[k];
                    if (ray_face_excluded(tri, ov, of_idx)) {
                        continue;
                    }
                    double tt = 0.0;
                    if (!ray_triangle_hit(tri, ox, oy, oz, dx, dy, dz, t_min, reach, tt)) {
                        continue;
                    }
                    const double cur_win = best_t1 + t_min;
                    if (tt <= cur_win) {
                        if (tt < best_t1) {
                            best_t1 = tt;
                            const double new_win = best_t1 + t_min;
                            int keep = 0;
                            for (int ci = 0; ci < n_cands; ++ci) {
                                if (cands[ci].tt <= new_win) {
                                    cands[keep++] = cands[ci];
                                }
                            }
                            n_cands = keep;
                        }
                        const double cos_val = dx * tri.fn_ux + dy * tri.fn_uy + dz * tri.fn_uz;
                        if (cos_val > 0.0) {
                            if (n_cands < kMaxRayCands) {
                                cands[n_cands++] = RayHitCand{tt, cos_val, static_cast<int64_t>(tri.orig_face)};
                            } else {
                                need_tie_rescan = true;
                            }
                        }
                    }
                }
                continue;
            }

            const uint32_t left_idx = node.first;
            const uint32_t right_idx = left_idx + 1;
            double t_left = 0.0;
            double t_right = 0.0;
            const double limit_now = std::min(reach, best_t1 + t_min);
            const bool hit_left = ray_aabb_intersect(
                nodes[left_idx], ox, oy, oz, dx, dy, dz,
                inv_dx, inv_dy, inv_dz, fin_inv_x, fin_inv_y, fin_inv_z,
                t_min, limit_now, t_left);
            const bool hit_right = ray_aabb_intersect(
                nodes[right_idx], ox, oy, oz, dx, dy, dz,
                inv_dx, inv_dy, inv_dz, fin_inv_x, fin_inv_y, fin_inv_z,
                t_min, limit_now, t_right);

            if (hit_left && hit_right) {
                if (t_left <= t_right) {
                    stack[sp++] = StackItem{t_right, right_idx, 0};
                    stack[sp++] = StackItem{t_left, left_idx, 0};
                } else {
                    stack[sp++] = StackItem{t_left, left_idx, 0};
                    stack[sp++] = StackItem{t_right, right_idx, 0};
                }
            } else if (hit_left) {
                stack[sp++] = StackItem{t_left, left_idx, 0};
            } else if (hit_right) {
                stack[sp++] = StackItem{t_right, right_idx, 0};
            }
        }

        if (!std::isfinite(best_t1)) {
            out_t1[r] = inf;
            out_face[r] = -1;
            continue;
        }

        const double final_win = std::min(reach, best_t1 + t_min);
        double best_cos = 0.0;
        int64_t best_face = -1;

        if (!need_tie_rescan) {
            for (int ci = 0; ci < n_cands; ++ci) {
                if (cands[ci].tt <= final_win &&
                    better_exit_hit(cands[ci].cos_val, cands[ci].face, best_cos, best_face)) {
                    best_cos = cands[ci].cos_val;
                    best_face = cands[ci].face;
                }
            }
        } else {
            // Exact allocation-free second pass when > kMaxRayCands exit faces tie within [t1, t1 + t_min].
            sp = 0;
            stack[sp++] = StackItem{root_t_near, 0, 0};
            while (sp > 0) {
                const StackItem item = stack[--sp];
                if (item.dist > final_win) {
                    continue;
                }
                const BvhNode& node = nodes[item.node_idx];
                if (node.count > 0) {
                    const uint32_t end = node.first + node.count;
                    for (uint32_t k = node.first; k < end; ++k) {
                        const RayTri& tri = tris[k];
                        if (ray_face_excluded(tri, ov, of_idx)) {
                            continue;
                        }
                        double tt = 0.0;
                        if (!ray_triangle_hit(tri, ox, oy, oz, dx, dy, dz, t_min, final_win, tt)) {
                            continue;
                        }
                        const double cos_val = dx * tri.fn_ux + dy * tri.fn_uy + dz * tri.fn_uz;
                        const int64_t face_id = static_cast<int64_t>(tri.orig_face);
                        if (cos_val > 0.0 && better_exit_hit(cos_val, face_id, best_cos, best_face)) {
                            best_cos = cos_val;
                            best_face = face_id;
                        }
                    }
                    continue;
                }
                const uint32_t left_idx = node.first;
                const uint32_t right_idx = left_idx + 1;
                double t_left = 0.0;
                double t_right = 0.0;
                const bool hit_left = ray_aabb_intersect(
                    nodes[left_idx], ox, oy, oz, dx, dy, dz,
                    inv_dx, inv_dy, inv_dz, fin_inv_x, fin_inv_y, fin_inv_z,
                    t_min, final_win, t_left);
                const bool hit_right = ray_aabb_intersect(
                    nodes[right_idx], ox, oy, oz, dx, dy, dz,
                    inv_dx, inv_dy, inv_dz, fin_inv_x, fin_inv_y, fin_inv_z,
                    t_min, final_win, t_right);
                if (hit_left && hit_right) {
                    if (t_left <= t_right) {
                        stack[sp++] = StackItem{t_right, right_idx, 0};
                        stack[sp++] = StackItem{t_left, left_idx, 0};
                    } else {
                        stack[sp++] = StackItem{t_left, left_idx, 0};
                        stack[sp++] = StackItem{t_right, right_idx, 0};
                    }
                } else if (hit_left) {
                    stack[sp++] = StackItem{t_left, left_idx, 0};
                } else if (hit_right) {
                    stack[sp++] = StackItem{t_right, right_idx, 0};
                }
            }
        }

        out_t1[r] = best_t1;
        out_face[r] = best_face;
    }
}

}  // namespace

extern "C" IVN_BVH_API int32_t ivn_bvh_batch_unsigned_distance(
    const double* vertices, int64_t n_vertices,
    const int64_t* faces,   int64_t n_faces,
    const double* queries,  int64_t n_queries,
    double max_dist,
    double* out_dist,
    int32_t n_threads
) {
    if (n_vertices <= 0 || n_faces <= 0 || n_queries < 0 || n_threads < 0) {
        return 2;
    }
    if (n_faces > kMaxFaces) {
        return 7;
    }
    if (vertices == nullptr || faces == nullptr) {
        return 1;
    }
    if (n_queries > 0 && (queries == nullptr || out_dist == nullptr)) {
        return 1;
    }
    if (!std::isfinite(max_dist) || max_dist <= 0.0) {
        return 3;
    }

    const size_t max_size_t = std::numeric_limits<size_t>::max();
    if (static_cast<uint64_t>(n_vertices) > max_size_t / 3ULL ||
        static_cast<uint64_t>(n_faces) > max_size_t / 3ULL ||
        static_cast<uint64_t>(n_queries) > max_size_t / 3ULL) {
        return 7;
    }

    double max_abs_coord = 0.0;
    const size_t n_v_vals = static_cast<size_t>(n_vertices) * 3;
    for (size_t i = 0; i < n_v_vals; ++i) {
        const double val = vertices[i];
        if (!std::isfinite(val)) {
            return 4;
        }
        max_abs_coord = std::max(max_abs_coord, std::abs(val));
    }

    const size_t n_f_vals = static_cast<size_t>(n_faces) * 3;
    for (size_t i = 0; i < n_f_vals; ++i) {
        const int64_t idx = faces[i];
        if (idx < 0 || idx >= n_vertices) {
            return 5;
        }
    }

    const size_t n_q_vals = static_cast<size_t>(n_queries) * 3;
    for (size_t i = 0; i < n_q_vals; ++i) {
        const double val = queries[i];
        if (!std::isfinite(val)) {
            return 6;
        }
        max_abs_coord = std::max(max_abs_coord, std::abs(val));
    }

    if (n_queries == 0) {
        return 0;
    }

    try {
        std::vector<BvhNode> nodes;
        std::vector<Tri> tris;
        build_bvh(vertices, faces, static_cast<uint32_t>(n_faces), nodes, tris);

        const bool sq_safe =
            (max_dist >= kMinSqSafeMaxDist) &&
            (max_dist <= kMaxSqSafeMaxDist) &&
            (max_abs_coord <= kSafeMaxCoord) &&
            (max_abs_coord == 0.0 || max_abs_coord >= kSafeMinCoord);

        const unsigned hw = std::thread::hardware_concurrency();
        const int64_t hw_threads = (hw > 0) ? static_cast<int64_t>(hw) : 1;
        const int64_t max_threads = std::max<int64_t>(hw_threads, 256);

        int64_t eff_threads = n_threads;
        if (eff_threads == 0) {
            eff_threads = hw_threads;
        }
        if (n_queries < kParallelMinQueries && n_threads == 0) {
            eff_threads = 1;
        }
        if (eff_threads > max_threads) {
            eff_threads = max_threads;
        }
        if (eff_threads > n_queries) {
            eff_threads = n_queries;
        }

        const BvhNode* nodes_ptr = nodes.data();
        const Tri* tris_ptr = tris.data();

        if (!sq_safe) {
            if (eff_threads <= 1) {
                query_range_safe(nodes_ptr, tris_ptr, queries, 0, n_queries, max_dist, out_dist);
                return 0;
            }
            std::vector<std::thread> workers;
            ThreadJoinGuard join_guard{workers};
            workers.reserve(static_cast<size_t>(eff_threads));

            const int64_t chunk = n_queries / eff_threads;
            const int64_t rem = n_queries % eff_threads;
            int64_t q0 = 0;
            for (int64_t t = 0; t < eff_threads; ++t) {
                const int64_t q1 = q0 + chunk + (t < rem ? 1 : 0);
                workers.emplace_back(
                    query_range_safe,
                    nodes_ptr, tris_ptr, queries,
                    q0, q1, max_dist, out_dist
                );
                q0 = q1;
            }
            return 0;
        }

        const double init_best_d2 = max_dist * max_dist;
        if (eff_threads <= 1) {
            query_range(
                nodes_ptr, tris_ptr, queries,
                0, n_queries, max_dist, init_best_d2, out_dist
            );
            return 0;
        }

        std::vector<std::thread> workers;
        ThreadJoinGuard join_guard{workers};
        workers.reserve(static_cast<size_t>(eff_threads));

        const int64_t chunk = n_queries / eff_threads;
        const int64_t rem = n_queries % eff_threads;
        int64_t q0 = 0;
        for (int64_t t = 0; t < eff_threads; ++t) {
            const int64_t q1 = q0 + chunk + (t < rem ? 1 : 0);
            workers.emplace_back(
                query_range,
                nodes_ptr, tris_ptr, queries,
                q0, q1, max_dist, init_best_d2, out_dist
            );
            q0 = q1;
        }
        return 0;
    } catch (...) {
        return 8;
    }
}

extern "C" IVN_BVH_API int32_t ivn_bvh_winding_numbers(
    const double* vertices,
    int64_t n_vertices,
    const int64_t* faces,
    int64_t n_faces,
    const double* queries,
    int64_t n_queries,
    double* out_winding,
    int32_t n_threads
) {
    if (n_vertices <= 0 || n_faces <= 0 || n_queries < 0 || n_threads < 0) {
        return 2;
    }
    if (n_faces > kMaxFaces) {
        return 7;
    }
    if (vertices == nullptr || faces == nullptr) {
        return 1;
    }
    if (n_queries > 0 && (queries == nullptr || out_winding == nullptr)) {
        return 1;
    }

    const size_t max_size_t = std::numeric_limits<size_t>::max();
    if (static_cast<uint64_t>(n_vertices) > max_size_t / 3ULL ||
        static_cast<uint64_t>(n_faces) > max_size_t / 3ULL ||
        static_cast<uint64_t>(n_queries) > max_size_t / 3ULL) {
        return 7;
    }

    double max_abs_coord = 0.0;
    const size_t n_v_vals = static_cast<size_t>(n_vertices) * 3;
    for (size_t i = 0; i < n_v_vals; ++i) {
        const double val = vertices[i];
        if (!std::isfinite(val)) {
            return 4;
        }
        max_abs_coord = std::max(max_abs_coord, std::abs(val));
    }

    const size_t n_f_vals = static_cast<size_t>(n_faces) * 3;
    for (size_t i = 0; i < n_f_vals; ++i) {
        const int64_t idx = faces[i];
        if (idx < 0 || idx >= n_vertices) {
            return 5;
        }
    }

    const size_t n_q_vals = static_cast<size_t>(n_queries) * 3;
    for (size_t i = 0; i < n_q_vals; ++i) {
        const double val = queries[i];
        if (!std::isfinite(val)) {
            return 6;
        }
        max_abs_coord = std::max(max_abs_coord, std::abs(val));
    }

    if (n_queries == 0) {
        return 0;
    }

    try {
        const size_t nf = static_cast<size_t>(n_faces);
        std::vector<WindingTri> tris(nf);
        bool fast_safe = (max_abs_coord <= kSafeMaxCoord) &&
                         (max_abs_coord <= 0.0 || max_abs_coord >= kSafeMinCoord);

        for (size_t fi = 0; fi < nf; ++fi) {
            const size_t f0 = static_cast<size_t>(faces[fi * 3 + 0]) * 3;
            const size_t f1 = static_cast<size_t>(faces[fi * 3 + 1]) * 3;
            const size_t f2 = static_cast<size_t>(faces[fi * 3 + 2]) * 3;
            const double ax = vertices[f0 + 0], ay = vertices[f0 + 1], az = vertices[f0 + 2];
            const double bx = vertices[f1 + 0], by = vertices[f1 + 1], bz = vertices[f1 + 2];
            const double cx = vertices[f2 + 0], cy = vertices[f2 + 1], cz = vertices[f2 + 2];
            const double e1x = bx - ax, e1y = by - ay, e1z = bz - az;
            const double e2x = cx - ax, e2y = cy - ay, e2z = cz - az;
            const double fnx = e1y * e2z - e1z * e2y;
            const double fny = e1z * e2x - e1x * e2z;
            const double fnz = e1x * e2y - e1y * e2x;
            if (fast_safe) {
                const double edge_max = std::max(
                    std::max(std::abs(e1x), std::max(std::abs(e1y), std::abs(e1z))),
                    std::max(std::abs(e2x), std::max(std::abs(e2y), std::abs(e2z))));
                if (!std::isfinite(fnx) || !std::isfinite(fny) || !std::isfinite(fnz) ||
                    (edge_max > 0.0 && edge_max < kSafeMinCoord)) {
                    fast_safe = false;
                }
            }
            tris[fi] = WindingTri{ax, ay, az, bx, by, bz, cx, cy, cz, fnx, fny, fnz};
        }

        const unsigned hw = std::thread::hardware_concurrency();
        const int64_t hw_threads = (hw > 0) ? static_cast<int64_t>(hw) : 1;
        const int64_t max_threads = std::max<int64_t>(hw_threads, 256);

        int64_t eff_threads = n_threads;
        if (eff_threads == 0) {
            const uint64_t uq = static_cast<uint64_t>(n_queries);
            const uint64_t uf = static_cast<uint64_t>(n_faces);
            const bool enough_work = (uq >= 2ULL) && (uf >= (kWindingParallelMinWork / uq));
            eff_threads = enough_work ? hw_threads : 1;
        }
        if (eff_threads > max_threads) {
            eff_threads = max_threads;
        }
        if (eff_threads > n_queries) {
            eff_threads = n_queries;
        }

        const WindingTri* tris_ptr = tris.data();
        if (eff_threads <= 1) {
            winding_range(tris_ptr, nf, queries, 0, n_queries, fast_safe, out_winding);
            return 0;
        }

        std::vector<std::thread> workers;
        ThreadJoinGuard join_guard{workers};
        workers.reserve(static_cast<size_t>(eff_threads));

        const int64_t chunk = n_queries / eff_threads;
        const int64_t rem = n_queries % eff_threads;
        int64_t q0 = 0;
        for (int64_t t = 0; t < eff_threads; ++t) {
            const int64_t q1 = q0 + chunk + (t < rem ? 1 : 0);
            workers.emplace_back(
                winding_range,
                tris_ptr, nf, queries, q0, q1, fast_safe, out_winding
            );
            q0 = q1;
        }
        return 0;
    } catch (...) {
        return 8;
    }
}

namespace {

// Own the reordered triangles and nodes. Queries only read this snapshot and
// use per-call workers/output buffers, including concurrent depth probes.
struct RayBvh {
    int64_t vertex_count;
    std::vector<BvhNode> nodes;
    std::vector<RayTri> ray_tris;

    RayBvh(const double* vertices, int64_t n_vertices, const int64_t* faces, int64_t n_faces)
        : vertex_count(n_vertices) {
        const uint32_t nf32 = static_cast<uint32_t>(n_faces);
        std::vector<uint32_t> order;
        build_bvh_nodes_and_order(vertices, faces, nf32, true, nodes, order);

        ray_tris.resize(nf32);
        for (uint32_t k = 0; k < nf32; ++k) {
            const size_t fi = static_cast<size_t>(order[k]);
            const int64_t f0 = faces[fi * 3 + 0];
            const int64_t f1 = faces[fi * 3 + 1];
            const int64_t f2 = faces[fi * 3 + 2];
            const size_t v0 = static_cast<size_t>(f0) * 3;
            const size_t v1 = static_cast<size_t>(f1) * 3;
            const size_t v2 = static_cast<size_t>(f2) * 3;
            const double ax = vertices[v0 + 0], ay = vertices[v0 + 1], az = vertices[v0 + 2];
            const double e1x = vertices[v1 + 0] - ax;
            const double e1y = vertices[v1 + 1] - ay;
            const double e1z = vertices[v1 + 2] - az;
            const double e2x = vertices[v2 + 0] - ax;
            const double e2y = vertices[v2 + 1] - ay;
            const double e2z = vertices[v2 + 2] - az;
            const double fnx = e1y * e2z - e1z * e2y;
            const double fny = e1z * e2x - e1x * e2z;
            const double fnz = e1x * e2y - e1y * e2x;
            const double area2 = safe_vec_norm(fnx, fny, fnz);
            double fn_ux = 0.0, fn_uy = 0.0, fn_uz = 0.0;
            if (area2 > 0.0 && std::isfinite(area2)) {
                fn_ux = fnx / area2;
                fn_uy = fny / area2;
                fn_uz = fnz / area2;
            }
            ray_tris[k] = RayTri{
                ax, ay, az,
                e1x, e1y, e1z,
                e2x, e2y, e2z,
                fn_ux, fn_uy, fn_uz,
                f0, f1, f2,
                order[k], 0
            };
        }
    }
};

int32_t validate_ray_mesh(
    const double* vertices,
    int64_t n_vertices,
    const int64_t* faces,
    int64_t n_faces
) noexcept {
    if (n_vertices <= 0 || n_faces <= 0) {
        return 2;
    }
    const size_t max_size_t = std::numeric_limits<size_t>::max();
    if (n_faces > kMaxFaces || static_cast<uint64_t>(n_vertices) > max_size_t / 3ULL ||
        static_cast<uint64_t>(n_faces) > max_size_t / 3ULL) {
        return 7;
    }
    if (vertices == nullptr || faces == nullptr) {
        return 1;
    }
    const size_t n_v_vals = static_cast<size_t>(n_vertices) * 3;
    for (size_t i = 0; i < n_v_vals; ++i) {
        if (!std::isfinite(vertices[i])) {
            return 4;
        }
    }

    const size_t n_f_vals = static_cast<size_t>(n_faces) * 3;
    for (size_t i = 0; i < n_f_vals; ++i) {
        const int64_t idx = faces[i];
        if (idx < 0 || idx >= n_vertices) {
            return 5;
        }
    }

    return 0;
}

int32_t validate_rays(
    int64_t n_vertices, int64_t n_faces,
    const double* origins,
    const double* directions,
    const int64_t* own_vertex,
    const int64_t* own_face,
    int64_t n_rays,
    double t_min,
    double reach,
    double* out_t1,
    int64_t* out_face,
    int32_t n_threads
) noexcept {
    if (n_rays < 0 || n_threads < 0) {
        return 2;
    }
    if (n_rays > 0 && (origins == nullptr || directions == nullptr ||
                       out_t1 == nullptr || out_face == nullptr)) {
        return 1;
    }
    if (!std::isfinite(t_min) || t_min <= 0.0 || !std::isfinite(reach) || reach <= t_min) {
        return 3;
    }
    if (static_cast<uint64_t>(n_rays) > std::numeric_limits<size_t>::max() / 3ULL) {
        return 7;
    }
    const size_t n_r_vals = static_cast<size_t>(n_rays) * 3;
    for (size_t i = 0; i < n_r_vals; ++i) {
        if (!std::isfinite(origins[i]) || !std::isfinite(directions[i])) {
            return 6;
        }
    }

    if (own_vertex != nullptr) {
        for (int64_t r = 0; r < n_rays; ++r) {
            const int64_t ov = own_vertex[r];
            if (ov < -1 || ov >= n_vertices) {
                return 5;
            }
        }
    }
    if (own_face != nullptr) {
        for (int64_t r = 0; r < n_rays; ++r) {
            const int64_t of_idx = own_face[r];
            if (of_idx < -1 || of_idx >= n_faces) {
                return 5;
            }
        }
    }

    return 0;
}

int32_t trace_rays(
    const RayBvh& tree,
    const double* origins,
    const double* directions,
    const int64_t* own_vertex,
    const int64_t* own_face,
    int64_t n_rays,
    double t_min,
    double reach,
    double* out_t1,
    int64_t* out_face,
    int32_t n_threads
) noexcept {
    try {
        const unsigned hw = std::thread::hardware_concurrency();
        const int64_t hw_threads = (hw > 0) ? static_cast<int64_t>(hw) : 1;
        const int64_t max_threads = std::max<int64_t>(hw_threads, 256);

        int64_t eff_threads = n_threads;
        if (eff_threads == 0) {
            eff_threads = (n_rays >= kRayParallelMinQueries) ? hw_threads : 1;
        }
        if (eff_threads > max_threads) {
            eff_threads = max_threads;
        }
        if (eff_threads > n_rays) {
            eff_threads = n_rays;
        }

        const BvhNode* nodes_ptr = tree.nodes.data();
        const RayTri* tris_ptr = tree.ray_tris.data();
        if (eff_threads <= 1) {
            ray_range(
                nodes_ptr, tris_ptr, origins, directions, own_vertex, own_face,
                0, n_rays, t_min, reach, out_t1, out_face
            );
            return 0;
        }

        std::vector<std::thread> workers;
        ThreadJoinGuard join_guard{workers};
        workers.reserve(static_cast<size_t>(eff_threads));

        const int64_t chunk = n_rays / eff_threads;
        const int64_t rem = n_rays % eff_threads;
        int64_t r0 = 0;
        for (int64_t t = 0; t < eff_threads; ++t) {
            const int64_t r1 = r0 + chunk + (t < rem ? 1 : 0);
            workers.emplace_back(
                ray_range,
                nodes_ptr, tris_ptr, origins, directions, own_vertex, own_face,
                r0, r1, t_min, reach, out_t1, out_face
            );
            r0 = r1;
        }
        return 0;
    } catch (...) {
        return 8;
    }
}

}  // namespace

extern "C" IVN_BVH_API int32_t ivn_bvh_batch_ray_first_hit(
    const double* vertices,
    int64_t n_vertices,
    const int64_t* faces,
    int64_t n_faces,
    const double* origins,
    const double* directions,
    const int64_t* own_vertex,
    const int64_t* own_face,
    int64_t n_rays,
    double t_min,
    double reach,
    double* out_t1,
    int64_t* out_face,
    int32_t n_threads
) {
    const int32_t mesh_rc = validate_ray_mesh(vertices, n_vertices, faces, n_faces);
    if (mesh_rc != 0) {
        return mesh_rc;
    }
    const int32_t rc = validate_rays(n_vertices, n_faces, origins, directions, own_vertex, own_face,
                                     n_rays, t_min, reach, out_t1, out_face, n_threads);
    if (rc != 0 || n_rays == 0) {
        return rc;
    }
    try {
        const RayBvh tree(vertices, n_vertices, faces, n_faces);
        return trace_rays(tree, origins, directions, own_vertex, own_face,
                          n_rays, t_min, reach, out_t1, out_face, n_threads);
    } catch (...) {
        return 8;
    }
}

// Optional reusable ABI. The owner must keep the handle alive through all queries.
extern "C" IVN_BVH_API int32_t ivn_bvh_ray_create(
    const double* vertices,
    int64_t n_vertices,
    const int64_t* faces,
    int64_t n_faces,
    void** out_handle
) {
    if (out_handle == nullptr) {
        return 1;
    }
    *out_handle = nullptr;
    const int32_t rc = validate_ray_mesh(vertices, n_vertices, faces, n_faces);
    if (rc != 0) {
        return rc;
    }
    try {
        *out_handle = new RayBvh(vertices, n_vertices, faces, n_faces);
        return 0;
    } catch (...) {
        return 8;
    }
}

extern "C" IVN_BVH_API void ivn_bvh_ray_destroy(void* handle) {
    delete static_cast<RayBvh*>(handle);
}

extern "C" IVN_BVH_API int32_t ivn_bvh_ray_query(
    const void* handle,
    const double* origins,
    const double* directions,
    const int64_t* own_vertex,
    const int64_t* own_face,
    int64_t n_rays,
    double t_min,
    double reach,
    double* out_t1,
    int64_t* out_face,
    int32_t n_threads
) {
    if (handle == nullptr) {
        return 1;
    }
    const auto& tree = *static_cast<const RayBvh*>(handle);
    const int32_t rc = validate_rays(tree.vertex_count, static_cast<int64_t>(tree.ray_tris.size()),
                                     origins, directions, own_vertex, own_face, n_rays,
                                     t_min, reach, out_t1, out_face, n_threads);
    if (rc != 0 || n_rays == 0) {
        return rc;
    }
    return trace_rays(tree, origins, directions, own_vertex, own_face,
                      n_rays, t_min, reach, out_t1, out_face, n_threads);
}
