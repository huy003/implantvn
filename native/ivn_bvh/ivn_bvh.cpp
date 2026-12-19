// Zero-dependency C++17 exact Euclidean point-to-triangle unsigned distance kernel
// using a deterministic median-split AABB BVH (LEAF_SIZE = 4).
//
// Reference:
//   - Ericson, "Real-Time Collision Detection", Section 5.1.5 (Voronoi regions).
//   - ImplantVN OSS reference: DentCraft/crates/dentcraft-mesh/src/bvh.rs (median split, LEAF_SIZE=4).
//   - ImplantVN degenerate/collinear roundoff scaling: ivn/mesh_offset.py (_CROSS_ROUNDOFF).
//
// Error codes returned by ivn_bvh_batch_unsigned_distance:
//   0: success
//   1: null pointer for required buffer
//   2: invalid array count or negative n_threads
//   3: non-finite or non-positive max_dist
//   4: non-finite vertex coordinate
//   5: out-of-range face index
//   6: non-finite query coordinate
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

void build_bvh(
    const double* vertices,
    const int64_t* faces,
    uint32_t n_faces,
    std::vector<BvhNode>& nodes,
    std::vector<Tri>& tris
) {
    struct FaceBox {
        double min_x, min_y, min_z;
        double max_x, max_y, max_z;
        double cx, cy, cz;
    };

    std::vector<FaceBox> boxes(n_faces);
    std::vector<uint32_t> order(n_faces);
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

        pad_bound(min_x, max_x);
        pad_bound(min_y, max_y);
        pad_bound(min_z, max_z);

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
