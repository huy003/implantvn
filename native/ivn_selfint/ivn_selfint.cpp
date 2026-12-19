// Zero-dependency C++17 exact AABB-BVH triangle-triangle self-intersection kernel.
//
// Design & Exactness:
//   - Balanced strict-median AABB-BVH (alignas(64), kLeafSize = 4, max depth <= 28
//     for n_faces <= 2^30, dual-tree DFS max stack <= 57 with runtime guard
//     sp + 3 <= kMaxStackDepth = 128).
//   - Exact parity with ivn/mesh_selfint.py::self_intersections in both modes:
//       * check_patch == 0: skips pairs sharing any vertex index; reports proper
//         transverse intersections (n_hits) and exact coplanar pairs within eps
//         padded AABBs (n_coplanar).
//       * check_patch == 1: includes shared-vertex and shared-edge pairs;
//         suppresses transverse shared-edge hits (shared >= 2); tests exact
//         coplanar pairs (shared <= 3) and near-coplanar pairs (within 4 ulps,
//         shared < 3) for strict positive-area 2D overlap.
//   - Multi-stage exact predicates (zero FMA contraction):
//       * Stage A: rigorous IEEE-754 float64 error-bound filter.
//       * Stage B: FMA-free Veltkamp-Dekker / Knuth / Shewchuk double-double
//                  (TwoSum, TwoDiff, TwoProd) with product gates and error bounds.
//       * Stage C: exact signed int64 base-2^16 limb arithmetic (UB-free).
//       * Stage D: exact zero-dependency dyadic BigInt arithmetic matching
//                  Python Fraction(float(x)) bit-for-bit across all finite doubles.
//   - Deterministic bit-identical output across thread counts (1, 2, 4, 8, hw):
//     integer hit/coplanar sums plus lexicographically smallest K witness pairs.
//
// Kind codes for witness pairs (all pairs with hit == true, sorted by (i, j)):
//   1: proper transverse intersection (non-coplanar, shared < 2)
//   2: exact coplanar positive-area overlap
//   3: near-coplanar (<= 4 ulp) positive-area overlap (check_patch != 0 only)
//
// Error codes returned by ivn_selfint_detect / ivn_selfint_detect_subset:
//   0: success
//   1: null pointer for required buffer
//   2: invalid array dimensions, invalid check_patch, or negative n_threads/max_witnesses
//   3: invalid eps (NaN/Inf or < 0)
//   4: non-finite vertex coordinate (NaN/Inf)
//   5: out-of-range face index (or out-of-range query face index)
//   6: input size exceeds index capacity (n_faces > 2^30 or overflow)
//   7: internal failure (e.g. stack guard or out of memory)

#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(_MSC_VER)
#pragma fp_contract(off)
#endif

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <new>
#include <stdexcept>
#include <thread>
#include <vector>

#if defined(_WIN32)
#define IVN_SELFINT_API __declspec(dllexport)
#else
#define IVN_SELFINT_API __attribute__((visibility("default")))
#endif

namespace {

constexpr uint32_t kLeafSize = 4;
constexpr int64_t kMaxFaces = 1LL << 30;
constexpr int kMaxStackDepth = 128;
constexpr int64_t kParallelMinFaces = 2048;
constexpr size_t kTargetFrontierMin = 512;

constexpr int32_t kKindProper = 1;
constexpr int32_t kKindCoplanarOverlap = 2;
constexpr int32_t kKindNearCoplanarOverlap = 3;

constexpr double kEps = std::numeric_limits<double>::epsilon();  // 2^-52
constexpr double kTiny = std::numeric_limits<double>::min();     // 2^-1022
constexpr double kDdSplit = 134217729.0;                         // 2^27 + 1
constexpr double kSharedCoplanarUlps = 4.0;

// Power-of-two double-double product gates (exact binary values via constant folding).
inline double dd_comp_min() noexcept {
    static const double v = std::ldexp(1.0, -400);
    return v;
}
inline double dd_comp_max() noexcept {
    static const double v = std::ldexp(1.0, 400);
    return v;
}
inline double dd_prod_min() noexcept {
    static const double v = std::ldexp(1.0, -800);
    return v;
}
inline double dd_prod_max() noexcept {
    static const double v = std::ldexp(1.0, 800);
    return v;
}

static_assert(kLeafSize >= 2, "kLeafSize must be >= 2 for strict median halving");
// Balanced median BVH with kMaxFaces = 2^30 has depth <= 28; dual-tree DFS stack <= 57.
static_assert(kMaxStackDepth >= 96, "kMaxStackDepth must exceed worst-case dual-tree depth");

struct alignas(64) BvhNode {
    double min_x;
    double min_y;
    double min_z;
    double max_x;
    double max_y;
    double max_z;
    uint32_t first;  // Leaf: offset in tris[]; Interior: left child (right = first + 1).
    uint32_t count;  // Leaf: triangle count (1..kLeafSize); Interior: 0.
    uint32_t pad0;
    uint32_t pad1;
};
static_assert(sizeof(BvhNode) == 64 && alignof(BvhNode) == 64, "BvhNode must be 64 bytes");

struct TriBox {
    double min_x;
    double min_y;
    double min_z;
    double max_x;
    double max_y;
    double max_z;
};

struct TriData {
    double v[3][3];
    double nx;
    double ny;
    double nz;
    double e1m;
    double e2m;
    double n_bnd;
    double n_l1;
    double max_abs;
    int64_t vid[3];
    uint32_t face_id;
    // 0: uncertain float normal, 1: certified nonzero float normal, 2: exact zero edge
    uint8_t n_state;
    uint8_t pad[3];
};

struct BuildTask {
    uint32_t node_idx;
    uint32_t start;
    uint32_t end;
};

struct PairTask {
    uint32_t a;
    uint32_t b;
};

struct Witness {
    int64_t i;
    int64_t j;
    int32_t kind;
    int32_t pad;
};

inline bool witness_less(const Witness& lhs, const Witness& rhs) noexcept {
    if (lhs.i != rhs.i) return lhs.i < rhs.i;
    if (lhs.j != rhs.j) return lhs.j < rhs.j;
    return lhs.kind < rhs.kind;
}

struct WorkerResult {
    int64_t n_hits = 0;
    int64_t n_cop = 0;
    std::vector<Witness> witnesses;
    int32_t rc = 0;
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

struct PairVerdict {
    bool hit;
    bool cop;
    int32_t kind;
};

struct Dd {
    double hi;
    double lo;
};

struct Vec2 {
    double x;
    double y;
};

// ---------------------------------------------------------------------------
// Basic helpers
// ---------------------------------------------------------------------------
inline double safe_midpoint(double lo, double hi) noexcept {
    return 0.5 * lo + 0.5 * hi;
}

inline bool exact_eq_d(double a, double b) noexcept {
    return !(a < b) && !(b < a) && std::isfinite(a) && std::isfinite(b);
}

inline bool is_zero_d(double a) noexcept {
    return !(a < 0.0) && !(a > 0.0) && std::isfinite(a);
}

inline bool pt3_eq(const double a[3], const double b[3]) noexcept {
    return exact_eq_d(a[0], b[0]) && exact_eq_d(a[1], b[1]) && exact_eq_d(a[2], b[2]);
}

inline bool pt2_eq(const Vec2& a, const Vec2& b) noexcept {
    return exact_eq_d(a.x, b.x) && exact_eq_d(a.y, b.y);
}

inline double max3(double a, double b, double c) noexcept {
    return std::max(a, std::max(b, c));
}

inline double min3(double a, double b, double c) noexcept {
    return std::min(a, std::min(b, c));
}

inline double abs_max3(double x, double y, double z) noexcept {
    return max3(std::abs(x), std::abs(y), std::abs(z));
}

inline double node_surface_area_proxy(const BvhNode& n) noexcept {
    // Overflow-safe proxy proportional to half surface area.
    const double dx = 0.5 * n.max_x - 0.5 * n.min_x;
    const double dy = 0.5 * n.max_y - 0.5 * n.min_y;
    const double dz = 0.5 * n.max_z - 0.5 * n.min_z;
    const double p = dx * dy + dy * dz + dz * dx;
    if (std::isfinite(p)) {
        return p;
    }
    return max3(dx, dy, dz);
}

inline bool aabb_overlap_eps(
    const BvhNode& a,
    const BvhNode& b,
    double eps
) noexcept {
    if (is_zero_d(eps)) {
        return (a.min_x <= b.max_x) && (b.min_x <= a.max_x) &&
               (a.min_y <= b.max_y) && (b.min_y <= a.max_y) &&
               (a.min_z <= b.max_z) && (b.min_z <= a.max_z);
    }
    return (a.min_x <= b.max_x + eps) && (b.min_x <= a.max_x + eps) &&
           (a.min_y <= b.max_y + eps) && (b.min_y <= a.max_y + eps) &&
           (a.min_z <= b.max_z + eps) && (b.min_z <= a.max_z + eps);
}

inline bool tribox_overlap_zero(const TriBox& a, const TriBox& b) noexcept {
    return (a.min_x <= b.max_x) && (b.min_x <= a.max_x) &&
           (a.min_y <= b.max_y) && (b.min_y <= a.max_y) &&
           (a.min_z <= b.max_z) && (b.min_z <= a.max_z);
}

inline bool tribox_overlap_eps(const TriBox& a, const TriBox& b, double eps) noexcept {
    if (is_zero_d(eps)) {
        return tribox_overlap_zero(a, b);
    }
    return (a.min_x <= b.max_x + eps) && (b.min_x <= a.max_x + eps) &&
           (a.min_y <= b.max_y + eps) && (b.min_y <= a.max_y + eps) &&
           (a.min_z <= b.max_z + eps) && (b.min_z <= a.max_z + eps);
}

inline bool tribox_node_overlap_eps(const TriBox& a, const BvhNode& b, double eps) noexcept {
    if (is_zero_d(eps)) {
        return (a.min_x <= b.max_x) && (b.min_x <= a.max_x) &&
               (a.min_y <= b.max_y) && (b.min_y <= a.max_y) &&
               (a.min_z <= b.max_z) && (b.min_z <= a.max_z);
    }
    return (a.min_x <= b.max_x + eps) && (b.min_x <= a.max_x + eps) &&
           (a.min_y <= b.max_y + eps) && (b.min_y <= a.max_y + eps) &&
           (a.min_z <= b.max_z + eps) && (b.min_z <= a.max_z + eps);
}

inline double pair_ulp(const TriData& a, const TriData& b) noexcept {
    const double s = std::max(a.max_abs, b.max_abs);
    if (!(s > 0.0)) {
        return std::ldexp(1.0, -1074);
    }
    return std::ldexp(1.0, std::max(-1074, std::ilogb(s) - 52));
}

inline bool all_same_coord_axis(const TriData& a, const TriData& b) noexcept {
    const double x0 = a.v[0][0];
    if (exact_eq_d(a.v[1][0], x0) && exact_eq_d(a.v[2][0], x0) &&
        exact_eq_d(b.v[0][0], x0) && exact_eq_d(b.v[1][0], x0) && exact_eq_d(b.v[2][0], x0)) {
        return true;
    }
    const double y0 = a.v[0][1];
    if (exact_eq_d(a.v[1][1], y0) && exact_eq_d(a.v[2][1], y0) &&
        exact_eq_d(b.v[0][1], y0) && exact_eq_d(b.v[1][1], y0) && exact_eq_d(b.v[2][1], y0)) {
        return true;
    }
    const double z0 = a.v[0][2];
    if (exact_eq_d(a.v[1][2], z0) && exact_eq_d(a.v[2][2], z0) &&
        exact_eq_d(b.v[0][2], z0) && exact_eq_d(b.v[1][2], z0) && exact_eq_d(b.v[2][2], z0)) {
        return true;
    }
    return false;
}

// ---------------------------------------------------------------------------
// Stage B: FMA-free Knuth / Shewchuk / Veltkamp-Dekker double-double ops
// ---------------------------------------------------------------------------
inline Dd two_sum(double a, double b) noexcept {
    const double s = a + b;
    const double v = s - a;
    const double e = (a - (s - v)) + (b - v);
    return Dd{s, e};
}

inline Dd two_diff(double a, double b) noexcept {
    const double s = a - b;
    const double bv = a - s;
    const double av = s + bv;
    const double e = (a - av) + (bv - b);
    return Dd{s, e};
}

inline Dd two_prod(double a, double b) noexcept {
    const double p = a * b;
    const double ca = kDdSplit * a;
    const double ah = ca - (ca - a);
    const double al = a - ah;
    const double cb = kDdSplit * b;
    const double bh = cb - (cb - b);
    const double bl = b - bh;
    const double e = ((ah * bh - p) + ah * bl + al * bh) + al * bl;
    return Dd{p, e};
}

inline Dd dd_minor2(
    double ah, double al,
    double bh, double bl,
    double ch, double cl,
    double dh, double dl
) noexcept {
    const Dd p1 = two_prod(ah, bh);
    const double p1e = p1.lo + (ah * bl + al * bh);
    const Dd p2 = two_prod(ch, dh);
    const double p2e = p2.lo + (ch * dl + cl * dh);
    const Dd d = two_diff(p1.hi, p2.hi);
    return two_sum(d.hi, d.lo + (p1e - p2e));
}

inline bool dd_comp_in_gate(double m) noexcept {
    return std::isfinite(m) && m >= dd_comp_min() && m <= dd_comp_max();
}

inline bool dd_prod_in_gate(double s) noexcept {
    return std::isfinite(s) && s >= dd_prod_min() && s <= dd_prod_max();
}

struct CrossDdResult {
    Dd n[3];
    double err;
    bool gate;
};

inline CrossDdResult cross_dd(const double a[3], const double b[3], const double c[3]) noexcept {
    CrossDdResult r{{Dd{0.0, 0.0}, Dd{0.0, 0.0}, Dd{0.0, 0.0}}, std::numeric_limits<double>::infinity(), false};
    const double coord_max = std::max(
        abs_max3(a[0], a[1], a[2]),
        std::max(abs_max3(b[0], b[1], b[2]), abs_max3(c[0], c[1], c[2]))
    );
    if (!std::isfinite(coord_max) || !(coord_max < dd_comp_max())) {
        return r;
    }
    const Dd u[3] = {two_diff(b[0], a[0]), two_diff(b[1], a[1]), two_diff(b[2], a[2])};
    const Dd v[3] = {two_diff(c[0], a[0]), two_diff(c[1], a[1]), two_diff(c[2], a[2])};
    const double um = abs_max3(std::abs(u[0].hi) + std::abs(u[0].lo),
                               std::abs(u[1].hi) + std::abs(u[1].lo),
                               std::abs(u[2].hi) + std::abs(u[2].lo));
    const double vm = abs_max3(std::abs(v[0].hi) + std::abs(v[0].lo),
                               std::abs(v[1].hi) + std::abs(v[1].lo),
                               std::abs(v[2].hi) + std::abs(v[2].lo));
    const double scale2 = um * vm;
    if (!dd_comp_in_gate(um) || !dd_comp_in_gate(vm) || !dd_prod_in_gate(scale2)) {
        return r;
    }
    const Dd cx = dd_minor2(u[1].hi, u[1].lo, v[2].hi, v[2].lo, u[2].hi, u[2].lo, v[1].hi, v[1].lo);
    const Dd cy = dd_minor2(u[2].hi, u[2].lo, v[0].hi, v[0].lo, u[0].hi, u[0].lo, v[2].hi, v[2].lo);
    const Dd cz = dd_minor2(u[0].hi, u[0].lo, v[1].hi, v[1].lo, u[1].hi, u[1].lo, v[0].hi, v[0].lo);
    const double err_n = (256.0 * (kEps * kEps)) * scale2;
    if (!std::isfinite(cx.hi) || !std::isfinite(cx.lo) ||
        !std::isfinite(cy.hi) || !std::isfinite(cy.lo) ||
        !std::isfinite(cz.hi) || !std::isfinite(cz.lo) ||
        !std::isfinite(err_n) || !(err_n > 0.0)) {
        return r;
    }
    r.n[0] = cx;
    r.n[1] = cy;
    r.n[2] = cz;
    r.err = err_n;
    r.gate = true;
    return r;
}

// ---------------------------------------------------------------------------
// Stage C: Exact signed int64 base-2^16 limb arithmetic (UB-free)
// ---------------------------------------------------------------------------
struct ExactVecI64 {
    int64_t v[3];
    bool is_zero;
    bool ok;
};

inline ExactVecI64 vec_to_exact_i64(const Dd vec[3], int dims) noexcept {
    ExactVecI64 out{{0, 0, 0}, false, false};
    int e_arr[3] = {0, 0, 0};
    int64_t m_arr[3] = {0, 0, 0};
    bool nz[3] = {false, false, false};
    bool any_nz = false;
    int e_min = 0;
    int e_max = 0;

    for (int k = 0; k < dims; ++k) {
        if (!is_zero_d(vec[k].lo) || !std::isfinite(vec[k].hi)) {
            return out;
        }
        if (!is_zero_d(vec[k].hi)) {
            int exp_i = 0;
            const double mant = std::frexp(vec[k].hi, &exp_i);
            m_arr[k] = static_cast<int64_t>(std::ldexp(mant, 53));
            e_arr[k] = exp_i;
            nz[k] = true;
            if (!any_nz) {
                e_min = exp_i;
                e_max = exp_i;
                any_nz = true;
            } else {
                e_min = std::min(e_min, exp_i);
                e_max = std::max(e_max, exp_i);
            }
        }
    }

    if (!any_nz) {
        out.is_zero = true;
        out.ok = true;
        return out;
    }
    if (e_max - e_min > 9) {
        return out;
    }
    for (int k = 0; k < dims; ++k) {
        if (nz[k]) {
            const int sh = e_arr[k] - e_min;
            out.v[k] = m_arr[k] * (int64_t{1} << sh);
        }
    }
    out.ok = true;
    return out;
}

inline void split4_i64(int64_t x, int64_t limbs[4]) noexcept {
    // Splits |x| < 2^62 into 4 base-2^16 limbs (L0..L2 in [0, 65535], L3 signed) without signed shifts.
    const uint64_t u = static_cast<uint64_t>(x);
    limbs[0] = static_cast<int64_t>(u & 0xFFFFULL);
    limbs[1] = static_cast<int64_t>((u >> 16) & 0xFFFFULL);
    limbs[2] = static_cast<int64_t>((u >> 32) & 0xFFFFULL);
    int64_t l3 = static_cast<int64_t>(u >> 48);
    if (x < 0) {
        l3 -= 65536;
    }
    limbs[3] = l3;
}

inline void minor2_limbs(int64_t a, int64_t b, int64_t c, int64_t d, int64_t out[7]) noexcept {
    int64_t al[4], bl[4], cl[4], dl[4];
    split4_i64(a, al);
    split4_i64(b, bl);
    split4_i64(c, cl);
    split4_i64(d, dl);
    for (int k = 0; k < 7; ++k) {
        out[k] = 0;
    }
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
            out[i + j] += al[i] * bl[j] - cl[i] * dl[j];
        }
    }
}

inline int8_t limbs_sign(const int64_t* limbs, int n) noexcept {
    int64_t carry = 0;
    bool low_nz = false;
    for (int k = 0; k < n; ++k) {
        const int64_t tot = limbs[k] + carry;
        const int64_t rem = static_cast<int64_t>(static_cast<uint64_t>(tot) & 0xFFFFULL);
        carry = (tot - rem) / 65536;
        if (rem != 0) {
            low_nz = true;
        }
    }
    if (carry < 0) return -1;
    if (carry > 0 || low_nz) return 1;
    return 0;
}

// ---------------------------------------------------------------------------
// Stage D: Exact zero-dependency dyadic BigInt arithmetic (matches Fraction(double))
// ---------------------------------------------------------------------------
struct BigInt {
    int8_t sign = 0;          // -1, 0, +1
    std::vector<uint32_t> d;  // little-endian base 2^32, no trailing zeros

    void normalize() noexcept {
        while (!d.empty() && d.back() == 0U) {
            d.pop_back();
        }
        if (d.empty()) {
            sign = 0;
        }
    }
};

inline int bigint_cmp_mag(const BigInt& a, const BigInt& b) noexcept {
    if (a.d.size() != b.d.size()) {
        return a.d.size() < b.d.size() ? -1 : 1;
    }
    for (size_t i = a.d.size(); i-- > 0;) {
        if (a.d[i] != b.d[i]) {
            return a.d[i] < b.d[i] ? -1 : 1;
        }
    }
    return 0;
}

inline BigInt bigint_add_mag(const BigInt& a, const BigInt& b) {
    BigInt out;
    out.sign = 1;
    const size_t n = std::max(a.d.size(), b.d.size());
    out.d.resize(n + 1, 0U);
    uint64_t carry = 0ULL;
    for (size_t i = 0; i < n; ++i) {
        const uint64_t av = (i < a.d.size()) ? static_cast<uint64_t>(a.d[i]) : 0ULL;
        const uint64_t bv = (i < b.d.size()) ? static_cast<uint64_t>(b.d[i]) : 0ULL;
        const uint64_t sum = av + bv + carry;
        out.d[i] = static_cast<uint32_t>(sum & 0xFFFFFFFFULL);
        carry = sum >> 32;
    }
    out.d[n] = static_cast<uint32_t>(carry);
    out.normalize();
    return out;
}

inline BigInt bigint_sub_mag(const BigInt& a, const BigInt& b) {
    // Assumes |a| >= |b|.
    BigInt out;
    out.sign = 1;
    const size_t n = a.d.size();
    out.d.resize(n, 0U);
    uint64_t borrow = 0ULL;
    for (size_t i = 0; i < n; ++i) {
        const uint64_t av = static_cast<uint64_t>(a.d[i]);
        const uint64_t bv = (i < b.d.size()) ? static_cast<uint64_t>(b.d[i]) : 0ULL;
        const uint64_t sub = bv + borrow;
        if (av >= sub) {
            out.d[i] = static_cast<uint32_t>(av - sub);
            borrow = 0ULL;
        } else {
            out.d[i] = static_cast<uint32_t>((uint64_t{1} << 32) + av - sub);
            borrow = 1ULL;
        }
    }
    out.normalize();
    return out;
}

inline BigInt bigint_add(const BigInt& a, const BigInt& b) {
    if (a.sign == 0) return b;
    if (b.sign == 0) return a;
    if (a.sign == b.sign) {
        BigInt out = bigint_add_mag(a, b);
        out.sign = a.sign;
        return out;
    }
    const int c = bigint_cmp_mag(a, b);
    if (c == 0) {
        return BigInt{};
    }
    if (c > 0) {
        BigInt out = bigint_sub_mag(a, b);
        out.sign = a.sign;
        return out;
    }
    BigInt out = bigint_sub_mag(b, a);
    out.sign = b.sign;
    return out;
}

inline BigInt bigint_mul(const BigInt& a, const BigInt& b) {
    if (a.sign == 0 || b.sign == 0) {
        return BigInt{};
    }
    BigInt out;
    out.sign = static_cast<int8_t>(a.sign * b.sign);
    out.d.assign(a.d.size() + b.d.size(), 0U);
    for (size_t i = 0; i < a.d.size(); ++i) {
        uint64_t carry = 0ULL;
        const uint64_t ai = static_cast<uint64_t>(a.d[i]);
        for (size_t j = 0; j < b.d.size(); ++j) {
            const uint64_t cur = static_cast<uint64_t>(out.d[i + j]) +
                                 ai * static_cast<uint64_t>(b.d[j]) + carry;
            out.d[i + j] = static_cast<uint32_t>(cur & 0xFFFFFFFFULL);
            carry = cur >> 32;
        }
        size_t pos = i + b.d.size();
        while (carry > 0ULL) {
            const uint64_t cur = static_cast<uint64_t>(out.d[pos]) + carry;
            out.d[pos] = static_cast<uint32_t>(cur & 0xFFFFFFFFULL);
            carry = cur >> 32;
            ++pos;
        }
    }
    out.normalize();
    return out;
}

inline BigInt bigint_shl(const BigInt& a, size_t bits) {
    if (a.sign == 0 || bits == 0) {
        return a;
    }
    const size_t word_shift = bits / 32;
    const size_t bit_shift = bits % 32;
    BigInt out;
    out.sign = a.sign;
    out.d.assign(a.d.size() + word_shift + (bit_shift ? 1 : 0), 0U);
    if (bit_shift == 0) {
        for (size_t i = 0; i < a.d.size(); ++i) {
            out.d[i + word_shift] = a.d[i];
        }
    } else {
        const size_t rshift = 32 - bit_shift;
        uint32_t carry = 0U;
        for (size_t i = 0; i < a.d.size(); ++i) {
            const uint32_t w = a.d[i];
            out.d[i + word_shift] = (w << bit_shift) | carry;
            carry = w >> rshift;
        }
        out.d[a.d.size() + word_shift] = carry;
    }
    out.normalize();
    return out;
}

// Exact dyadic rational: m * 2^e
struct Dyadic {
    BigInt m;
    int64_t e = 0;

    void strip_trailing_zeros() {
        if (m.sign == 0) {
            e = 0;
            return;
        }
        size_t tz_words = 0;
        while (tz_words < m.d.size() && m.d[tz_words] == 0U) {
            ++tz_words;
        }
        if (tz_words > 0) {
            m.d.erase(m.d.begin(), m.d.begin() + static_cast<std::ptrdiff_t>(tz_words));
            e += static_cast<int64_t>(tz_words) * 32;
        }
        uint32_t tz_bits = 0;
        uint32_t w0 = m.d[0];
        while ((w0 & 1U) == 0U) {
            w0 >>= 1;
            ++tz_bits;
        }
        if (tz_bits > 0) {
            const uint32_t lshift = 32U - tz_bits;
            for (size_t i = 0; i < m.d.size(); ++i) {
                const uint32_t next = (i + 1 < m.d.size()) ? (m.d[i + 1] << lshift) : 0U;
                m.d[i] = (m.d[i] >> tz_bits) | next;
            }
            e += static_cast<int64_t>(tz_bits);
            m.normalize();
        }
    }
};

inline Dyadic dyadic_from_double(double x) {
    Dyadic out;
    if (is_zero_d(x)) {
        return out;
    }
    int exp_i = 0;
    const double mant = std::frexp(std::abs(x), &exp_i);
    const uint64_t mag = static_cast<uint64_t>(std::ldexp(mant, 53));
    out.m.sign = (x < 0.0) ? -1 : 1;
    out.m.d.push_back(static_cast<uint32_t>(mag & 0xFFFFFFFFULL));
    const uint32_t hi = static_cast<uint32_t>(mag >> 32);
    if (hi != 0U) {
        out.m.d.push_back(hi);
    }
    out.e = static_cast<int64_t>(exp_i) - 53;
    out.strip_trailing_zeros();
    return out;
}

inline Dyadic dyadic_one() {
    Dyadic out;
    out.m.sign = 1;
    out.m.d.push_back(1U);
    out.e = 0;
    return out;
}

inline Dyadic dyadic_abs(const Dyadic& a) {
    Dyadic out = a;
    if (out.m.sign < 0) {
        out.m.sign = 1;
    }
    return out;
}

inline Dyadic dyadic_neg(const Dyadic& a) {
    Dyadic out = a;
    out.m.sign = static_cast<int8_t>(-out.m.sign);
    return out;
}

inline Dyadic dyadic_mul_pow2(const Dyadic& a, int64_t p) {
    Dyadic out = a;
    if (out.m.sign != 0) {
        out.e += p;
    }
    return out;
}

inline Dyadic dyadic_add(const Dyadic& a, const Dyadic& b) {
    if (a.m.sign == 0) return b;
    if (b.m.sign == 0) return a;
    Dyadic out;
    if (a.e == b.e) {
        out.m = bigint_add(a.m, b.m);
        out.e = a.e;
    } else if (a.e > b.e) {
        const size_t shift = static_cast<size_t>(a.e - b.e);
        out.m = bigint_add(bigint_shl(a.m, shift), b.m);
        out.e = b.e;
    } else {
        const size_t shift = static_cast<size_t>(b.e - a.e);
        out.m = bigint_add(a.m, bigint_shl(b.m, shift));
        out.e = a.e;
    }
    out.strip_trailing_zeros();
    return out;
}

inline Dyadic dyadic_sub(const Dyadic& a, const Dyadic& b) {
    return dyadic_add(a, dyadic_neg(b));
}

inline Dyadic dyadic_mul(const Dyadic& a, const Dyadic& b) {
    if (a.m.sign == 0 || b.m.sign == 0) {
        return Dyadic{};
    }
    Dyadic out;
    out.m = bigint_mul(a.m, b.m);
    out.e = a.e + b.e;
    out.strip_trailing_zeros();
    return out;
}

inline int dyadic_cmp(const Dyadic& a, const Dyadic& b) {
    if (a.m.sign != b.m.sign) {
        return a.m.sign < b.m.sign ? -1 : 1;
    }
    if (a.m.sign == 0) {
        return 0;
    }
    const Dyadic d = dyadic_sub(a, b);
    return static_cast<int>(d.m.sign);
}

struct DyVec3 {
    Dyadic x, y, z;
};

struct DyVec2 {
    Dyadic x, y;
};

inline DyVec3 dy_from_pt3(const double p[3]) {
    return DyVec3{dyadic_from_double(p[0]), dyadic_from_double(p[1]), dyadic_from_double(p[2])};
}

inline DyVec3 dy_sub3(const DyVec3& a, const DyVec3& b) {
    return DyVec3{dyadic_sub(a.x, b.x), dyadic_sub(a.y, b.y), dyadic_sub(a.z, b.z)};
}

inline DyVec3 dy_cross3(const DyVec3& u, const DyVec3& v) {
    return DyVec3{
        dyadic_sub(dyadic_mul(u.y, v.z), dyadic_mul(u.z, v.y)),
        dyadic_sub(dyadic_mul(u.z, v.x), dyadic_mul(u.x, v.z)),
        dyadic_sub(dyadic_mul(u.x, v.y), dyadic_mul(u.y, v.x)),
    };
}

inline Dyadic dy_dot3(const DyVec3& u, const DyVec3& v) {
    return dyadic_add(dyadic_add(dyadic_mul(u.x, v.x), dyadic_mul(u.y, v.y)), dyadic_mul(u.z, v.z));
}

inline Dyadic dy_l1_3(const DyVec3& v) {
    return dyadic_add(dyadic_add(dyadic_abs(v.x), dyadic_abs(v.y)), dyadic_abs(v.z));
}

inline bool dy_is_zero3(const DyVec3& v) noexcept {
    return v.x.m.sign == 0 && v.y.m.sign == 0 && v.z.m.sign == 0;
}

inline Dyadic dy_orient2d(const DyVec2& p, const DyVec2& q, const DyVec2& r) {
    return dyadic_sub(
        dyadic_mul(dyadic_sub(q.x, p.x), dyadic_sub(r.y, p.y)),
        dyadic_mul(dyadic_sub(q.y, p.y), dyadic_sub(r.x, p.x))
    );
}

struct DyFrac {
    Dyadic num;
    Dyadic den;  // strictly positive
};

inline int dy_frac_cmp(const DyFrac& a, const DyFrac& b) {
    return dyadic_cmp(dyadic_mul(a.num, b.den), dyadic_mul(b.num, a.den));
}

// ---------------------------------------------------------------------------
// Exact Stage B / C / D predicate wrappers
// ---------------------------------------------------------------------------
struct ExactVerdict {
    bool nonzero;
    bool decided;
};

inline ExactVerdict cross_nonzero_stage_bc(const double a[3], const double b[3], const double c[3]) noexcept {
    const CrossDdResult cr = cross_dd(a, b, c);
    if (cr.gate && abs_max3(cr.n[0].hi, cr.n[1].hi, cr.n[2].hi) > cr.err) {
        return ExactVerdict{true, true};
    }
    const Dd u[3] = {two_diff(b[0], a[0]), two_diff(b[1], a[1]), two_diff(b[2], a[2])};
    const Dd v[3] = {two_diff(c[0], a[0]), two_diff(c[1], a[1]), two_diff(c[2], a[2])};
    const ExactVecI64 ui = vec_to_exact_i64(u, 3);
    const ExactVecI64 vi = vec_to_exact_i64(v, 3);
    if (ui.ok && vi.ok) {
        if (ui.is_zero || vi.is_zero) {
            return ExactVerdict{false, true};
        }
        int64_t lx[7], ly[7], lz[7];
        minor2_limbs(ui.v[1], vi.v[2], ui.v[2], vi.v[1], lx);
        minor2_limbs(ui.v[2], vi.v[0], ui.v[0], vi.v[2], ly);
        minor2_limbs(ui.v[0], vi.v[1], ui.v[1], vi.v[0], lz);
        const bool nz = (limbs_sign(lx, 7) != 0) || (limbs_sign(ly, 7) != 0) || (limbs_sign(lz, 7) != 0);
        return ExactVerdict{nz, true};
    }
    return ExactVerdict{false, false};
}

inline bool cross_nonzero_exact(const double a[3], const double b[3], const double c[3]) {
    const ExactVerdict bc = cross_nonzero_stage_bc(a, b, c);
    if (bc.decided) {
        return bc.nonzero;
    }
    const DyVec3 da = dy_from_pt3(a);
    const DyVec3 n = dy_cross3(dy_sub3(dy_from_pt3(b), da), dy_sub3(dy_from_pt3(c), da));
    return !dy_is_zero3(n);
}

struct Orient3dResult {
    double det_h;
    double det_l;
    double err_b;
    int8_t sgn;
    bool decided;
};

inline Orient3dResult orient3d_stage_b(
    const double a[3], const double b[3], const double c[3], const double d[3],
    bool stage_c
) noexcept {
    Orient3dResult r{0.0, 0.0, std::numeric_limits<double>::infinity(), 0, false};
    const double coord_max = std::max(
        std::max(abs_max3(a[0], a[1], a[2]), abs_max3(b[0], b[1], b[2])),
        std::max(abs_max3(c[0], c[1], c[2]), abs_max3(d[0], d[1], d[2]))
    );
    const Dd u[3] = {two_diff(b[0], a[0]), two_diff(b[1], a[1]), two_diff(b[2], a[2])};
    const Dd v[3] = {two_diff(c[0], a[0]), two_diff(c[1], a[1]), two_diff(c[2], a[2])};
    const Dd w[3] = {two_diff(d[0], a[0]), two_diff(d[1], a[1]), two_diff(d[2], a[2])};

    if (std::isfinite(coord_max) && coord_max < dd_comp_max()) {
        const double um = abs_max3(std::abs(u[0].hi) + std::abs(u[0].lo),
                                   std::abs(u[1].hi) + std::abs(u[1].lo),
                                   std::abs(u[2].hi) + std::abs(u[2].lo));
        const double vm = abs_max3(std::abs(v[0].hi) + std::abs(v[0].lo),
                                   std::abs(v[1].hi) + std::abs(v[1].lo),
                                   std::abs(v[2].hi) + std::abs(v[2].lo));
        const double wm = abs_max3(std::abs(w[0].hi) + std::abs(w[0].lo),
                                   std::abs(w[1].hi) + std::abs(w[1].lo),
                                   std::abs(w[2].hi) + std::abs(w[2].lo));
        const double scale3 = (um * vm) * wm;
        if (dd_comp_in_gate(um) && dd_comp_in_gate(vm) && dd_comp_in_gate(wm) && dd_prod_in_gate(scale3)) {
            const Dd cx = dd_minor2(u[1].hi, u[1].lo, v[2].hi, v[2].lo, u[2].hi, u[2].lo, v[1].hi, v[1].lo);
            const Dd cy = dd_minor2(u[2].hi, u[2].lo, v[0].hi, v[0].lo, u[0].hi, u[0].lo, v[2].hi, v[2].lo);
            const Dd cz = dd_minor2(u[0].hi, u[0].lo, v[1].hi, v[1].lo, u[1].hi, u[1].lo, v[0].hi, v[0].lo);

            const Dd qx = two_prod(cx.hi, w[0].hi);
            const Dd tx = two_sum(qx.hi, qx.lo + (cx.hi * w[0].lo + cx.lo * w[0].hi));
            const Dd qy = two_prod(cy.hi, w[1].hi);
            const Dd ty = two_sum(qy.hi, qy.lo + (cy.hi * w[1].lo + cy.lo * w[1].hi));
            const Dd qz = two_prod(cz.hi, w[2].hi);
            const Dd tz = two_sum(qz.hi, qz.lo + (cz.hi * w[2].lo + cz.lo * w[2].hi));

            const Dd s01a = two_sum(tx.hi, ty.hi);
            const Dd s01 = two_sum(s01a.hi, s01a.lo + (tx.lo + ty.lo));
            const Dd sa = two_sum(s01.hi, tz.hi);
            const Dd det = two_sum(sa.hi, sa.lo + (s01.lo + tz.lo));
            const double eb = (4096.0 * (kEps * kEps)) * scale3;

            r.det_h = det.hi;
            r.det_l = det.lo;
            r.err_b = eb;
            if (std::isfinite(det.hi) && std::isfinite(det.lo) && std::isfinite(eb) &&
                eb > 0.0 && std::abs(det.hi) > eb) {
                r.sgn = det.hi > 0.0 ? 1 : -1;
                r.decided = true;
                return r;
            }
        }
    }

    if (stage_c) {
        const ExactVecI64 ui = vec_to_exact_i64(u, 3);
        const ExactVecI64 vi = vec_to_exact_i64(v, 3);
        const ExactVecI64 wi = vec_to_exact_i64(w, 3);
        if (ui.ok && vi.ok && wi.ok) {
            if (ui.is_zero || vi.is_zero || wi.is_zero) {
                r.sgn = 0;
                r.decided = true;
                return r;
            }
            int64_t cx[7], cy[7], cz[7];
            minor2_limbs(ui.v[1], vi.v[2], ui.v[2], vi.v[1], cx);
            minor2_limbs(ui.v[2], vi.v[0], ui.v[0], vi.v[2], cy);
            minor2_limbs(ui.v[0], vi.v[1], ui.v[1], vi.v[0], cz);
            int64_t wx[4], wy[4], wz[4];
            split4_i64(wi.v[0], wx);
            split4_i64(wi.v[1], wy);
            split4_i64(wi.v[2], wz);
            int64_t det_limbs[10] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
            for (int p = 0; p < 7; ++p) {
                for (int q = 0; q < 4; ++q) {
                    det_limbs[p + q] += cx[p] * wx[q] + cy[p] * wy[q] + cz[p] * wz[q];
                }
            }
            r.sgn = limbs_sign(det_limbs, 10);
            r.decided = true;
        }
    }
    return r;
}

inline int8_t orient3d_exact_sign(
    const double a[3], const double b[3], const double c[3], const double d[3]
) {
    const Orient3dResult bc = orient3d_stage_b(a, b, c, d, /*stage_c=*/true);
    if (bc.decided) {
        return bc.sgn;
    }
    const DyVec3 da = dy_from_pt3(a);
    const DyVec3 n = dy_cross3(dy_sub3(dy_from_pt3(b), da), dy_sub3(dy_from_pt3(c), da));
    const Dyadic det = dy_dot3(n, dy_sub3(dy_from_pt3(d), da));
    return det.m.sign;
}

struct Orient2dResult {
    int8_t sgn;
    bool decided;
};

inline Orient2dResult orient2d_stage_b(const Vec2& p, const Vec2& q, const Vec2& r) noexcept {
    const double coord_max = std::max(
        std::max(std::abs(p.x), std::abs(p.y)),
        std::max(std::max(std::abs(q.x), std::abs(q.y)), std::max(std::abs(r.x), std::abs(r.y)))
    );
    const Dd u[2] = {two_diff(q.x, p.x), two_diff(q.y, p.y)};
    const Dd v[2] = {two_diff(r.x, p.x), two_diff(r.y, p.y)};

    if (std::isfinite(coord_max) && coord_max < dd_comp_max()) {
        const double um = std::max(std::abs(u[0].hi) + std::abs(u[0].lo),
                                   std::abs(u[1].hi) + std::abs(u[1].lo));
        const double vm = std::max(std::abs(v[0].hi) + std::abs(v[0].lo),
                                   std::abs(v[1].hi) + std::abs(v[1].lo));
        const double scale2 = um * vm;
        if (dd_comp_in_gate(um) && dd_comp_in_gate(vm) && dd_prod_in_gate(scale2)) {
            const Dd det = dd_minor2(u[0].hi, u[0].lo, v[1].hi, v[1].lo, u[1].hi, u[1].lo, v[0].hi, v[0].lo);
            const double eb = (256.0 * (kEps * kEps)) * scale2;
            if (std::isfinite(det.hi) && std::isfinite(det.lo) && std::isfinite(eb) &&
                eb > 0.0 && std::abs(det.hi) > eb) {
                return Orient2dResult{static_cast<int8_t>(det.hi > 0.0 ? 1 : -1), true};
            }
        }
    }

    const ExactVecI64 ui = vec_to_exact_i64(u, 2);
    const ExactVecI64 vi = vec_to_exact_i64(v, 2);
    if (ui.ok && vi.ok) {
        if (ui.is_zero || vi.is_zero) {
            return Orient2dResult{0, true};
        }
        int64_t l[7];
        minor2_limbs(ui.v[0], vi.v[1], ui.v[1], vi.v[0], l);
        return Orient2dResult{limbs_sign(l, 7), true};
    }
    return Orient2dResult{0, false};
}

// ---------------------------------------------------------------------------
// Conservative interval bounds for triangle-plane intersection
// ---------------------------------------------------------------------------
struct IntervalBounds {
    double lo_min;
    double lo_max;
    double hi_min;
    double hi_max;
    bool finite_ok;
};

inline IntervalBounds compute_interval_bounds(
    const double t[3][3],
    const double o[3],
    const double ob[3],
    const int8_t s[3],
    int ax
) noexcept {
    const double inf = std::numeric_limits<double>::infinity();
    double lo_min = inf;
    double lo_max = inf;
    double hi_min = -inf;
    double hi_max = -inf;

    for (int i = 0; i < 3; ++i) {
        const double pi = t[i][ax];
        if (s[i] == 0) {
            lo_min = std::min(lo_min, pi);
            lo_max = std::min(lo_max, pi);
            hi_min = std::max(hi_min, pi);
            hi_max = std::max(hi_max, pi);
        }
        const int j = (i + 1) % 3;
        if (static_cast<int>(s[i]) * static_cast<int>(s[j]) < 0) {
            const double oi = o[i];
            const double oj = o[j];
            const double obi = ob[i];
            const double obj = ob[j];
            const double den = oi - oj;
            const double den_min = (std::abs(oi) - obi) + (std::abs(oj) - obj);
            const bool safe_den =
                (std::abs(oi) > obi) &&
                (std::abs(oj) > obj) &&
                (den_min > 0.0) &&
                std::isfinite(den) &&
                std::isfinite(den_min);
            if (!safe_den) {
                return IntervalBounds{-inf, inf, -inf, inf, false};
            }
            const double tt = oi / den;
            const double dt = (obi + obj) / den_min + 4.0 * kEps;
            const double pj = t[j][ax];
            const double pt_c = pi + (pj - pi) * tt;
            const double err_c = std::abs(pj - pi) * dt +
                                 8.0 * kEps * (std::abs(pi) + std::abs(pj)) +
                                 4.0 * std::numeric_limits<double>::denorm_min();
            const double lo_v = pt_c - err_c;
            const double hi_v = pt_c + err_c;
            lo_min = std::min(lo_min, lo_v);
            lo_max = std::min(lo_max, hi_v);
            hi_min = std::max(hi_min, lo_v);
            hi_max = std::max(hi_max, hi_v);
        }
    }

    const bool fin = std::isfinite(lo_min) && std::isfinite(lo_max) &&
                     std::isfinite(hi_min) && std::isfinite(hi_max);
    return IntervalBounds{lo_min, lo_max, hi_min, hi_max, fin};
}

// ---------------------------------------------------------------------------
// Exact Stage-D triangle-triangle & coplanar overlap fallbacks
// ---------------------------------------------------------------------------
inline void exact_tri_tri_pair(const TriData& a, const TriData& b, bool& out_hit, bool& out_cop) {
    out_hit = false;
    out_cop = false;

    const DyVec3 a0 = dy_from_pt3(a.v[0]);
    const DyVec3 a1 = dy_from_pt3(a.v[1]);
    const DyVec3 a2 = dy_from_pt3(a.v[2]);
    const DyVec3 b0 = dy_from_pt3(b.v[0]);
    const DyVec3 b1 = dy_from_pt3(b.v[1]);
    const DyVec3 b2 = dy_from_pt3(b.v[2]);

    const DyVec3 n1 = dy_cross3(dy_sub3(a1, a0), dy_sub3(a2, a0));
    if (dy_is_zero3(n1)) return;
    const DyVec3 n2 = dy_cross3(dy_sub3(b1, b0), dy_sub3(b2, b0));
    if (dy_is_zero3(n2)) return;

    const DyVec3 ap[3] = {a0, a1, a2};
    const DyVec3 bp[3] = {b0, b1, b2};
    const Dyadic o2[3] = {
        dy_dot3(n1, dy_sub3(b0, a0)),
        dy_dot3(n1, dy_sub3(b1, a0)),
        dy_dot3(n1, dy_sub3(b2, a0)),
    };
    const int s2[3] = {o2[0].m.sign, o2[1].m.sign, o2[2].m.sign};
    if ((s2[0] > 0 && s2[1] > 0 && s2[2] > 0) || (s2[0] < 0 && s2[1] < 0 && s2[2] < 0)) {
        return;
    }
    if (s2[0] == 0 && s2[1] == 0 && s2[2] == 0) {
        out_cop = true;
        return;
    }

    const Dyadic o1[3] = {
        dy_dot3(n2, dy_sub3(a0, b0)),
        dy_dot3(n2, dy_sub3(a1, b0)),
        dy_dot3(n2, dy_sub3(a2, b0)),
    };
    const int s1[3] = {o1[0].m.sign, o1[1].m.sign, o1[2].m.sign};
    if ((s1[0] > 0 && s1[1] > 0 && s1[2] > 0) || (s1[0] < 0 && s1[1] < 0 && s1[2] < 0)) {
        return;
    }
    if (s1[0] == 0 && s1[1] == 0 && s1[2] == 0) {
        out_cop = true;
        return;
    }

    if (((s2[0] >= 0 && s2[1] >= 0 && s2[2] >= 0) || (s2[0] <= 0 && s2[1] <= 0 && s2[2] <= 0)) &&
        ((s2[0] == 0) + (s2[1] == 0) + (s2[2] == 0) == 1)) {
        return;
    }
    if (((s1[0] >= 0 && s1[1] >= 0 && s1[2] >= 0) || (s1[0] <= 0 && s1[1] <= 0 && s1[2] <= 0)) &&
        ((s1[0] == 0) + (s1[1] == 0) + (s1[2] == 0) == 1)) {
        return;
    }

    const DyVec3 D = dy_cross3(n1, n2);
    int ax = 0;
    Dyadic best = dyadic_abs(D.x);
    const Dyadic d1_abs = dyadic_abs(D.y);
    if (dyadic_cmp(d1_abs, best) > 0) {
        ax = 1;
        best = d1_abs;
    }
    const Dyadic d2_abs = dyadic_abs(D.z);
    if (dyadic_cmp(d2_abs, best) > 0) {
        ax = 2;
    }

    auto coord = [ax](const DyVec3& p) -> const Dyadic& {
        return (ax == 0) ? p.x : ((ax == 1) ? p.y : p.z);
    };
    auto exact_interval = [&coord](const DyVec3 pts[3], const Dyadic o[3], const int s[3], DyFrac& lo, DyFrac& hi) {
        const Dyadic one = dyadic_one();
        bool have = false;
        for (int i = 0; i < 3; ++i) {
            if (s[i] == 0) {
                DyFrac v{coord(pts[i]), one};
                if (!have) {
                    lo = v;
                    hi = v;
                    have = true;
                } else {
                    if (dy_frac_cmp(v, lo) < 0) lo = v;
                    if (dy_frac_cmp(v, hi) > 0) hi = v;
                }
            }
            const int j = (i + 1) % 3;
            if ((s[i] > 0 && s[j] < 0) || (s[i] < 0 && s[j] > 0)) {
                Dyadic num = dyadic_sub(dyadic_mul(coord(pts[j]), o[i]), dyadic_mul(coord(pts[i]), o[j]));
                Dyadic den = dyadic_sub(o[i], o[j]);
                if (den.m.sign < 0) {
                    num = dyadic_neg(num);
                    den = dyadic_neg(den);
                }
                DyFrac v{num, den};
                if (!have) {
                    lo = v;
                    hi = v;
                    have = true;
                } else {
                    if (dy_frac_cmp(v, lo) < 0) lo = v;
                    if (dy_frac_cmp(v, hi) > 0) hi = v;
                }
            }
        }
    };

    DyFrac lo1, hi1, lo2, hi2;
    exact_interval(ap, o1, s1, lo1, hi1);
    exact_interval(bp, o2, s2, lo2, hi2);
    const DyFrac& lo_max = (dy_frac_cmp(lo1, lo2) > 0) ? lo1 : lo2;
    const DyFrac& hi_min = (dy_frac_cmp(hi1, hi2) < 0) ? hi1 : hi2;
    out_hit = dy_frac_cmp(lo_max, hi_min) < 0;
}

inline bool exact_coplanar_overlap_pair(const TriData& a, const TriData& b) {
    const DyVec3 a0 = dy_from_pt3(a.v[0]);
    const DyVec3 a1 = dy_from_pt3(a.v[1]);
    const DyVec3 a2 = dy_from_pt3(a.v[2]);
    const DyVec3 b0 = dy_from_pt3(b.v[0]);
    const DyVec3 b1 = dy_from_pt3(b.v[1]);
    const DyVec3 b2 = dy_from_pt3(b.v[2]);

    const DyVec3 n = dy_cross3(dy_sub3(a1, a0), dy_sub3(a2, a0));
    if (dy_is_zero3(n)) {
        return false;
    }
    int drop = 0;
    Dyadic best = dyadic_abs(n.x);
    const Dyadic ny_abs = dyadic_abs(n.y);
    if (dyadic_cmp(ny_abs, best) > 0) {
        drop = 1;
        best = ny_abs;
    }
    const Dyadic nz_abs = dyadic_abs(n.z);
    if (dyadic_cmp(nz_abs, best) > 0) {
        drop = 2;
    }
    const int ax0 = (drop + 1) % 3;
    const int ax1 = (drop + 2) % 3;

    auto proj = [ax0, ax1](const DyVec3& p) -> DyVec2 {
        const Dyadic& c0 = (ax0 == 0) ? p.x : ((ax0 == 1) ? p.y : p.z);
        const Dyadic& c1 = (ax1 == 0) ? p.x : ((ax1 == 1) ? p.y : p.z);
        return DyVec2{c0, c1};
    };

    const DyVec2 ta[3] = {proj(a0), proj(a1), proj(a2)};
    const DyVec2 tb[3] = {proj(b0), proj(b1), proj(b2)};

    for (int pass = 0; pass < 2; ++pass) {
        const DyVec2* tri = (pass == 0) ? ta : tb;
        const DyVec2* other = (pass == 0) ? tb : ta;
        const Dyadic area2 = dy_orient2d(tri[0], tri[1], tri[2]);
        if (area2.m.sign == 0) {
            return false;
        }
        const int sgn = area2.m.sign > 0 ? 1 : -1;
        for (int i = 0; i < 3; ++i) {
            const DyVec2& p = tri[i];
            const DyVec2& q = tri[(i + 1) % 3];
            bool any_in = false;
            for (int j = 0; j < 3; ++j) {
                if (dy_orient2d(p, q, other[j]).m.sign * sgn > 0) {
                    any_in = true;
                    break;
                }
            }
            if (!any_in) {
                return false;
            }
        }
    }
    return true;
}

inline bool exact_tip_near_plane(const TriData& tri, const double tip[3], double ulp) {
    const DyVec3 a = dy_from_pt3(tri.v[0]);
    const DyVec3 e1 = dy_sub3(dy_from_pt3(tri.v[1]), a);
    const DyVec3 e2 = dy_sub3(dy_from_pt3(tri.v[2]), a);
    const DyVec3 rel = dy_sub3(dy_from_pt3(tip), a);
    const DyVec3 n = dy_cross3(e1, e2);
    if (dy_is_zero3(n)) {
        return false;
    }
    const Dyadic det = dy_dot3(n, rel);
    const Dyadic sens_vec = dyadic_add(dyadic_add(dy_l1_3(n), dy_l1_3(dy_cross3(e2, rel))),
                                       dy_l1_3(dy_cross3(rel, e1)));
    const Dyadic sens = dyadic_mul(sens_vec, dyadic_from_double(ulp));
    // kSharedCoplanarUlps == 4.0 == 2^2
    return dyadic_cmp(dyadic_abs(det), dyadic_mul_pow2(sens, 2)) <= 0;
}

// ---------------------------------------------------------------------------
// Exact coplanarity check (when AABBs are disjoint or shared >= 2)
// ---------------------------------------------------------------------------
inline bool is_exact_coplanar_only(const TriData& a, const TriData& b, int shared) {
    if (a.n_state == 2 || b.n_state == 2) {
        return false;
    }
    // Ensure both triangles are genuinely non-degenerate.
    bool a_nz = (a.n_state == 1);
    if (!a_nz) {
        a_nz = cross_nonzero_exact(a.v[0], a.v[1], a.v[2]);
        if (!a_nz) return false;
    }
    bool b_nz = (b.n_state == 1);
    if (!b_nz) {
        b_nz = cross_nonzero_exact(b.v[0], b.v[1], b.v[2]);
        if (!b_nz) return false;
    }
    if (all_same_coord_axis(a, b)) {
        return true;
    }
    if (shared == 3) {
        return true;
    }
    const bool a_cert = (a.n_state == 1);
    for (int k = 0; k < 3; ++k) {
        const double* tip = b.v[k];
        if (pt3_eq(tip, a.v[0]) || pt3_eq(tip, a.v[1]) || pt3_eq(tip, a.v[2])) {
            continue;
        }
        if (a_cert) {
            const double rx = tip[0] - a.v[0][0];
            const double ry = tip[1] - a.v[0][1];
            const double rz = tip[2] - a.v[0][2];
            const double o = a.nx * rx + a.ny * ry + a.nz * rz;
            const double wm = abs_max3(rx, ry, rz);
            const double ob = 64.0 * kEps * (a.e1m * a.e2m) * wm + 16.0 * kTiny * std::max(wm, 1.0);
            if (std::isfinite(o) && std::isfinite(ob) && std::abs(o) > ob) {
                return false;
            }
        }
        if (orient3d_exact_sign(a.v[0], a.v[1], a.v[2], tip) != 0) {
            return false;
        }
    }
    return true;
}

// ---------------------------------------------------------------------------
// Near-coplanar tip filter (Stage A -> Stage B DD -> Stage D exact Dyadic)
// ---------------------------------------------------------------------------
struct CachedDdNormal {
    CrossDdResult cr;
    bool ready = false;
    bool cert_nz = false;
    bool cert_zero = false;
};

inline void ensure_dd_normal(const TriData& tri, CachedDdNormal& cache) {
    if (cache.ready) {
        return;
    }
    cache.cr = cross_dd(tri.v[0], tri.v[1], tri.v[2]);
    cache.cert_nz = (tri.n_state == 1) ||
                    (cache.cr.gate && abs_max3(cache.cr.n[0].hi, cache.cr.n[1].hi, cache.cr.n[2].hi) > cache.cr.err);
    cache.cert_zero = false;
    if (!cache.cert_nz) {
        const ExactVerdict bc = cross_nonzero_stage_bc(tri.v[0], tri.v[1], tri.v[2]);
        if (bc.decided) {
            cache.cert_nz = bc.nonzero;
            cache.cert_zero = !bc.nonzero;
        }
    }
    cache.ready = true;
}

inline double l1_dd_hi(const Dd v[3]) noexcept {
    return (std::abs(v[0].hi) + std::abs(v[1].hi)) + std::abs(v[2].hi);
}

inline double l1_dd_lo(const Dd v[3]) noexcept {
    return (std::abs(v[0].lo) + std::abs(v[1].lo)) + std::abs(v[2].lo);
}

inline bool tip_near_plane_stage_a_reject(const TriData& tri, const double tip[3], double ulp, bool& out_orient_nz) noexcept {
    out_orient_nz = false;
    if (tri.n_state != 1) {
        return false;
    }
    const double e1x = tri.v[1][0] - tri.v[0][0];
    const double e1y = tri.v[1][1] - tri.v[0][1];
    const double e1z = tri.v[1][2] - tri.v[0][2];
    const double e2x = tri.v[2][0] - tri.v[0][0];
    const double e2y = tri.v[2][1] - tri.v[0][1];
    const double e2z = tri.v[2][2] - tri.v[0][2];
    const double rx = tip[0] - tri.v[0][0];
    const double ry = tip[1] - tri.v[0][1];
    const double rz = tip[2] - tri.v[0][2];

    const double det = tri.nx * rx + tri.ny * ry + tri.nz * rz;
    const double wm = abs_max3(rx, ry, rz);
    const double det_err = 64.0 * kEps * (tri.e1m * tri.e2m) * wm + 16.0 * kTiny * std::max(wm, 1.0);
    const double ad = std::abs(det);
    if (!std::isfinite(det) || !std::isfinite(det_err)) {
        return false;
    }
    if (ad > det_err) {
        out_orient_nz = true;
    } else {
        return false;
    }
    const double c2x = e2y * rz - e2z * ry;
    const double c2y = e2z * rx - e2x * rz;
    const double c2z = e2x * ry - e2y * rx;
    const double c3x = ry * e1z - rz * e1y;
    const double c3y = rz * e1x - rx * e1z;
    const double c3z = rx * e1y - ry * e1x;
    const double c2_l1 = std::abs(c2x) + std::abs(c2y) + std::abs(c2z);
    const double c3_l1 = std::abs(c3x) + std::abs(c3y) + std::abs(c3z);
    const double sens = (tri.n_l1 + c2_l1 + c3_l1) * ulp;
    const double c2_bnd = 16.0 * kEps * tri.e2m * wm + 16.0 * kTiny;
    const double c3_bnd = 16.0 * kEps * wm * tri.e1m + 16.0 * kTiny;
    const double sens_err = (3.0 * (tri.n_bnd + c2_bnd + c3_bnd)) * ulp + 8.0 * kEps * sens + 16.0 * kTiny;
    const double lim_hi = kSharedCoplanarUlps * (sens + sens_err);
    if (!std::isfinite(sens) || !std::isfinite(sens_err) || !std::isfinite(lim_hi)) {
        return false;
    }
    return (ad - det_err) > lim_hi;
}

inline bool tip_near_plane(const TriData& tri, const double tip[3], double ulp, CachedDdNormal& cache) {
    if (tri.n_state == 2) {
        return false;
    }
    if (tri.n_state == 1) {
        const double e1x = tri.v[1][0] - tri.v[0][0];
        const double e1y = tri.v[1][1] - tri.v[0][1];
        const double e1z = tri.v[1][2] - tri.v[0][2];
        const double e2x = tri.v[2][0] - tri.v[0][0];
        const double e2y = tri.v[2][1] - tri.v[0][1];
        const double e2z = tri.v[2][2] - tri.v[0][2];
        const double rx = tip[0] - tri.v[0][0];
        const double ry = tip[1] - tri.v[0][1];
        const double rz = tip[2] - tri.v[0][2];
        const double det = tri.nx * rx + tri.ny * ry + tri.nz * rz;
        const double c2x = e2y * rz - e2z * ry;
        const double c2y = e2z * rx - e2x * rz;
        const double c2z = e2x * ry - e2y * rx;
        const double c3x = ry * e1z - rz * e1y;
        const double c3y = rz * e1x - rx * e1z;
        const double c3z = rx * e1y - ry * e1x;
        const double sens = (tri.n_l1 + (std::abs(c2x) + std::abs(c2y) + std::abs(c2z)) +
                             (std::abs(c3x) + std::abs(c3y) + std::abs(c3z))) * ulp;
        const double wm = abs_max3(rx, ry, rz);
        const double det_err = 64.0 * kEps * (tri.e1m * tri.e2m) * wm + 16.0 * kTiny * std::max(wm, 1.0);
        const double c2_bnd = 16.0 * kEps * tri.e2m * wm + 16.0 * kTiny;
        const double c3_bnd = 16.0 * kEps * wm * tri.e1m + 16.0 * kTiny;
        const double sens_err = (3.0 * (tri.n_bnd + c2_bnd + c3_bnd)) * ulp + 8.0 * kEps * sens + 16.0 * kTiny;
        const double ad = std::abs(det);
        const double lim_hi = kSharedCoplanarUlps * (sens + sens_err);
        const double lim_lo = kSharedCoplanarUlps * (sens - sens_err);
        if (std::isfinite(det) && std::isfinite(sens) && std::isfinite(det_err) && std::isfinite(sens_err)) {
            if (ad - det_err > lim_hi) {
                return false;
            }
            if (ad + det_err <= lim_lo) {
                return true;
            }
        }
    }

    // Stage B double-double interval filter
    ensure_dd_normal(tri, cache);
    if (cache.cert_zero) {
        return false;
    }
    const bool ok_ulp = std::isfinite(ulp) && ulp > 0.0;
    const bool eq_tip = pt3_eq(tip, tri.v[0]) || pt3_eq(tip, tri.v[1]) || pt3_eq(tip, tri.v[2]);
    if (cache.cert_nz && ok_ulp && eq_tip) {
        return true;
    }
    if (cache.cert_nz && ok_ulp && !eq_tip && cache.cr.gate) {
        const Orient3dResult o = orient3d_stage_b(tri.v[0], tri.v[1], tri.v[2], tip, /*stage_c=*/false);
        const CrossDdResult c2 = cross_dd(tri.v[0], tri.v[2], tip);
        const CrossDdResult c3 = cross_dd(tri.v[0], tip, tri.v[1]);
        if (c2.gate && c3.gate && std::isfinite(o.det_h) && std::isfinite(o.det_l) &&
            std::isfinite(o.err_b) && o.err_b > 0.0) {
            const double ah = std::abs(o.det_h);
            const double al = std::abs(o.det_l);
            const double rad_det = (1.0 + 2.0 * kEps) * (al + o.err_b);
            const double ad_hi = (1.0 + 2.0 * kEps) * (ah + rad_det);
            const double ad_lo = (ah > rad_det) ? (1.0 - kEps) * (ah - rad_det) : 0.0;

            const double H_f = (l1_dd_hi(cache.cr.n) + l1_dd_hi(c2.n)) + l1_dd_hi(c3.n);
            const double L_f = (l1_dd_lo(cache.cr.n) + l1_dd_lo(c2.n)) + l1_dd_lo(c3.n);
            const double E_f = 3.0 * ((cache.cr.err + c2.err) + c3.err);
            const double rad_S = (1.0 + 4.0 * kEps) * (L_f + E_f);
            const double S_hi = (1.0 + 4.0 * kEps) * (H_f + rad_S);
            const double H_lo = (1.0 - 3.0 * kEps) * H_f;
            const double S_lo = (H_lo > rad_S) ? (1.0 - kEps) * (H_lo - rad_S) : 0.0;

            const double sens_hi = (1.0 + 2.0 * kEps) * (S_hi * ulp) + kTiny;
            const double sens_lo = std::max(0.0, (1.0 - kEps) * (S_lo * ulp) - kTiny);
            const double lim_lo_dd = kSharedCoplanarUlps * sens_lo;
            const double lim_hi_dd = kSharedCoplanarUlps * sens_hi;
            if (std::isfinite(ad_hi) && std::isfinite(lim_hi_dd)) {
                if (ad_lo > lim_hi_dd) {
                    return false;
                }
                if (ad_hi <= lim_lo_dd) {
                    return true;
                }
            }
        }
    }

    // Stage D exact dyadic rational fallback
    return exact_tip_near_plane(tri, tip, ulp);
}

inline bool near_coplanar_shared(
    const TriData& a,
    const TriData& b,
    const bool shared_a[3],
    const bool shared_b[3],
    double ulp
) {
    if (a.n_state == 2 || b.n_state == 2) {
        return false;
    }
    if (!std::isfinite(a.max_abs) || !std::isfinite(b.max_abs)) {
        return false;
    }
    CachedDdNormal cache_a;
    for (int k = 0; k < 3; ++k) {
        if (!shared_b[k] && !tip_near_plane(a, b.v[k], ulp, cache_a)) {
            return false;
        }
    }
    CachedDdNormal cache_b;
    for (int k = 0; k < 3; ++k) {
        if (!shared_a[k] && !tip_near_plane(b, a.v[k], ulp, cache_b)) {
            return false;
        }
    }
    return true;
}

// ---------------------------------------------------------------------------
// Positive-area 2D overlap test for coplanar & near-coplanar pairs
// ---------------------------------------------------------------------------
inline bool coplanar_overlap(const TriData& a, const TriData& b, bool exact_coplanar_rows) {
    if (a.n_state == 2 || b.n_state == 2) {
        return false;
    }
    const double an[3] = {std::abs(a.nx), std::abs(a.ny), std::abs(a.nz)};
    int drop = 0;
    if (an[1] > an[drop]) drop = 1;
    if (an[2] > an[drop]) drop = 2;
    const double n_max = an[drop];

    bool drop_cert = false;
    if (exact_coplanar_rows) {
        drop_cert = std::isfinite(n_max) && std::isfinite(a.n_bnd) && (n_max > a.n_bnd);
    } else {
        const double o1 = an[(drop + 1) % 3];
        const double o2 = an[(drop + 2) % 3];
        drop_cert = std::isfinite(an[0]) && std::isfinite(an[1]) && std::isfinite(an[2]) &&
                    std::isfinite(a.n_bnd) && (n_max > a.n_bnd) &&
                    ((n_max - a.n_bnd) > (o1 + a.n_bnd)) &&
                    ((n_max - a.n_bnd) > (o2 + a.n_bnd));
    }

    bool need_exact = !drop_cert;
    int stage_b_drop = drop;

    if (drop_cert) {
        const int ax0 = (drop + 1) % 3;
        const int ax1 = (drop + 2) % 3;
        const Vec2 a2[3] = {
            {a.v[0][ax0], a.v[0][ax1]}, {a.v[1][ax0], a.v[1][ax1]}, {a.v[2][ax0], a.v[2][ax1]}
        };
        const Vec2 b2[3] = {
            {b.v[0][ax0], b.v[0][ax1]}, {b.v[1][ax0], b.v[1][ax1]}, {b.v[2][ax0], b.v[2][ax1]}
        };

        for (int pass = 0; pass < 2; ++pass) {
            const Vec2* tri = (pass == 0) ? a2 : b2;
            const Vec2* other = (pass == 0) ? b2 : a2;
            const double e01x = tri[1].x - tri[0].x;
            const double e01y = tri[1].y - tri[0].y;
            const double e02x = tri[2].x - tri[0].x;
            const double e02y = tri[2].y - tri[0].y;
            const double area2 = e01x * e02y - e01y * e02x;
            const double area_bnd = 16.0 * kEps * std::max(std::abs(e01x), std::abs(e01y)) *
                                    std::max(std::abs(e02x), std::abs(e02y)) + 16.0 * kTiny;
            const bool tri_unc = !std::isfinite(area2) || !std::isfinite(area_bnd) || !(std::abs(area2) > area_bnd);
            if (tri_unc) {
                need_exact = true;
                continue;
            }
            const double sgn = (area2 > area_bnd) ? 1.0 : -1.0;
            for (int i = 0; i < 3; ++i) {
                const Vec2& p = tri[i];
                const Vec2& q = tri[(i + 1) % 3];
                const double ex = q.x - p.x;
                const double ey = q.y - p.y;
                const double em = std::max(std::abs(ex), std::abs(ey));
                bool any_in = false;
                bool all_out = true;
                for (int j = 0; j < 3; ++j) {
                    const Vec2& w = other[j];
                    const bool on_end = pt2_eq(w, p) || pt2_eq(w, q);
                    if (on_end) {
                        continue;
                    }
                    const double dx = w.x - p.x;
                    const double dy = w.y - p.y;
                    const double side = ex * dy - ey * dx;
                    const double dm = std::max(std::abs(dx), std::abs(dy));
                    const double tol = 16.0 * kEps * em * dm + 16.0 * kTiny;
                    const double val = side * sgn;
                    if (std::isfinite(val) && std::isfinite(tol)) {
                        if (val > tol) {
                            any_in = true;
                            all_out = false;
                        } else if (!(val < -tol)) {
                            all_out = false;
                        }
                    } else {
                        all_out = false;
                    }
                }
                if (all_out) {
                    return false;
                }
                if (!any_in) {
                    need_exact = true;
                }
            }
        }
        if (!need_exact) {
            return true;
        }
    }

    // Stage B: certify drop axis (if needed for near-coplanar) & run 2D DD/int64 orient2d
    bool have_stage_b_drop = drop_cert;
    if (!have_stage_b_drop && !exact_coplanar_rows) {
        const CrossDdResult cr = cross_dd(a.v[0], a.v[1], a.v[2]);
        if (cr.gate) {
            double ah[3], al[3];
            for (int k = 0; k < 3; ++k) {
                ah[k] = std::abs(cr.n[k].hi);
                al[k] = (cr.n[k].hi > 0.0) ? cr.n[k].lo :
                        ((cr.n[k].hi < 0.0) ? -cr.n[k].lo : std::abs(cr.n[k].lo));
            }
            if (std::abs(cr.n[0].lo) <= ah[0] && std::abs(cr.n[1].lo) <= ah[1] && std::abs(cr.n[2].lo) <= ah[2]) {
                int dr = 0;
                if (ah[1] > ah[0] || (!(ah[1] < ah[0]) && al[1] > al[0])) dr = 1;
                if (ah[2] > ah[dr] || (!(ah[2] < ah[dr]) && al[2] > al[dr])) dr = 2;
                const int o1 = (dr + 1) % 3;
                const int o2 = (dr + 2) % 3;
                const Dd d1 = two_diff(ah[dr], ah[o1]);
                const Dd d2 = two_diff(ah[dr], ah[o2]);
                const double gap1 = d1.hi + (d1.lo + (al[dr] - al[o1]));
                const double gap2 = d2.hi + (d2.lo + (al[dr] - al[o2]));
                const double m1 = 4.0 * cr.err + 4.0 * kEps * std::abs(d1.hi);
                const double m2 = 4.0 * cr.err + 4.0 * kEps * std::abs(d2.hi);
                if (ah[dr] > 4.0 * cr.err &&
                    std::isfinite(gap1) && std::isfinite(m1) && gap1 > m1 &&
                    std::isfinite(gap2) && std::isfinite(m2) && gap2 > m2) {
                    stage_b_drop = dr;
                    have_stage_b_drop = true;
                }
            }
        }
    }

    if (have_stage_b_drop) {
        const int ax0 = (stage_b_drop + 1) % 3;
        const int ax1 = (stage_b_drop + 2) % 3;
        const Vec2 a2[3] = {
            {a.v[0][ax0], a.v[0][ax1]}, {a.v[1][ax0], a.v[1][ax1]}, {a.v[2][ax0], a.v[2][ax1]}
        };
        const Vec2 b2[3] = {
            {b.v[0][ax0], b.v[0][ax1]}, {b.v[1][ax0], b.v[1][ax1]}, {b.v[2][ax0], b.v[2][ax1]}
        };
        bool c_unc = false;
        for (int pass = 0; pass < 2; ++pass) {
            const Vec2* tri = (pass == 0) ? a2 : b2;
            const Vec2* other = (pass == 0) ? b2 : a2;
            const Orient2dResult area = orient2d_stage_b(tri[0], tri[1], tri[2]);
            if (!area.decided) {
                c_unc = true;
                continue;
            }
            if (area.sgn == 0) {
                return false;
            }
            for (int i = 0; i < 3; ++i) {
                const Vec2& p = tri[i];
                const Vec2& q = tri[(i + 1) % 3];
                bool any_in = false;
                bool all_out = true;
                for (int j = 0; j < 3; ++j) {
                    const Vec2& w = other[j];
                    if (pt2_eq(w, p) || pt2_eq(w, q)) {
                        continue;
                    }
                    const Orient2dResult sw = orient2d_stage_b(p, q, w);
                    if (!sw.decided) {
                        all_out = false;
                        continue;
                    }
                    const int ps = static_cast<int>(sw.sgn) * static_cast<int>(area.sgn);
                    if (ps > 0) {
                        any_in = true;
                        all_out = false;
                    }
                }
                if (all_out) {
                    return false;
                }
                if (!any_in) {
                    c_unc = true;
                }
            }
        }
        if (!c_unc) {
            return true;
        }
    }

    // Stage D exact rational 2D overlap fallback (matches _exact_coplanar_overlap_pair)
    return exact_coplanar_overlap_pair(a, b);
}

// ---------------------------------------------------------------------------
// Exact triangle-triangle predicate (Stage A -> Stage B/C -> Stage D)
// ---------------------------------------------------------------------------
inline void tri_tri_exact(const TriData& a, const TriData& b, bool aabb_overlap_zero, bool& out_hit, bool& out_cop) {
    out_hit = false;
    out_cop = false;
    if (a.n_state == 2 || b.n_state == 2) {
        return;
    }

    bool n1_unc = (a.n_state != 1);
    bool n2_unc = (b.n_state != 1);
    bool normal_unc = n1_unc || n2_unc;

    const double um1 = a.e1m;
    const double vm1 = a.e2m;
    const double um2 = b.e1m;
    const double vm2 = b.e2m;

    double o2[3], ob2[3], o1[3], ob1[3];
    bool eq2[3], eq1[3], unc2[3], unc1[3];
    int8_t s2[3], s1[3];
    int eq2_sum = 0, eq1_sum = 0;

    for (int k = 0; k < 3; ++k) {
        eq2[k] = pt3_eq(b.v[k], a.v[0]) || pt3_eq(b.v[k], a.v[1]) || pt3_eq(b.v[k], a.v[2]);
        eq2_sum += eq2[k] ? 1 : 0;
        const double wx = b.v[k][0] - a.v[0][0];
        const double wy = b.v[k][1] - a.v[0][1];
        const double wz = b.v[k][2] - a.v[0][2];
        const double wm = abs_max3(wx, wy, wz);
        ob2[k] = 64.0 * kEps * (um1 * vm1) * wm + 16.0 * kTiny * std::max(wm, 1.0);
        if (eq2[k]) {
            o2[k] = 0.0;
            unc2[k] = false;
            s2[k] = 0;
        } else {
            o2[k] = a.nx * wx + a.ny * wy + a.nz * wz;
            unc2[k] = n1_unc || !std::isfinite(o2[k]) || !std::isfinite(ob2[k]) || !(std::abs(o2[k]) > ob2[k]);
            s2[k] = unc2[k] ? 0 : static_cast<int8_t>(o2[k] > ob2[k] ? 1 : -1);
        }
    }

    for (int k = 0; k < 3; ++k) {
        eq1[k] = pt3_eq(a.v[k], b.v[0]) || pt3_eq(a.v[k], b.v[1]) || pt3_eq(a.v[k], b.v[2]);
        eq1_sum += eq1[k] ? 1 : 0;
        const double wx = a.v[k][0] - b.v[0][0];
        const double wy = a.v[k][1] - b.v[0][1];
        const double wz = a.v[k][2] - b.v[0][2];
        const double wm = abs_max3(wx, wy, wz);
        ob1[k] = 64.0 * kEps * (um2 * vm2) * wm + 16.0 * kTiny * std::max(wm, 1.0);
        if (eq1[k]) {
            o1[k] = 0.0;
            unc1[k] = false;
            s1[k] = 0;
        } else {
            o1[k] = b.nx * wx + b.ny * wy + b.nz * wz;
            unc1[k] = n2_unc || !std::isfinite(o1[k]) || !std::isfinite(ob1[k]) || !(std::abs(o1[k]) > ob1[k]);
            s1[k] = unc1[k] ? 0 : static_cast<int8_t>(o1[k] > ob1[k] ? 1 : -1);
        }
    }

    const bool same_axis = all_same_coord_axis(a, b);
    if (!normal_unc && (same_axis || eq2_sum == 3 || eq1_sum == 3)) {
        out_cop = true;
        return;
    }

    const bool cert2 = !unc2[0] && !unc2[1] && !unc2[2];
    const bool cert1 = !unc1[0] && !unc1[1] && !unc1[2];
    const bool sep2 = (s2[0] > 0 && s2[1] > 0 && s2[2] > 0) || (s2[0] < 0 && s2[1] < 0 && s2[2] < 0);
    const bool sep1 = (s1[0] > 0 && s1[1] > 0 && s1[2] > 0) || (s1[0] < 0 && s1[1] < 0 && s1[2] < 0);
    const bool one2 = cert2 &&
                      ((s2[0] >= 0 && s2[1] >= 0 && s2[2] >= 0) || (s2[0] <= 0 && s2[1] <= 0 && s2[2] <= 0)) &&
                      ((s2[0] == 0) + (s2[1] == 0) + (s2[2] == 0) == 1);
    const bool one1 = cert1 &&
                      ((s1[0] >= 0 && s1[1] >= 0 && s1[2] >= 0) || (s1[0] <= 0 && s1[1] <= 0 && s1[2] <= 0)) &&
                      ((s1[0] == 0) + (s1[1] == 0) + (s1[2] == 0) == 1);
    if (!normal_unc && (sep2 || sep1 || one2 || one1)) {
        return;
    }

    const bool stage_a_cand = !normal_unc && cert2 && cert1;
    bool stage_b_cand = false;

    if (!stage_a_cand) {
        if (n1_unc) {
            const ExactVerdict v1 = cross_nonzero_stage_bc(a.v[0], a.v[1], a.v[2]);
            if (v1.decided) {
                if (!v1.nonzero) return;
                n1_unc = false;
            }
        }
        if (n2_unc) {
            const ExactVerdict v2 = cross_nonzero_stage_bc(b.v[0], b.v[1], b.v[2]);
            if (v2.decided) {
                if (!v2.nonzero) return;
                n2_unc = false;
            }
        }
        if (n1_unc || n2_unc) {
            exact_tri_tri_pair(a, b, out_hit, out_cop);
            return;
        }
        if (same_axis || eq2_sum == 3 || eq1_sum == 3) {
            out_cop = true;
            return;
        }

        for (int k = 0; k < 3; ++k) {
            if (unc2[k]) {
                const Orient3dResult r = orient3d_stage_b(a.v[0], a.v[1], a.v[2], b.v[k], /*stage_c=*/true);
                if (r.decided) {
                    s2[k] = r.sgn;
                    unc2[k] = false;
                }
            }
        }
        const bool c2 = !unc2[0] && !unc2[1] && !unc2[2];
        if ((s2[0] > 0 && s2[1] > 0 && s2[2] > 0) || (s2[0] < 0 && s2[1] < 0 && s2[2] < 0)) {
            return;
        }
        if (c2 && s2[0] == 0 && s2[1] == 0 && s2[2] == 0) {
            out_cop = true;
            return;
        }

        for (int k = 0; k < 3; ++k) {
            if (unc1[k]) {
                const Orient3dResult r = orient3d_stage_b(b.v[0], b.v[1], b.v[2], a.v[k], /*stage_c=*/true);
                if (r.decided) {
                    s1[k] = r.sgn;
                    unc1[k] = false;
                }
            }
        }
        const bool c1 = !unc1[0] && !unc1[1] && !unc1[2];
        if ((s1[0] > 0 && s1[1] > 0 && s1[2] > 0) || (s1[0] < 0 && s1[1] < 0 && s1[2] < 0)) {
            return;
        }
        if (c1 && s1[0] == 0 && s1[1] == 0 && s1[2] == 0) {
            out_cop = true;
            return;
        }

        const bool one2_b = c2 &&
                            ((s2[0] >= 0 && s2[1] >= 0 && s2[2] >= 0) || (s2[0] <= 0 && s2[1] <= 0 && s2[2] <= 0)) &&
                            ((s2[0] == 0) + (s2[1] == 0) + (s2[2] == 0) == 1);
        const bool one1_b = c1 &&
                            ((s1[0] >= 0 && s1[1] >= 0 && s1[2] >= 0) || (s1[0] <= 0 && s1[1] <= 0 && s1[2] <= 0)) &&
                            ((s1[0] == 0) + (s1[1] == 0) + (s1[2] == 0) == 1);
        if (one2_b || one1_b) {
            return;
        }
        if (!c1 || !c2) {
            exact_tri_tri_pair(a, b, out_hit, out_cop);
            return;
        }
        stage_b_cand = true;
    }

    // Only pairs certified non-degenerate and non-coplanar enter AABB pruning.
    if (!aabb_overlap_zero) {
        return;
    }

    // Exact shared-edge theorem (matching ivn/mesh_selfint.py A-7).
    const int nz_s2 = (s2[0] != 0) + (s2[1] != 0) + (s2[2] != 0);
    const int nz_s1 = (s1[0] != 0) + (s1[1] != 0) + (s1[2] != 0);
    if (eq2_sum == 2 && eq1_sum == 2 && nz_s2 == 1 && nz_s1 == 1) {
        out_hit = true;
        return;
    }

    if (!stage_b_cand) {
        const double Dx = a.ny * b.nz - a.nz * b.ny;
        const double Dy = a.nz * b.nx - a.nx * b.nz;
        const double Dz = a.nx * b.ny - a.ny * b.nx;
        const double aD[3] = {std::abs(Dx), std::abs(Dy), std::abs(Dz)};
        int ax = 0;
        if (aD[1] > aD[ax]) ax = 1;
        if (aD[2] > aD[ax]) ax = 2;
        const double d_max = aD[ax];
        const double d_bnd = 128.0 * kEps * (um1 * vm1) * (um2 * vm2) + 16.0 * kTiny;
        if (std::isfinite(d_max) && std::isfinite(d_bnd) && d_max > d_bnd) {
            const IntervalBounds ib1 = compute_interval_bounds(a.v, o1, ob1, s1, ax);
            const IntervalBounds ib2 = compute_interval_bounds(b.v, o2, ob2, s2, ax);
            if (ib1.finite_ok && ib2.finite_ok) {
                if (std::max(ib1.lo_max, ib2.lo_max) < std::min(ib1.hi_min, ib2.hi_min)) {
                    out_hit = true;
                    return;
                }
                if (std::max(ib1.lo_min, ib2.lo_min) >= std::min(ib1.hi_max, ib2.hi_max)) {
                    return;
                }
            }
        }
    }

    // Stage B double-double interval refinement
    const CrossDdResult n1d = cross_dd(a.v[0], a.v[1], a.v[2]);
    const CrossDdResult n2d = cross_dd(b.v[0], b.v[1], b.v[2]);
    if (n1d.gate && n2d.gate) {
        const double Ddx = n1d.n[1].hi * n2d.n[2].hi - n1d.n[2].hi * n2d.n[1].hi;
        const double Ddy = n1d.n[2].hi * n2d.n[0].hi - n1d.n[0].hi * n2d.n[2].hi;
        const double Ddz = n1d.n[0].hi * n2d.n[1].hi - n1d.n[1].hi * n2d.n[0].hi;
        const double aDd[3] = {std::abs(Ddx), std::abs(Ddy), std::abs(Ddz)};
        int ax_dd = 0;
        if (aDd[1] > aDd[ax_dd]) ax_dd = 1;
        if (aDd[2] > aDd[ax_dd]) ax_dd = 2;
        const double n1m = abs_max3(n1d.n[0].hi, n1d.n[1].hi, n1d.n[2].hi);
        const double n2m = abs_max3(n2d.n[0].hi, n2d.n[1].hi, n2d.n[2].hi);
        const double dn1 = abs_max3(n1d.n[0].lo, n1d.n[1].lo, n1d.n[2].lo) + n1d.err;
        const double dn2 = abs_max3(n2d.n[0].lo, n2d.n[1].lo, n2d.n[2].lo) + n2d.err;
        const double d_bnd_dd = 8.0 * kEps * n1m * n2m + 2.0 * (n1m * dn2 + n2m * dn1 + dn1 * dn2) + 16.0 * kTiny;
        if (std::isfinite(aDd[ax_dd]) && std::isfinite(d_bnd_dd) && aDd[ax_dd] > d_bnd_dd) {
            double o1h[3] = {0.0, 0.0, 0.0}, ob1d[3] = {0.0, 0.0, 0.0};
            double o2h[3] = {0.0, 0.0, 0.0}, ob2d[3] = {0.0, 0.0, 0.0};
            bool all_ok = true;
            for (int k = 0; k < 3 && all_ok; ++k) {
                if (s1[k] != 0) {
                    const Orient3dResult r = orient3d_stage_b(b.v[0], b.v[1], b.v[2], a.v[k], /*stage_c=*/false);
                    const double obv = std::abs(r.det_l) + r.err_b;
                    if (!r.decided || r.sgn != s1[k] || !std::isfinite(obv) || !(std::abs(r.det_h) > obv)) {
                        all_ok = false;
                    } else {
                        o1h[k] = r.det_h;
                        ob1d[k] = obv;
                    }
                }
                if (all_ok && s2[k] != 0) {
                    const Orient3dResult r = orient3d_stage_b(a.v[0], a.v[1], a.v[2], b.v[k], /*stage_c=*/false);
                    const double obv = std::abs(r.det_l) + r.err_b;
                    if (!r.decided || r.sgn != s2[k] || !std::isfinite(obv) || !(std::abs(r.det_h) > obv)) {
                        all_ok = false;
                    } else {
                        o2h[k] = r.det_h;
                        ob2d[k] = obv;
                    }
                }
            }
            if (all_ok) {
                const IntervalBounds ib1 = compute_interval_bounds(a.v, o1h, ob1d, s1, ax_dd);
                const IntervalBounds ib2 = compute_interval_bounds(b.v, o2h, ob2d, s2, ax_dd);
                if (ib1.finite_ok && ib2.finite_ok) {
                    if (std::max(ib1.lo_max, ib2.lo_max) < std::min(ib1.hi_min, ib2.hi_min)) {
                        out_hit = true;
                        return;
                    }
                    if (std::max(ib1.lo_min, ib2.lo_min) >= std::min(ib1.hi_max, ib2.hi_max)) {
                        return;
                    }
                }
            }
        }
    }

    // Stage D exact dyadic rational interval overlap
    exact_tri_tri_pair(a, b, out_hit, out_cop);
}

// ---------------------------------------------------------------------------
// Pair evaluation (exact parity with ivn/mesh_selfint.py::self_intersections)
// ---------------------------------------------------------------------------
inline PairVerdict eval_pair(const TriData& a_in, const TriData& b_in, bool aabb_overlap_zero, bool check_patch) {
    // Canonicalize to ascending face_id order to match ivn/mesh_selfint.py::self_intersections,
    // which evaluates (i, j) with i < j and projects near-coplanar pairs using argmax(|n(a)|).
    const bool swap_ab = a_in.face_id > b_in.face_id;
    const TriData& a = swap_ab ? b_in : a_in;
    const TriData& b = swap_ab ? a_in : b_in;

    if (a.n_state == 2 || b.n_state == 2) {
        return PairVerdict{false, false, 0};
    }

    bool shared_a[3] = {false, false, false};
    bool shared_b[3] = {false, false, false};
    int shared = 0;
    for (int p = 0; p < 3; ++p) {
        for (int q = 0; q < 3; ++q) {
            if (a.vid[p] == b.vid[q]) {
                shared_a[p] = true;
                shared_b[q] = true;
                ++shared;
            }
        }
    }

    if (!check_patch) {
        if (shared > 0) {
            return PairVerdict{false, false, 0};
        }
        bool h = false, c = false;
        tri_tri_exact(a, b, aabb_overlap_zero, h, c);
        return PairVerdict{h, c, h ? kKindProper : 0};
    }

    // check_patch == true
    const double ulp = pair_ulp(a, b);
    if (!aabb_overlap_zero) {
        // Disjoint unpadded AABBs cannot yield proper transverse or exact-coplanar overlap,
        // but near-coplanar pairs inside eps-padded AABBs (e.g. 1..4 ulp separated double
        // sheets) must still be tested for positive-area 2D overlap to match mesh_selfint.py.
        if (a.n_state == 1) {
            for (int k = 0; k < 3; ++k) {
                if (shared_b[k]) continue;
                bool orient_nz = false;
                if (tip_near_plane_stage_a_reject(a, b.v[k], ulp, orient_nz)) {
                    return PairVerdict{false, false, 0};
                }
            }
        }
        const bool cop = is_exact_coplanar_only(a, b, shared);
        if (cop) {
            return PairVerdict{false, true, 0};
        }
        if (shared < 3 && near_coplanar_shared(a, b, shared_a, shared_b, ulp)) {
            const bool ov = coplanar_overlap(a, b, /*exact_coplanar_rows=*/false);
            return PairVerdict{ov, false, ov ? kKindNearCoplanarOverlap : 0};
        }
        return PairVerdict{false, false, 0};
    }

    if (shared == 3) {
        // Duplicate face indices: coplanar overlap iff genuinely non-degenerate.
        const bool cop = is_exact_coplanar_only(a, b, 3);
        if (!cop) {
            return PairVerdict{false, false, 0};
        }
        const bool ov = coplanar_overlap(a, b, /*exact_coplanar_rows=*/true);
        return PairVerdict{ov, true, ov ? kKindCoplanarOverlap : 0};
    }

    // Fast exact rejection on real manifold meshes (shared == 2, 1, or 0)
    if (shared == 2) {
        // Transverse hits are suppressed (h &= shared < 2). Only coplanar or near-coplanar overlap matters.
        if (a.n_state == 1) {
            int tip_idx = -1;
            for (int k = 0; k < 3; ++k) {
                if (!shared_b[k]) {
                    tip_idx = k;
                    break;
                }
            }
            if (tip_idx >= 0) {
                bool dummy_nz = false;
                if (tip_near_plane_stage_a_reject(a, b.v[tip_idx], ulp, dummy_nz)) {
                    return PairVerdict{false, false, 0};
                }
            }
        }
        if (is_exact_coplanar_only(a, b, 2)) {
            const bool ov = coplanar_overlap(a, b, /*exact_coplanar_rows=*/true);
            return PairVerdict{ov, true, ov ? kKindCoplanarOverlap : 0};
        }
        if (near_coplanar_shared(a, b, shared_a, shared_b, ulp)) {
            const bool ov = coplanar_overlap(a, b, /*exact_coplanar_rows=*/false);
            return PairVerdict{ov, false, ov ? kKindNearCoplanarOverlap : 0};
        }
        return PairVerdict{false, false, 0};
    }

    // Fast exact rejection for shared == 0 or shared == 1 when all unshared tips of b lie
    // strictly on the same side of a's plane AND at least one tip fails Stage-A near-coplanar.
    if (a.n_state == 1) {
        bool all_pos = true;
        bool all_neg = true;
        bool any_unshared = false;
        bool any_far = false;
        for (int k = 0; k < 3; ++k) {
            if (shared_b[k]) continue;
            any_unshared = true;
            const double rx = b.v[k][0] - a.v[0][0];
            const double ry = b.v[k][1] - a.v[0][1];
            const double rz = b.v[k][2] - a.v[0][2];
            const double o = a.nx * rx + a.ny * ry + a.nz * rz;
            const double wm = abs_max3(rx, ry, rz);
            const double ob = 64.0 * kEps * (a.e1m * a.e2m) * wm + 16.0 * kTiny * std::max(wm, 1.0);
            if (!std::isfinite(o) || !std::isfinite(ob)) {
                all_pos = false;
                all_neg = false;
                break;
            }
            if (o > ob) {
                all_neg = false;
            } else if (o < -ob) {
                all_pos = false;
            } else {
                all_pos = false;
                all_neg = false;
                break;
            }
            if (!any_far) {
                bool dummy_nz = false;
                if (tip_near_plane_stage_a_reject(a, b.v[k], ulp, dummy_nz)) {
                    any_far = true;
                }
            }
        }
        if (any_unshared && (all_pos || all_neg) && any_far) {
            return PairVerdict{false, false, 0};
        }
    }

    bool h = false, c = false;
    tri_tri_exact(a, b, /*aabb_overlap_zero=*/true, h, c);
    if (c) {
        const bool ov = coplanar_overlap(a, b, /*exact_coplanar_rows=*/true);
        return PairVerdict{ov, true, ov ? kKindCoplanarOverlap : 0};
    }
    if (h) {
        return PairVerdict{true, false, kKindProper};
    }
    if (near_coplanar_shared(a, b, shared_a, shared_b, ulp)) {
        const bool ov = coplanar_overlap(a, b, /*exact_coplanar_rows=*/false);
        return PairVerdict{ov, false, ov ? kKindNearCoplanarOverlap : 0};
    }
    return PairVerdict{false, false, 0};
}

// ---------------------------------------------------------------------------
// Balanced strict-median AABB-BVH builder
// ---------------------------------------------------------------------------
void build_bvh(
    const double* vertices,
    const int64_t* faces,
    uint32_t n_faces,
    std::vector<BvhNode>& nodes,
    std::vector<TriBox>& tri_boxes,
    std::vector<TriData>& tris
) {
    struct FaceBox {
        double min_x, min_y, min_z;
        double max_x, max_y, max_z;
        double cx, cy, cz;
    };

    std::vector<FaceBox> boxes(n_faces);
    std::vector<uint32_t> order(n_faces);
    for (uint32_t i = 0; i < n_faces; ++i) {
        const size_t fi = static_cast<size_t>(i) * 3;
        const size_t f0 = static_cast<size_t>(faces[fi + 0]) * 3;
        const size_t f1 = static_cast<size_t>(faces[fi + 1]) * 3;
        const size_t f2 = static_cast<size_t>(faces[fi + 2]) * 3;

        const double ax = vertices[f0 + 0], ay = vertices[f0 + 1], az = vertices[f0 + 2];
        const double bx = vertices[f1 + 0], by = vertices[f1 + 1], bz = vertices[f1 + 2];
        const double cx = vertices[f2 + 0], cy = vertices[f2 + 1], cz = vertices[f2 + 2];

        FaceBox b;
        b.min_x = min3(ax, bx, cx);
        b.min_y = min3(ay, by, cy);
        b.min_z = min3(az, bz, cz);
        b.max_x = max3(ax, bx, cx);
        b.max_y = max3(ay, by, cy);
        b.max_z = max3(az, bz, cz);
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
        double min_x = first_box.min_x, min_y = first_box.min_y, min_z = first_box.min_z;
        double max_x = first_box.max_x, max_y = first_box.max_y, max_z = first_box.max_z;
        double cmin_x = first_box.cx, cmin_y = first_box.cy, cmin_z = first_box.cz;
        double cmax_x = first_box.cx, cmax_y = first_box.cy, cmax_z = first_box.cz;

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
        auto cmp = [&boxes, axis](uint32_t lhs, uint32_t rhs) noexcept -> bool {
            const FaceBox& bl = boxes[lhs];
            const FaceBox& br = boxes[rhs];
            const double cl = (axis == 0) ? bl.cx : ((axis == 1) ? bl.cy : bl.cz);
            const double cr = (axis == 0) ? br.cx : ((axis == 1) ? br.cy : br.cz);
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

    tri_boxes.resize(n_faces);
    tris.resize(n_faces);
    for (uint32_t k = 0; k < n_faces; ++k) {
        const uint32_t fi = order[k];
        const FaceBox& fb = boxes[fi];
        tri_boxes[k] = TriBox{fb.min_x, fb.min_y, fb.min_z, fb.max_x, fb.max_y, fb.max_z};

        const size_t fbase = static_cast<size_t>(fi) * 3;
        const int64_t v0 = faces[fbase + 0];
        const int64_t v1 = faces[fbase + 1];
        const int64_t v2 = faces[fbase + 2];
        const size_t o0 = static_cast<size_t>(v0) * 3;
        const size_t o1 = static_cast<size_t>(v1) * 3;
        const size_t o2 = static_cast<size_t>(v2) * 3;

        TriData td{};
        td.v[0][0] = vertices[o0 + 0]; td.v[0][1] = vertices[o0 + 1]; td.v[0][2] = vertices[o0 + 2];
        td.v[1][0] = vertices[o1 + 0]; td.v[1][1] = vertices[o1 + 1]; td.v[1][2] = vertices[o1 + 2];
        td.v[2][0] = vertices[o2 + 0]; td.v[2][1] = vertices[o2 + 1]; td.v[2][2] = vertices[o2 + 2];
        td.vid[0] = v0;
        td.vid[1] = v1;
        td.vid[2] = v2;
        td.face_id = fi;

        const double e1x = td.v[1][0] - td.v[0][0];
        const double e1y = td.v[1][1] - td.v[0][1];
        const double e1z = td.v[1][2] - td.v[0][2];
        const double e2x = td.v[2][0] - td.v[0][0];
        const double e2y = td.v[2][1] - td.v[0][1];
        const double e2z = td.v[2][2] - td.v[0][2];
        td.e1m = abs_max3(e1x, e1y, e1z);
        td.e2m = abs_max3(e2x, e2y, e2z);
        td.nx = e1y * e2z - e1z * e2y;
        td.ny = e1z * e2x - e1x * e2z;
        td.nz = e1x * e2y - e1y * e2x;
        td.n_bnd = 16.0 * kEps * td.e1m * td.e2m + 16.0 * kTiny;
        td.n_l1 = std::abs(td.nx) + std::abs(td.ny) + std::abs(td.nz);
        td.max_abs = max3(
            abs_max3(td.v[0][0], td.v[0][1], td.v[0][2]),
            abs_max3(td.v[1][0], td.v[1][1], td.v[1][2]),
            abs_max3(td.v[2][0], td.v[2][1], td.v[2][2])
        );
        const double n_max = abs_max3(td.nx, td.ny, td.nz);
        if (is_zero_d(td.e1m) || is_zero_d(td.e2m)) {
            td.n_state = 2;
        } else if (std::isfinite(td.nx) && std::isfinite(td.ny) && std::isfinite(td.nz) &&
                   std::isfinite(td.n_bnd) && std::isfinite(td.n_l1) &&
                   n_max > td.n_bnd && td.n_l1 > 3.0 * td.n_bnd) {
            td.n_state = 1;
        } else {
            td.n_state = 0;
        }
        tris[k] = td;
    }
}

// ---------------------------------------------------------------------------
// Deterministic dual-tree BVH traversal
// ---------------------------------------------------------------------------
inline void record_witness(std::vector<Witness>& vec, size_t max_witnesses, int64_t fi, int64_t fj, int32_t kind) {
    if (max_witnesses == 0) {
        return;
    }
    const int64_t lo = (fi < fj) ? fi : fj;
    const int64_t hi = (fi < fj) ? fj : fi;
    vec.push_back(Witness{lo, hi, kind, 0});
    const size_t trim_at = (max_witnesses <= (std::numeric_limits<size_t>::max() / 2))
        ? std::max<size_t>(max_witnesses * 2, max_witnesses + 64)
        : max_witnesses;
    if (vec.size() >= trim_at && vec.size() > max_witnesses) {
        std::nth_element(
            vec.begin(),
            vec.begin() + static_cast<std::ptrdiff_t>(max_witnesses),
            vec.end(),
            witness_less
        );
        vec.resize(max_witnesses);
    }
}

template <bool HasQueryMask>
inline void test_leaf_self(
    const BvhNode& node,
    const TriBox* tri_boxes,
    const TriData* tris,
    const uint8_t* tri_is_q,
    double eps,
    bool check_patch,
    size_t max_witnesses,
    WorkerResult& out
) {
    const uint32_t end = node.first + node.count;
    for (uint32_t k1 = node.first; k1 < end; ++k1) {
        const TriBox& b1 = tri_boxes[k1];
        const TriData& t1 = tris[k1];
        for (uint32_t k2 = k1 + 1; k2 < end; ++k2) {
            if constexpr (HasQueryMask) {
                if (tri_is_q[k1] == 0U && tri_is_q[k2] == 0U) {
                    continue;
                }
            }
            const TriBox& b2 = tri_boxes[k2];
            if (!tribox_overlap_eps(b1, b2, eps)) {
                continue;
            }
            const bool ov0 = tribox_overlap_zero(b1, b2);
            const TriData& t2 = tris[k2];
            const PairVerdict v = eval_pair(t1, t2, ov0, check_patch);
            if (v.cop) {
                ++out.n_cop;
            }
            if (v.hit) {
                ++out.n_hits;
                record_witness(out.witnesses, max_witnesses,
                               static_cast<int64_t>(t1.face_id),
                               static_cast<int64_t>(t2.face_id),
                               v.kind);
            }
        }
    }
}

template <bool HasQueryMask>
inline void test_leaf_pair(
    const BvhNode& na,
    const BvhNode& nb,
    const TriBox* tri_boxes,
    const TriData* tris,
    const uint8_t* tri_is_q,
    double eps,
    bool check_patch,
    size_t max_witnesses,
    WorkerResult& out
) {
    const uint32_t end_a = na.first + na.count;
    const uint32_t end_b = nb.first + nb.count;
    for (uint32_t k1 = na.first; k1 < end_a; ++k1) {
        const TriBox& b1 = tri_boxes[k1];
        const TriData& t1 = tris[k1];
        for (uint32_t k2 = nb.first; k2 < end_b; ++k2) {
            if constexpr (HasQueryMask) {
                if (tri_is_q[k1] == 0U && tri_is_q[k2] == 0U) {
                    continue;
                }
            }
            const TriBox& b2 = tri_boxes[k2];
            if (!tribox_overlap_eps(b1, b2, eps)) {
                continue;
            }
            const bool ov0 = tribox_overlap_zero(b1, b2);
            const TriData& t2 = tris[k2];
            const PairVerdict v = eval_pair(t1, t2, ov0, check_patch);
            if (v.cop) {
                ++out.n_cop;
            }
            if (v.hit) {
                ++out.n_hits;
                record_witness(out.witnesses, max_witnesses,
                               static_cast<int64_t>(t1.face_id),
                               static_cast<int64_t>(t2.face_id),
                               v.kind);
            }
        }
    }
}

inline PairTask canonical_pair(uint32_t a, uint32_t b) noexcept {
    return (a <= b) ? PairTask{a, b} : PairTask{b, a};
}

// Expand root deterministically into independent PairTasks for balanced work-stealing.
template <bool HasQueryMask>
void build_frontier(
    const BvhNode* nodes,
    const uint8_t* node_has_q,
    double eps,
    size_t target_min,
    std::vector<PairTask>& frontier
) {
    frontier.clear();
    if constexpr (HasQueryMask) {
        if (node_has_q[0] == 0U) {
            return;
        }
    }
    frontier.push_back(PairTask{0, 0});

    size_t cursor = 0;
    while (frontier.size() < target_min && cursor < frontier.size()) {
        const PairTask task = frontier[cursor];
        const BvhNode& na = nodes[task.a];
        const BvhNode& nb = nodes[task.b];

        if (task.a == task.b) {
            if (na.count > 0) {
                ++cursor;
                continue;
            }
            const uint32_t L = na.first;
            const uint32_t R = L + 1;
            PairTask kids[3];
            int n_kids = 0;
            if (!HasQueryMask || node_has_q[L] != 0U) {
                kids[n_kids++] = PairTask{L, L};
            }
            if (!HasQueryMask || node_has_q[R] != 0U) {
                kids[n_kids++] = PairTask{R, R};
            }
            if ((!HasQueryMask || (node_has_q[L] | node_has_q[R]) != 0U) &&
                aabb_overlap_eps(nodes[L], nodes[R], eps)) {
                kids[n_kids++] = PairTask{L, R};
            }
            if (n_kids == 0) {
                frontier[cursor] = frontier.back();
                frontier.pop_back();
            } else {
                frontier[cursor] = kids[0];
                for (int i = 1; i < n_kids; ++i) {
                    frontier.push_back(kids[i]);
                }
            }
            continue;
        }

        if (na.count > 0 && nb.count > 0) {
            ++cursor;
            continue;
        }
        bool split_a = false;
        if (na.count > 0) {
            split_a = false;
        } else if (nb.count > 0) {
            split_a = true;
        } else {
            const double area_a = node_surface_area_proxy(na);
            const double area_b = node_surface_area_proxy(nb);
            split_a = (area_a >= area_b);
        }

        if (split_a) {
            const uint32_t L = na.first;
            const uint32_t R = L + 1;
            const bool ovL = (!HasQueryMask || (node_has_q[L] | node_has_q[task.b]) != 0U) &&
                             aabb_overlap_eps(nodes[L], nb, eps);
            const bool ovR = (!HasQueryMask || (node_has_q[R] | node_has_q[task.b]) != 0U) &&
                             aabb_overlap_eps(nodes[R], nb, eps);
            if (ovL && ovR) {
                frontier[cursor] = canonical_pair(L, task.b);
                frontier.push_back(canonical_pair(R, task.b));
            } else if (ovL) {
                frontier[cursor] = canonical_pair(L, task.b);
            } else if (ovR) {
                frontier[cursor] = canonical_pair(R, task.b);
            } else {
                frontier[cursor] = frontier.back();
                frontier.pop_back();
            }
        } else {
            const uint32_t L = nb.first;
            const uint32_t R = L + 1;
            const bool ovL = (!HasQueryMask || (node_has_q[task.a] | node_has_q[L]) != 0U) &&
                             aabb_overlap_eps(na, nodes[L], eps);
            const bool ovR = (!HasQueryMask || (node_has_q[task.a] | node_has_q[R]) != 0U) &&
                             aabb_overlap_eps(na, nodes[R], eps);
            if (ovL && ovR) {
                frontier[cursor] = canonical_pair(task.a, L);
                frontier.push_back(canonical_pair(task.a, R));
            } else if (ovL) {
                frontier[cursor] = canonical_pair(task.a, L);
            } else if (ovR) {
                frontier[cursor] = canonical_pair(task.a, R);
            } else {
                frontier[cursor] = frontier.back();
                frontier.pop_back();
            }
        }
    }
}

template <bool HasQueryMask>
void traverse_task(
    PairTask root_task,
    const BvhNode* nodes,
    const TriBox* tri_boxes,
    const TriData* tris,
    const uint8_t* node_has_q,
    const uint8_t* tri_is_q,
    double eps,
    bool check_patch,
    size_t max_witnesses,
    WorkerResult& out
) {
    PairTask stack[kMaxStackDepth];
    int sp = 0;
    stack[sp++] = root_task;

    while (sp > 0) {
        const PairTask task = stack[--sp];
        const BvhNode& na = nodes[task.a];
        const BvhNode& nb = nodes[task.b];

        if (task.a == task.b) {
            if constexpr (HasQueryMask) {
                if (node_has_q[task.a] == 0U) {
                    continue;
                }
            }
            if (na.count > 0) {
                test_leaf_self<HasQueryMask>(na, tri_boxes, tris, tri_is_q, eps, check_patch, max_witnesses, out);
                continue;
            }
            if (sp + 3 > kMaxStackDepth) {
                out.rc = 7;
                return;
            }
            const uint32_t L = na.first;
            const uint32_t R = L + 1;
            if ((!HasQueryMask || (node_has_q[L] | node_has_q[R]) != 0U) &&
                aabb_overlap_eps(nodes[L], nodes[R], eps)) {
                stack[sp++] = PairTask{L, R};
            }
            if (!HasQueryMask || node_has_q[L] != 0U) {
                stack[sp++] = PairTask{L, L};
            }
            if (!HasQueryMask || node_has_q[R] != 0U) {
                stack[sp++] = PairTask{R, R};
            }
            continue;
        }

        if constexpr (HasQueryMask) {
            if ((node_has_q[task.a] | node_has_q[task.b]) == 0U) {
                continue;
            }
        }
        if (!aabb_overlap_eps(na, nb, eps)) {
            continue;
        }

        if (na.count > 0 && nb.count > 0) {
            test_leaf_pair<HasQueryMask>(na, nb, tri_boxes, tris, tri_is_q, eps, check_patch, max_witnesses, out);
            continue;
        }

        if (sp + 2 > kMaxStackDepth) {
            out.rc = 7;
            return;
        }

        bool split_a = false;
        if (na.count > 0) {
            split_a = false;
        } else if (nb.count > 0) {
            split_a = true;
        } else {
            split_a = (node_surface_area_proxy(na) >= node_surface_area_proxy(nb));
        }

        if (split_a) {
            const uint32_t L = na.first;
            const uint32_t R = L + 1;
            if ((!HasQueryMask || (node_has_q[L] | node_has_q[task.b]) != 0U) &&
                aabb_overlap_eps(nodes[L], nb, eps)) {
                stack[sp++] = canonical_pair(L, task.b);
            }
            if ((!HasQueryMask || (node_has_q[R] | node_has_q[task.b]) != 0U) &&
                aabb_overlap_eps(nodes[R], nb, eps)) {
                stack[sp++] = canonical_pair(R, task.b);
            }
        } else {
            const uint32_t L = nb.first;
            const uint32_t R = L + 1;
            if ((!HasQueryMask || (node_has_q[task.a] | node_has_q[L]) != 0U) &&
                aabb_overlap_eps(na, nodes[L], eps)) {
                stack[sp++] = canonical_pair(task.a, L);
            }
            if ((!HasQueryMask || (node_has_q[task.a] | node_has_q[R]) != 0U) &&
                aabb_overlap_eps(na, nodes[R], eps)) {
                stack[sp++] = canonical_pair(task.a, R);
            }
        }
    }
}

template <bool HasQueryMask>
void worker_run(
    const PairTask* tasks,
    size_t n_tasks,
    std::atomic<size_t>* next_task,
    const BvhNode* nodes,
    const TriBox* tri_boxes,
    const TriData* tris,
    const uint8_t* node_has_q,
    const uint8_t* tri_is_q,
    double eps,
    bool check_patch,
    size_t max_witnesses,
    WorkerResult* out
) noexcept {
    try {
        for (;;) {
            const size_t idx = next_task->fetch_add(1, std::memory_order_relaxed);
            if (idx >= n_tasks || out->rc != 0) {
                break;
            }
            traverse_task<HasQueryMask>(
                tasks[idx], nodes, tri_boxes, tris, node_has_q, tri_is_q,
                eps, check_patch, max_witnesses, *out
            );
        }
    } catch (...) {
        out->rc = 7;
    }
}

void traverse_query_tri(
    uint32_t k1,
    const BvhNode* nodes,
    const TriBox* tri_boxes,
    const TriData* tris,
    const uint8_t* tri_is_q,
    double eps,
    bool check_patch,
    size_t max_witnesses,
    WorkerResult& out
) {
    const TriBox& b1 = tri_boxes[k1];
    if (!tribox_node_overlap_eps(b1, nodes[0], eps)) {
        return;
    }
    const TriData& t1 = tris[k1];
    uint32_t stack[kMaxStackDepth];
    int sp = 0;
    stack[sp++] = 0U;

    while (sp > 0) {
        const uint32_t ni = stack[--sp];
        const BvhNode& node = nodes[ni];
        if (node.count > 0) {
            const uint32_t end = node.first + node.count;
            for (uint32_t k2 = node.first; k2 < end; ++k2) {
                if (k2 == k1) {
                    continue;
                }
                if (tri_is_q[k2] != 0U && k2 < k1) {
                    continue;
                }
                const TriBox& b2 = tri_boxes[k2];
                if (!tribox_overlap_eps(b1, b2, eps)) {
                    continue;
                }
                const bool ov0 = tribox_overlap_zero(b1, b2);
                const PairVerdict v = eval_pair(t1, tris[k2], ov0, check_patch);
                if (v.cop) {
                    ++out.n_cop;
                }
                if (v.hit) {
                    ++out.n_hits;
                    record_witness(out.witnesses, max_witnesses,
                                   static_cast<int64_t>(t1.face_id),
                                   static_cast<int64_t>(tris[k2].face_id),
                                   v.kind);
                }
            }
            continue;
        }
        if (sp + 2 > kMaxStackDepth) {
            out.rc = 7;
            return;
        }
        const uint32_t L = node.first;
        const uint32_t R = L + 1U;
        if (tribox_node_overlap_eps(b1, nodes[R], eps)) {
            stack[sp++] = R;
        }
        if (tribox_node_overlap_eps(b1, nodes[L], eps)) {
            stack[sp++] = L;
        }
    }
}

void subset_worker_run(
    const uint32_t* q_bvh_indices,
    size_t n_q,
    size_t chunk_size,
    std::atomic<size_t>* next_idx,
    const BvhNode* nodes,
    const TriBox* tri_boxes,
    const TriData* tris,
    const uint8_t* tri_is_q,
    double eps,
    bool check_patch,
    size_t max_witnesses,
    WorkerResult* out
) noexcept {
    try {
        for (;;) {
            const size_t start = next_idx->fetch_add(chunk_size, std::memory_order_relaxed);
            if (start >= n_q || out->rc != 0) {
                break;
            }
            const size_t end = std::min(n_q, start + chunk_size);
            for (size_t i = start; i < end; ++i) {
                traverse_query_tri(
                    q_bvh_indices[i], nodes, tri_boxes, tris, tri_is_q,
                    eps, check_patch, max_witnesses, *out
                );
                if (out->rc != 0) {
                    return;
                }
            }
        }
    } catch (...) {
        out->rc = 7;
    }
}

constexpr int64_t kSubsetParallelMinQueries = 256;

inline int64_t resolve_eff_threads(int32_t n_threads, int64_t work_size, int64_t parallel_min) noexcept {
    const unsigned hw = std::thread::hardware_concurrency();
    const int64_t hw_threads = (hw > 0U) ? static_cast<int64_t>(hw) : 1;
    const int64_t max_threads = std::max<int64_t>(hw_threads, 256);

    int64_t eff_threads = n_threads;
    if (eff_threads == 0) {
        eff_threads = (work_size < parallel_min) ? 1 : hw_threads;
    }
    if (eff_threads > max_threads) {
        eff_threads = max_threads;
    }
    return eff_threads;
}

inline int32_t validate_common_inputs(
    const double* vertices,
    int64_t n_vertices,
    const int64_t* faces,
    int64_t n_faces,
    double eps,
    int32_t check_patch,
    int64_t max_witnesses,
    const int64_t* out_n_hits,
    const int64_t* out_n_coplanar,
    const int64_t* out_witness_pairs,
    const int32_t* out_witness_kinds,
    const int64_t* out_n_witnesses,
    int32_t n_threads
) noexcept {
    if (n_vertices <= 0 || n_faces < 0 || n_threads < 0 || max_witnesses < 0) {
        return 2;
    }
    if (check_patch != 0 && check_patch != 1) {
        return 2;
    }
    if (n_faces > kMaxFaces) {
        return 6;
    }
    if (vertices == nullptr || out_n_hits == nullptr || out_n_coplanar == nullptr || out_n_witnesses == nullptr) {
        return 1;
    }
    if (n_faces > 0 && faces == nullptr) {
        return 1;
    }
    if (max_witnesses > 0 && (out_witness_pairs == nullptr || out_witness_kinds == nullptr)) {
        return 1;
    }
    if (!std::isfinite(eps) || eps < 0.0) {
        return 3;
    }

    const size_t max_size_t = std::numeric_limits<size_t>::max();
    const uint64_t max_ptrdiff = static_cast<uint64_t>(std::numeric_limits<std::ptrdiff_t>::max());
    if (static_cast<uint64_t>(n_vertices) > max_size_t / 3ULL ||
        static_cast<uint64_t>(n_faces) > max_size_t / 3ULL ||
        static_cast<uint64_t>(max_witnesses) > max_size_t / 2ULL ||
        static_cast<uint64_t>(max_witnesses) > max_ptrdiff) {
        return 6;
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

template <bool HasQueryMask>
int32_t run_dual_tree(
    const std::vector<BvhNode>& nodes,
    const std::vector<TriBox>& tri_boxes,
    const std::vector<TriData>& tris,
    const uint8_t* node_has_q,
    const uint8_t* tri_is_q,
    double eps,
    bool cp,
    size_t max_w,
    int64_t eff_threads,
    int64_t& total_hits,
    int64_t& total_cop,
    std::vector<Witness>& merged
) {
    if (eff_threads <= 1) {
        WorkerResult res;
        traverse_task<HasQueryMask>(
            PairTask{0, 0},
            nodes.data(),
            tri_boxes.data(),
            tris.data(),
            node_has_q,
            tri_is_q,
            eps,
            cp,
            max_w,
            res
        );
        if (res.rc != 0) {
            return res.rc;
        }
        total_hits = res.n_hits;
        total_cop = res.n_cop;
        merged = std::move(res.witnesses);
        return 0;
    }

    const size_t target_min = std::max<size_t>(
        kTargetFrontierMin,
        static_cast<size_t>(eff_threads) * 16
    );
    std::vector<PairTask> frontier;
    build_frontier<HasQueryMask>(nodes.data(), node_has_q, eps, target_min, frontier);
    const size_t n_tasks = frontier.size();
    const size_t n_workers = std::min<size_t>(static_cast<size_t>(eff_threads), n_tasks);

    if (n_workers <= 1) {
        WorkerResult res;
        for (size_t i = 0; i < n_tasks; ++i) {
            traverse_task<HasQueryMask>(
                frontier[i],
                nodes.data(),
                tri_boxes.data(),
                tris.data(),
                node_has_q,
                tri_is_q,
                eps,
                cp,
                max_w,
                res
            );
            if (res.rc != 0) {
                return res.rc;
            }
        }
        total_hits = res.n_hits;
        total_cop = res.n_cop;
        merged = std::move(res.witnesses);
        return 0;
    }

    std::vector<WorkerResult> results(n_workers);
    std::atomic<size_t> next_task{0};
    {
        std::vector<std::thread> workers;
        ThreadJoinGuard join_guard{workers};
        workers.reserve(n_workers);
        for (size_t t = 0; t < n_workers; ++t) {
            workers.emplace_back(
                worker_run<HasQueryMask>,
                frontier.data(),
                n_tasks,
                &next_task,
                nodes.data(),
                tri_boxes.data(),
                tris.data(),
                node_has_q,
                tri_is_q,
                eps,
                cp,
                max_w,
                &results[t]
            );
        }
    }
    for (size_t t = 0; t < n_workers; ++t) {
        if (results[t].rc != 0) {
            return results[t].rc;
        }
        total_hits += results[t].n_hits;
        total_cop += results[t].n_cop;
        if (max_w > 0 && !results[t].witnesses.empty()) {
            merged.insert(
                merged.end(),
                results[t].witnesses.begin(),
                results[t].witnesses.end()
            );
        }
    }
    return 0;
}

inline void emit_results(
    int64_t total_hits,
    int64_t total_cop,
    std::vector<Witness>& merged,
    size_t max_w,
    int64_t* out_n_hits,
    int64_t* out_n_coplanar,
    int64_t* out_witness_pairs,
    int32_t* out_witness_kinds,
    int64_t* out_n_witnesses
) {
    const size_t n_emit = std::min<size_t>(merged.size(), max_w);
    if (n_emit > 0) {
        if (merged.size() > n_emit) {
            std::nth_element(
                merged.begin(),
                merged.begin() + static_cast<std::ptrdiff_t>(n_emit),
                merged.end(),
                witness_less
            );
            merged.resize(n_emit);
        }
        std::sort(merged.begin(), merged.end(), witness_less);
        for (size_t k = 0; k < n_emit; ++k) {
            out_witness_pairs[k * 2 + 0] = merged[k].i;
            out_witness_pairs[k * 2 + 1] = merged[k].j;
            out_witness_kinds[k] = merged[k].kind;
        }
    }

    *out_n_hits = total_hits;
    *out_n_coplanar = total_cop;
    *out_n_witnesses = static_cast<int64_t>(n_emit);
}

}  // namespace

extern "C" IVN_SELFINT_API int32_t ivn_selfint_detect(
    const double* vertices,
    int64_t n_vertices,
    const int64_t* faces,
    int64_t n_faces,
    double eps,
    int32_t check_patch,
    int64_t max_witnesses,
    int64_t* out_n_hits,
    int64_t* out_n_coplanar,
    int64_t* out_witness_pairs,
    int32_t* out_witness_kinds,
    int64_t* out_n_witnesses,
    int32_t n_threads
) {
    const int32_t vrc = validate_common_inputs(
        vertices, n_vertices, faces, n_faces, eps, check_patch, max_witnesses,
        out_n_hits, out_n_coplanar, out_witness_pairs, out_witness_kinds,
        out_n_witnesses, n_threads
    );
    if (vrc != 0) {
        return vrc;
    }

    if (n_faces <= 1) {
        *out_n_hits = 0;
        *out_n_coplanar = 0;
        *out_n_witnesses = 0;
        return 0;
    }

    try {
        std::vector<BvhNode> nodes;
        std::vector<TriBox> tri_boxes;
        std::vector<TriData> tris;
        build_bvh(vertices, faces, static_cast<uint32_t>(n_faces), nodes, tri_boxes, tris);

        const int64_t eff_threads = resolve_eff_threads(n_threads, n_faces, kParallelMinFaces);
        const bool cp = (check_patch != 0);
        const size_t max_w = static_cast<size_t>(max_witnesses);

        int64_t total_hits = 0;
        int64_t total_cop = 0;
        std::vector<Witness> merged;

        const int32_t rc = run_dual_tree<false>(
            nodes, tri_boxes, tris, nullptr, nullptr, eps, cp, max_w,
            eff_threads, total_hits, total_cop, merged
        );
        if (rc != 0) {
            return rc;
        }
        emit_results(
            total_hits, total_cop, merged, max_w,
            out_n_hits, out_n_coplanar, out_witness_pairs, out_witness_kinds, out_n_witnesses
        );
        return 0;
    } catch (...) {
        return 7;
    }
}

extern "C" IVN_SELFINT_API int32_t ivn_selfint_detect_subset(
    const double* vertices,
    int64_t n_vertices,
    const int64_t* faces,
    int64_t n_faces,
    const int32_t* query_face_indices,
    int64_t n_query,
    double eps,
    int32_t check_patch,
    int64_t max_witnesses,
    int64_t* out_n_hits,
    int64_t* out_n_coplanar,
    int64_t* out_witness_pairs,
    int32_t* out_witness_kinds,
    int64_t* out_n_witnesses,
    int32_t n_threads
) {
    if (n_query < 0) {
        return 2;
    }
    if (n_query > 0 && query_face_indices == nullptr) {
        return 1;
    }
    const int32_t vrc = validate_common_inputs(
        vertices, n_vertices, faces, n_faces, eps, check_patch, max_witnesses,
        out_n_hits, out_n_coplanar, out_witness_pairs, out_witness_kinds,
        out_n_witnesses, n_threads
    );
    if (vrc != 0) {
        return vrc;
    }
    const size_t max_size_t = std::numeric_limits<size_t>::max();
    const uint64_t max_ptrdiff = static_cast<uint64_t>(std::numeric_limits<std::ptrdiff_t>::max());
    if (static_cast<uint64_t>(n_query) > max_size_t / sizeof(int32_t) ||
        static_cast<uint64_t>(n_query) > max_ptrdiff) {
        return 6;
    }

    for (int64_t i = 0; i < n_query; ++i) {
        const int64_t qidx = static_cast<int64_t>(query_face_indices[i]);
        if (qidx < 0 || qidx >= n_faces) {
            return 5;
        }
    }

    if (n_faces <= 1 || n_query == 0) {
        *out_n_hits = 0;
        *out_n_coplanar = 0;
        *out_n_witnesses = 0;
        return 0;
    }

    try {
        std::vector<uint8_t> face_is_q(static_cast<size_t>(n_faces), 0U);
        size_t n_unique_q = 0;
        for (int64_t i = 0; i < n_query; ++i) {
            const size_t qf = static_cast<size_t>(query_face_indices[i]);
            if (face_is_q[qf] == 0U) {
                face_is_q[qf] = 1U;
                ++n_unique_q;
            }
        }

        std::vector<BvhNode> nodes;
        std::vector<TriBox> tri_boxes;
        std::vector<TriData> tris;
        build_bvh(vertices, faces, static_cast<uint32_t>(n_faces), nodes, tri_boxes, tris);

        const bool cp = (check_patch != 0);
        const size_t max_w = static_cast<size_t>(max_witnesses);

        int64_t total_hits = 0;
        int64_t total_cop = 0;
        std::vector<Witness> merged;

        if (n_unique_q == static_cast<size_t>(n_faces)) {
            const int64_t eff_threads = resolve_eff_threads(n_threads, n_faces, kParallelMinFaces);
            const int32_t rc = run_dual_tree<false>(
                nodes, tri_boxes, tris, nullptr, nullptr, eps, cp, max_w,
                eff_threads, total_hits, total_cop, merged
            );
            if (rc != 0) {
                return rc;
            }
        } else {
            std::vector<uint8_t> tri_is_q(static_cast<size_t>(n_faces), 0U);
            std::vector<uint32_t> q_bvh_indices;
            q_bvh_indices.reserve(n_unique_q);
            for (uint32_t k = 0; k < static_cast<uint32_t>(n_faces); ++k) {
                if (face_is_q[tris[k].face_id] != 0U) {
                    tri_is_q[k] = 1U;
                    q_bvh_indices.push_back(k);
                }
            }

            if (static_cast<uint64_t>(n_unique_q) * 4ULL <= static_cast<uint64_t>(n_faces)) {
                const int64_t eff_threads = resolve_eff_threads(
                    n_threads, static_cast<int64_t>(n_unique_q), kSubsetParallelMinQueries
                );
                const size_t n_workers = std::min<size_t>(
                    static_cast<size_t>(eff_threads), q_bvh_indices.size()
                );
                if (n_workers <= 1) {
                    WorkerResult res;
                    for (uint32_t k1 : q_bvh_indices) {
                        traverse_query_tri(
                            k1, nodes.data(), tri_boxes.data(), tris.data(),
                            tri_is_q.data(), eps, cp, max_w, res
                        );
                        if (res.rc != 0) {
                            return res.rc;
                        }
                    }
                    total_hits = res.n_hits;
                    total_cop = res.n_cop;
                    merged = std::move(res.witnesses);
                } else {
                    const size_t chunk_size = std::clamp<size_t>(
                        q_bvh_indices.size() / (n_workers * 16ULL), 1ULL, 64ULL
                    );
                    std::vector<WorkerResult> results(n_workers);
                    std::atomic<size_t> next_idx{0};
                    {
                        std::vector<std::thread> workers;
                        ThreadJoinGuard join_guard{workers};
                        workers.reserve(n_workers);
                        for (size_t t = 0; t < n_workers; ++t) {
                            workers.emplace_back(
                                subset_worker_run,
                                q_bvh_indices.data(),
                                q_bvh_indices.size(),
                                chunk_size,
                                &next_idx,
                                nodes.data(),
                                tri_boxes.data(),
                                tris.data(),
                                tri_is_q.data(),
                                eps,
                                cp,
                                max_w,
                                &results[t]
                            );
                        }
                    }
                    for (size_t t = 0; t < n_workers; ++t) {
                        if (results[t].rc != 0) {
                            return results[t].rc;
                        }
                        total_hits += results[t].n_hits;
                        total_cop += results[t].n_cop;
                        if (max_w > 0 && !results[t].witnesses.empty()) {
                            merged.insert(
                                merged.end(),
                                results[t].witnesses.begin(),
                                results[t].witnesses.end()
                            );
                        }
                    }
                }
            } else {
                // Large query subset (> 25% of faces): dual-tree BVH with subtree query flags
                // avoids repeating top-down walks per query face while skipping non-query regions.
                std::vector<uint8_t> node_has_q(nodes.size(), 0U);
                for (size_t ni = nodes.size(); ni-- > 0;) {
                    const BvhNode& node = nodes[ni];
                    if (node.count > 0) {
                        uint8_t hq = 0U;
                        const uint32_t end = node.first + node.count;
                        for (uint32_t k = node.first; k < end; ++k) {
                            hq |= tri_is_q[k];
                        }
                        node_has_q[ni] = hq;
                    } else {
                        const uint32_t L = node.first;
                        node_has_q[ni] = static_cast<uint8_t>(node_has_q[L] | node_has_q[L + 1U]);
                    }
                }
                const int64_t eff_threads = resolve_eff_threads(n_threads, n_faces, kParallelMinFaces);
                const int32_t rc = run_dual_tree<true>(
                    nodes, tri_boxes, tris, node_has_q.data(), tri_is_q.data(), eps, cp, max_w,
                    eff_threads, total_hits, total_cop, merged
                );
                if (rc != 0) {
                    return rc;
                }
            }
        }

        emit_results(
            total_hits, total_cop, merged, max_w,
            out_n_hits, out_n_coplanar, out_witness_pairs, out_witness_kinds, out_n_witnesses
        );
        return 0;
    } catch (...) {
        return 7;
    }
}
