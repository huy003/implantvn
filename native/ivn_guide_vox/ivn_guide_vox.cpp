// Zero-dependency C++17 watertight unambiguous Kuhn Marching Tetrahedra
// iso-surface extractor and multi-threaded multi-sleeve CSG voxel evaluator.
//
// References:
//   - Kuhn 6-tetrahedra cube decomposition (zero ambiguous face saddles):
//     matches ivn/mesh_offset.py (_extract_isosurface, _KUHN).
//   - Sleeve revolved housing SDF (body + optional lip):
//     matches ivn/guide.py (_signed_distance, _profile).
//   - CSG priority order (hard bore/seat subtract > window subtract > housing union shell):
//     matches ivn/guide_body.py (steps 5 & 5b, WindowSpec._box_sd, _seat_sd).
//
// Error codes returned by all status-returning functions:
//   0: success
//   1: null pointer for required buffer
//   2: invalid grid shape, dtype, enum, negative count, or negative n_threads
//   3: non-finite input value (origin, spacing, iso_level, SDF scalar, or spec scalar)
//   4: invalid geometric specification (spacing <= 0, non-unit/non-orthogonal axis, invalid radius/height/size)
//   5: grid, edge-key, or mesh size exceeds safe index capacity
//   6: provided output buffer capacity too small (max_vertices / max_faces)
//   7: internal failure (e.g. out of memory)
//   8: zero-level surface touches grid boundary when pad_boundary == 0

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <new>
#include <stdexcept>
#include <thread>
#include <vector>

#if defined(_WIN32)
#define IVN_VOX_API __declspec(dllexport)
#else
#define IVN_VOX_API __attribute__((visibility("default")))
#endif

extern "C" {

struct IvnSleeveSpec {
    double bottom_center[3];
    double coronal_axis[3];
    double outer_radius;
    double height;
    double lip_radius;        // 0.0 => no lip
    double lip_height;        // 0.0 => no lip
    double bore_radius;       // 0.0 => no bore subtraction
    double seat_radius;       // 0.0 => no stepped seat subtraction
    double seat_shoulder;     // axial distance from bottom_center along coronal_axis
    int32_t seat_opening_side; // 0 = coronal (t >= shoulder), 1 = apical (t <= shoulder)
    int32_t reserved;         // must be 0
};

struct IvnWindowSpec {
    double center[3];
    double axis_x[3];         // cuboid local X (ignored if kind == 1, must be finite)
    double axis_y[3];         // cuboid local Y (ignored if kind == 1, must be finite)
    double axis_z[3];         // cuboid local Z / cylinder axis
    double half_extents[3];   // cuboid: (hx, hy, hz); cylinder: (radius, half_length, 0.0)
    int32_t kind;             // 0 = cuboid, 1 = finite cylinder
    int32_t reserved;         // must be 0
};

}  // extern "C"

static_assert(sizeof(IvnSleeveSpec) == 112, "IvnSleeveSpec must be 112 bytes with no hidden padding");
static_assert(sizeof(IvnWindowSpec) == 128, "IvnWindowSpec must be 128 bytes with no hidden padding");

namespace {

constexpr int32_t kDtypeF32 = 0;
constexpr int32_t kDtypeF64 = 1;

constexpr int32_t kWindowCuboid = 0;
constexpr int32_t kWindowCylinder = 1;

constexpr int32_t kSeatCoronal = 0;
constexpr int32_t kSeatApical = 1;

constexpr double kTieEpsFactor = 1e-6;
constexpr double kMinEdgeT = 1e-4;
constexpr double kAxisUnitTol = 1e-4;
constexpr double kAxisOrthoTol = 1e-4;
constexpr double kSafeSqMin = 1e-50;
constexpr double kSafeSqMax = 1e50;

constexpr uint64_t kMaxGridNodes = 1ULL << 50;  // leaves >= 14 bits (> 3 dir bits) in uint64 edge key
constexpr uint64_t kMaxMeshElems = static_cast<uint64_t>(std::numeric_limits<int64_t>::max() / 3);
constexpr int64_t kParallelMinVoxels = 4096;

struct CornerOffset {
    int32_t dx;
    int32_t dy;
    int32_t dz;
};

// All 6 Kuhn tetrahedra sharing the main cube diagonal (0,0,0) -> (1,1,1),
// in the exact permutation and corner order of ivn/mesh_offset.py (_KUHN):
// permutations (0,1,2), (0,2,1), (1,0,2), (1,2,0), (2,0,1), (2,1,0).
// Keeping the exact corner order guarantees the stable inside-first sort for
// 2-in/2-out quad splits selects the exact same diagonal as Python for every
// sign mask (specifically masks 6={1,2} and 9={0,3} on odd permutations).
// Odd permutations (ti = 1, 2, 5) have det([v1 - v0, v2 - v0, v3 - v0]) == -1,
// so their emitted triangle winding is reversed (1 <-> 2) to stay outward.
constexpr CornerOffset kKuhnTets[6][4] = {
    {{0, 0, 0}, {1, 0, 0}, {1, 1, 0}, {1, 1, 1}},  // perm (0,1,2), det = +1
    {{0, 0, 0}, {1, 0, 0}, {1, 0, 1}, {1, 1, 1}},  // perm (0,2,1), det = -1
    {{0, 0, 0}, {0, 1, 0}, {1, 1, 0}, {1, 1, 1}},  // perm (1,0,2), det = -1
    {{0, 0, 0}, {0, 1, 0}, {0, 1, 1}, {1, 1, 1}},  // perm (1,2,0), det = +1
    {{0, 0, 0}, {0, 0, 1}, {1, 0, 1}, {1, 1, 1}},  // perm (2,0,1), det = +1
    {{0, 0, 0}, {0, 0, 1}, {0, 1, 1}, {1, 1, 1}},  // perm (2,1,0), det = -1
};
constexpr bool kKuhnNegDet[6] = {false, true, true, false, false, true};

struct TriEdges {
    uint8_t a[3];  // first tet-local corner index of each triangle vertex
    uint8_t b[3];  // second tet-local corner index of each triangle vertex
};

struct MaskEntry {
    uint8_t count;     // 0, 1, or 2 triangles
    TriEdges tris[2];
};

// Exact outward-oriented triangle table for any positive-Jacobian tetrahedron (v0, v1, v2, v3),
// matching ivn/mesh_offset.py (_extract_isosurface) stable inside-first quad split
// (q0q2, q0q3, q1q3) + (q0q2, q1q3, q1q2). Negative-Jacobian odd-permutation tets
// (kKuhnNegDet[ti] == true) swap emitted triangle vertices (1, 2) after lookup.
// Bit c of mask is 1 when corner c is strictly inside (phi < 0).
// Verified against reference tet (0,0,0), (1,0,0), (0,1,0), (0,0,1): dot(cross(p1-p0, p2-p0), c_out - c_in) > 0.
constexpr MaskEntry kTetTable[16] = {
    // 0: {}
    {0, {{{0, 0, 0}, {0, 0, 0}}, {{0, 0, 0}, {0, 0, 0}}}},
    // 1: {0}
    {1, {{{0, 0, 0}, {1, 2, 3}}, {{0, 0, 0}, {0, 0, 0}}}},
    // 2: {1}
    {1, {{{1, 1, 1}, {0, 3, 2}}, {{0, 0, 0}, {0, 0, 0}}}},
    // 3: {0, 1}
    {2, {{{0, 0, 1}, {2, 3, 3}}, {{0, 1, 1}, {2, 3, 2}}}},
    // 4: {2}
    {1, {{{2, 2, 2}, {0, 1, 3}}, {{0, 0, 0}, {0, 0, 0}}}},
    // 5: {0, 2}
    {2, {{{0, 2, 2}, {1, 1, 3}}, {{0, 2, 0}, {1, 3, 3}}}},
    // 6: {1, 2}
    {2, {{{1, 1, 2}, {0, 3, 3}}, {{1, 2, 2}, {0, 3, 0}}}},
    // 7: {0, 1, 2} (~{3})
    {1, {{{3, 3, 3}, {0, 1, 2}}, {{0, 0, 0}, {0, 0, 0}}}},
    // 8: {3}
    {1, {{{3, 3, 3}, {0, 2, 1}}, {{0, 0, 0}, {0, 0, 0}}}},
    // 9: {0, 3} (~{1, 2})
    {2, {{{1, 2, 1}, {0, 3, 3}}, {{1, 2, 2}, {0, 0, 3}}}},
    // 10: {1, 3} (~{0, 2})
    {2, {{{0, 2, 2}, {1, 3, 1}}, {{0, 0, 2}, {1, 3, 3}}}},
    // 11: {0, 1, 3} (~{2})
    {1, {{{2, 2, 2}, {0, 3, 1}}, {{0, 0, 0}, {0, 0, 0}}}},
    // 12: {2, 3} (~{0, 1})
    {2, {{{0, 1, 0}, {2, 3, 3}}, {{0, 1, 1}, {2, 2, 3}}}},
    // 13: {0, 2, 3} (~{1})
    {1, {{{1, 1, 1}, {0, 2, 3}}, {{0, 0, 0}, {0, 0, 0}}}},
    // 14: {1, 2, 3} (~{0})
    {1, {{{0, 0, 0}, {1, 3, 2}}, {{0, 0, 0}, {0, 0, 0}}}},
    // 15: {0, 1, 2, 3}
    {0, {{{0, 0, 0}, {0, 0, 0}}, {{0, 0, 0}, {0, 0, 0}}}},
};

struct MeshBuffer {
    std::vector<double> vertices;
    std::vector<int64_t> faces;
    int64_t n_vertices = 0;
    int64_t n_faces = 0;
};

struct EdgeSlot {
    uint64_t key;  // 0 == empty (valid keys always have dir_code in 1..7)
    int64_t vid;
};

class EdgeMap {
public:
    EdgeMap() = default;

    void reserve_power_of_two(size_t target_entries) {
        size_t cap = 1024;
        const size_t max_cap = static_cast<size_t>(1) << (sizeof(size_t) * 8 - 2);
        while (cap < target_entries) {
            if (cap > max_cap / 2) {
                throw std::length_error("edge hash table exceeds size_t capacity");
            }
            cap <<= 1;
        }
        slots_.assign(cap, EdgeSlot{0ULL, 0});
        mask_ = cap - 1;
        size_ = 0;
    }

    bool find_or_insert(uint64_t key, int64_t new_vid, int64_t& out_vid) {
        if ((size_ + 1) * 3 >= slots_.size() * 2) {
            grow();
        }
        size_t idx = static_cast<size_t>(splitmix64(key)) & mask_;
        while (true) {
            EdgeSlot& slot = slots_[idx];
            if (slot.key == 0ULL) {
                slot.key = key;
                slot.vid = new_vid;
                ++size_;
                out_vid = new_vid;
                return true;
            }
            if (slot.key == key) {
                out_vid = slot.vid;
                return false;
            }
            idx = (idx + 1) & mask_;
        }
    }

private:
    static uint64_t splitmix64(uint64_t x) noexcept {
        x ^= x >> 30;
        x *= 0xbf58476d1ce4e5b9ULL;
        x ^= x >> 27;
        x *= 0x94d049bb133111ebULL;
        x ^= x >> 31;
        return x;
    }

    void grow() {
        const size_t old_cap = slots_.size();
        const size_t max_cap = static_cast<size_t>(1) << (sizeof(size_t) * 8 - 2);
        if (old_cap > max_cap / 2) {
            throw std::length_error("edge hash table exceeds size_t capacity");
        }
        const size_t new_cap = old_cap << 1;
        std::vector<EdgeSlot> next(new_cap, EdgeSlot{0ULL, 0});
        const size_t new_mask = new_cap - 1;
        for (const EdgeSlot& s : slots_) {
            if (s.key == 0ULL) {
                continue;
            }
            size_t idx = static_cast<size_t>(splitmix64(s.key)) & new_mask;
            while (next[idx].key != 0ULL) {
                idx = (idx + 1) & new_mask;
            }
            next[idx] = s;
        }
        slots_.swap(next);
        mask_ = new_mask;
    }

    std::vector<EdgeSlot> slots_;
    size_t mask_ = 0;
    size_t size_ = 0;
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

struct PreparedSleeve {
    double bcx, bcy, bcz;
    double ax, ay, az;
    double outer_r;
    double height;
    double lip_r;
    double lip_h;
    double total_h;
    double bore_r;
    double seat_r;
    double seat_shoulder;
    int32_t has_lip;
    int32_t has_bore;
    int32_t has_seat;
    int32_t seat_opening_side;
    // Precomputed profile segment descriptors (max 5 segments with lip, 3 without).
    double p_r0[5], p_t0[5], p_dr[5], p_dt[5], p_inv_len2[5];
    double p_len[5], p_ur[5], p_ut[5];
    int32_t n_segs;
};

struct PreparedWindow {
    double cx, cy, cz;
    double exx, exy, exz;
    double eyx, eyy, eyz;
    double ezx, ezy, ezz;
    double hx, hy, hz;
    int32_t kind;
};

inline bool is_valid_dtype(int32_t dtype) noexcept {
    return dtype == kDtypeF32 || dtype == kDtypeF64;
}

inline double read_scalar(const void* sdf, int32_t dtype, size_t idx) noexcept {
    if (dtype == kDtypeF32) {
        return static_cast<double>(static_cast<const float*>(sdf)[idx]);
    }
    return static_cast<const double*>(sdf)[idx];
}

inline void write_scalar(void* sdf, int32_t dtype, size_t idx, double value) noexcept {
    if (dtype == kDtypeF32) {
        static_cast<float*>(sdf)[idx] = static_cast<float>(value);
    } else {
        static_cast<double*>(sdf)[idx] = value;
    }
}

inline double dot3(double ax, double ay, double az, double bx, double by, double bz) noexcept {
    return ax * bx + ay * by + az * bz;
}

inline double dot3_safe(
    double ax, double ay, double az,
    double ux, double uy, double uz,
    bool sq_safe
) noexcept {
    if (sq_safe) {
        return dot3(ax, ay, az, ux, uy, uz);
    }
    const double m = std::max(std::abs(ax), std::max(std::abs(ay), std::abs(az)));
    if (!(m > 0.0)) {
        return 0.0;
    }
    if (!std::isfinite(m)) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    return m * dot3(ax / m, ay / m, az / m, ux, uy, uz);
}

inline bool normalize_checked(
    const double raw[3],
    double& ox, double& oy, double& oz
) noexcept {
    if (!std::isfinite(raw[0]) || !std::isfinite(raw[1]) || !std::isfinite(raw[2])) {
        return false;
    }
    const double m = std::max(std::abs(raw[0]), std::max(std::abs(raw[1]), std::abs(raw[2])));
    if (!(m > 0.0) || !std::isfinite(m)) {
        return false;
    }
    const double sx = raw[0] / m;
    const double sy = raw[1] / m;
    const double sz = raw[2] / m;
    const double len = m * std::sqrt(sx * sx + sy * sy + sz * sz);
    if (!std::isfinite(len) || std::abs(len - 1.0) > kAxisUnitTol) {
        return false;
    }
    ox = raw[0] / len;
    oy = raw[1] / len;
    oz = raw[2] / len;
    return std::isfinite(ox) && std::isfinite(oy) && std::isfinite(oz);
}

inline double safe_norm2(double a, double b, bool sq_safe) noexcept {
    if (sq_safe) {
        return std::sqrt(a * a + b * b);
    }
    return std::hypot(a, b);
}

inline double safe_norm3(double a, double b, double c, bool sq_safe) noexcept {
    if (sq_safe) {
        return std::sqrt(a * a + b * b + c * c);
    }
    const double m = std::max(std::abs(a), std::max(std::abs(b), std::abs(c)));
    if (!(m > 0.0)) {
        return 0.0;
    }
    const double sa = a / m;
    const double sb = b / m;
    const double sc = c / m;
    return m * std::sqrt(sa * sa + sb * sb + sc * sc);
}

inline int32_t validate_grid_params(
    int32_t dtype,
    int64_t nx, int64_t ny, int64_t nz,
    const double* origin_mm,
    const double* spacing_mm,
    int32_t min_dim,
    uint64_t& out_n_nodes
) noexcept {
    if (origin_mm == nullptr || spacing_mm == nullptr) {
        return 1;
    }
    if (!is_valid_dtype(dtype)) {
        return 2;
    }
    if (nx < min_dim || ny < min_dim || nz < min_dim) {
        return 2;
    }
    const uint64_t unx = static_cast<uint64_t>(nx);
    const uint64_t uny = static_cast<uint64_t>(ny);
    const uint64_t unz = static_cast<uint64_t>(nz);
    if (unx > kMaxGridNodes / uny) {
        return 5;
    }
    const uint64_t uxy = unx * uny;
    if (uxy > kMaxGridNodes / unz) {
        return 5;
    }
    out_n_nodes = uxy * unz;
    return 0;
}

inline bool grid_endpoints_finite(
    int64_t nx, int64_t ny, int64_t nz,
    const double* origin_mm,
    const double* spacing_mm
) noexcept {
    const int64_t dims[3] = {nx, ny, nz};
    for (int i = 0; i < 3; ++i) {
        const double max_pt = origin_mm[i] + static_cast<double>(dims[i] - 1) * spacing_mm[i];
        if (!std::isfinite(max_pt)) {
            return false;
        }
    }
    return true;
}

inline int32_t check_origin_spacing(const double* origin_mm, const double* spacing_mm) noexcept {
    for (int i = 0; i < 3; ++i) {
        if (!std::isfinite(origin_mm[i]) || !std::isfinite(spacing_mm[i])) {
            return 3;
        }
        if (!(spacing_mm[i] > 0.0)) {
            return 4;
        }
    }
    return 0;
}

inline uint64_t make_edge_key(
    uint64_t i0, uint64_t j0, uint64_t k0,
    uint64_t i1, uint64_t j1, uint64_t k1,
    uint64_t pny, uint64_t pnz
) noexcept {
    // Canonicalize so endpoint u has every coordinate <= endpoint w.
    // All Kuhn cube edges satisfy max-min coordinate delta in {0, 1} and != (0, 0, 0).
    const uint64_t ui = std::min(i0, i1);
    const uint64_t uj = std::min(j0, j1);
    const uint64_t uk = std::min(k0, k1);
    const uint64_t di = std::max(i0, i1) - ui;
    const uint64_t dj = std::max(j0, j1) - uj;
    const uint64_t dk = std::max(k0, k1) - uk;
    const uint64_t dir_code = di | (dj << 1) | (dk << 2);  // strictly in 1..7
    const uint64_t u_linear = (ui * pny + uj) * pnz + uk;
    return (u_linear << 3) | dir_code;
}

inline double interp_fraction(double v_lo, double v_hi) noexcept {
    // Caller guarantees v_lo and v_hi have opposite signs and are strictly non-zero and finite.
    const double a = std::abs(v_lo);
    const double b = std::abs(v_hi);
    const double sum = a + b;
    double t = 0.5;
    if (std::isfinite(sum) && sum > 0.0) {
        t = a / sum;
    } else {
        const double hsum = 0.5 * a + 0.5 * b;
        if (std::isfinite(hsum) && hsum > 0.0) {
            t = (0.5 * a) / hsum;
        }
    }
    if (t < kMinEdgeT) {
        t = kMinEdgeT;
    } else if (t > 1.0 - kMinEdgeT) {
        t = 1.0 - kMinEdgeT;
    }
    return t;
}

inline void fill_slab(
    const void* sdf,
    int32_t dtype,
    int64_t nx, int64_t ny, int64_t nz,
    int32_t pad_boundary,
    double iso_level,
    double tie_eps,
    double pad_val,
    int64_t pi,
    double* slab
) noexcept {
    const int64_t pny = ny + (pad_boundary ? 2 : 0);
    const int64_t pnz = nz + (pad_boundary ? 2 : 0);
    const size_t spnz = static_cast<size_t>(pnz);
    if (pad_boundary && (pi == 0 || pi == nx + 1)) {
        const size_t slab_len = static_cast<size_t>(pny) * spnz;
        std::fill(slab, slab + slab_len, pad_val);
        return;
    }
    const int64_t i = pi - (pad_boundary ? 1 : 0);
    const size_t base_i = static_cast<size_t>(i) * static_cast<size_t>(ny) * static_cast<size_t>(nz);
    const int64_t off = pad_boundary ? 1 : 0;
    if (pad_boundary) {
        std::fill(slab, slab + spnz, pad_val);
        std::fill(slab + static_cast<size_t>(pny - 1) * spnz, slab + static_cast<size_t>(pny) * spnz, pad_val);
    }
    for (int64_t j = 0; j < ny; ++j) {
        double* row = slab + static_cast<size_t>(j + off) * spnz;
        if (pad_boundary) {
            row[0] = pad_val;
            row[pnz - 1] = pad_val;
        }
        const size_t base_ij = base_i + static_cast<size_t>(j) * static_cast<size_t>(nz);
        for (int64_t k = 0; k < nz; ++k) {
            double v = read_scalar(sdf, dtype, base_ij + static_cast<size_t>(k)) - iso_level;
            if (v == 0.0) {
                v = tie_eps;
            }
            row[k + off] = v;
        }
    }
}

int32_t extract_marching_tets_impl(
    const void* sdf,
    int32_t dtype,
    int64_t nx, int64_t ny, int64_t nz,
    const double* origin_mm,
    const double* spacing_mm,
    double iso_level,
    int32_t pad_boundary,
    MeshBuffer& out
) {
    out.vertices.clear();
    out.faces.clear();
    out.n_vertices = 0;
    out.n_faces = 0;

    if (sdf == nullptr) {
        return 1;
    }
    if (pad_boundary != 0 && pad_boundary != 1) {
        return 2;
    }
    const int32_t min_dim = pad_boundary ? 1 : 2;
    uint64_t n_nodes = 0;
    const int32_t rc_grid = validate_grid_params(dtype, nx, ny, nz, origin_mm, spacing_mm, min_dim, n_nodes);
    if (rc_grid != 0) {
        return rc_grid;
    }
    const double origin[3] = {origin_mm[0], origin_mm[1], origin_mm[2]};
    const double spacing[3] = {spacing_mm[0], spacing_mm[1], spacing_mm[2]};
    const int32_t rc_os = check_origin_spacing(origin, spacing);
    if (rc_os != 0) {
        return rc_os;
    }
    if (!grid_endpoints_finite(nx, ny, nz, origin, spacing)) {
        return 3;
    }
    if (!std::isfinite(iso_level)) {
        return 3;
    }
    if (pad_boundary != 0) {
        const int64_t dims[3] = {nx, ny, nz};
        for (int ax = 0; ax < 3; ++ax) {
            if (!std::isfinite(origin[ax] - spacing[ax]) ||
                !std::isfinite(origin[ax] + static_cast<double>(dims[ax]) * spacing[ax])) {
                return 3;
            }
        }
    }

    const int64_t pnx = nx + (pad_boundary ? 2 : 0);
    const int64_t pny = ny + (pad_boundary ? 2 : 0);
    const int64_t pnz = nz + (pad_boundary ? 2 : 0);
    const uint64_t upnx = static_cast<uint64_t>(pnx);
    const uint64_t upny = static_cast<uint64_t>(pny);
    const uint64_t upnz = static_cast<uint64_t>(pnz);
    if (upnx > kMaxGridNodes / upny || (upnx * upny) > kMaxGridNodes / upnz) {
        return 5;
    }

    // Validate all scalars are finite, verify boundary condition when pad_boundary == 0,
    // and compute scale-matched pad_val when pad_boundary == 1.
    const double sx = spacing[0];
    const double sy = spacing[1];
    const double sz = spacing[2];
    const double s_min = std::min(sx, std::min(sy, sz));
    double tie_eps = kTieEpsFactor * s_min;
    if (!(tie_eps > 0.0) || !std::isfinite(tie_eps)) {
        tie_eps = std::numeric_limits<double>::min();
    }

    double max_neg_bnd = 0.0;
    bool has_neg_bnd = false;
    double max_abs_shifted = 0.0;
    const size_t snx = static_cast<size_t>(nx);
    const size_t sny = static_cast<size_t>(ny);
    const size_t snz = static_cast<size_t>(nz);
    for (size_t i = 0; i < snx; ++i) {
        const bool bi = (i == 0 || i + 1 == snx);
        const size_t base_i = i * sny * snz;
        for (size_t j = 0; j < sny; ++j) {
            const bool bj = bi || (j == 0 || j + 1 == sny);
            const size_t base_ij = base_i + j * snz;
            for (size_t k = 0; k < snz; ++k) {
                const double raw = read_scalar(sdf, dtype, base_ij + k);
                if (!std::isfinite(raw)) {
                    return 3;
                }
                const double v = raw - iso_level;
                if (!std::isfinite(v)) {
                    return 3;
                }
                const double av = std::abs(v);
                if (av > max_abs_shifted) {
                    max_abs_shifted = av;
                }
                const bool on_bnd = bj || (k == 0 || k + 1 == snz);
                if (on_bnd) {
                    if (pad_boundary == 0) {
                        if (v <= 0.0) {
                            return 8;
                        }
                    } else if (v < 0.0) {
                        has_neg_bnd = true;
                        if (-v > max_neg_bnd) {
                            max_neg_bnd = -v;
                        }
                    }
                }
            }
        }
    }

    // Scale tie_eps to the field magnitude if field values are tiny compared to spacing,
    // without exceeding kTieEpsFactor * s_min when field is an ordinary mm-scale SDF.
    if (max_abs_shifted > 0.0) {
        const double field_tie = kTieEpsFactor * max_abs_shifted;
        if (field_tie > 0.0 && field_tie < tie_eps) {
            tie_eps = field_tie;
        }
    }

    double pad_val = has_neg_bnd ? max_neg_bnd : 1.0;
    if (!(pad_val > tie_eps) || !std::isfinite(pad_val)) {
        pad_val = std::max(tie_eps * 2.0, 1.0);
    }

    const double ox = origin[0];
    const double oy = origin[1];
    const double oz = origin[2];
    const double base_off = pad_boundary ? -1.0 : 0.0;

    try {
        const size_t slab_len = static_cast<size_t>(pny) * static_cast<size_t>(pnz);
        std::vector<double> slab0(slab_len);
        std::vector<double> slab1(slab_len);
        EdgeMap edge_map;
        const size_t est_verts = std::max<size_t>(1024, static_cast<size_t>(std::min<uint64_t>(n_nodes / 4 + 1024, 1ULL << 20)));
        edge_map.reserve_power_of_two(est_verts);

        fill_slab(sdf, dtype, nx, ny, nz, pad_boundary, iso_level, tie_eps, pad_val, 0, slab0.data());

        for (int64_t ci = 0; ci < pnx - 1; ++ci) {
            fill_slab(sdf, dtype, nx, ny, nz, pad_boundary, iso_level, tie_eps, pad_val, ci + 1, slab1.data());
            const double* s0 = slab0.data();
            const double* s1 = slab1.data();

            for (int64_t cj = 0; cj < pny - 1; ++cj) {
                const size_t row0 = static_cast<size_t>(cj) * static_cast<size_t>(pnz);
                const size_t row1 = static_cast<size_t>(cj + 1) * static_cast<size_t>(pnz);

                for (int64_t ck = 0; ck < pnz - 1; ++ck) {
                    const size_t sk = static_cast<size_t>(ck);
                    double cv[2][2][2];
                    cv[0][0][0] = s0[row0 + sk];
                    cv[0][0][1] = s0[row0 + sk + 1];
                    cv[0][1][0] = s0[row1 + sk];
                    cv[0][1][1] = s0[row1 + sk + 1];
                    cv[1][0][0] = s1[row0 + sk];
                    cv[1][0][1] = s1[row0 + sk + 1];
                    cv[1][1][0] = s1[row1 + sk];
                    cv[1][1][1] = s1[row1 + sk + 1];

                    uint32_t inside_cnt = 0;
                    for (int a = 0; a < 2; ++a) {
                        for (int b = 0; b < 2; ++b) {
                            for (int c = 0; c < 2; ++c) {
                                inside_cnt += (cv[a][b][c] < 0.0) ? 1U : 0U;
                            }
                        }
                    }
                    if (inside_cnt == 0U || inside_cnt == 8U) {
                        continue;
                    }

                    const uint64_t uci = static_cast<uint64_t>(ci);
                    const uint64_t ucj = static_cast<uint64_t>(cj);
                    const uint64_t uck = static_cast<uint64_t>(ck);

                    for (int ti = 0; ti < 6; ++ti) {
                        const CornerOffset* tet = kKuhnTets[ti];
                        const bool flip_winding = kKuhnNegDet[ti];
                        double tv[4];
                        uint32_t mask = 0;
                        for (int c = 0; c < 4; ++c) {
                            tv[c] = cv[tet[c].dx][tet[c].dy][tet[c].dz];
                            if (tv[c] < 0.0) {
                                mask |= (1U << c);
                            }
                        }
                        const MaskEntry& entry = kTetTable[mask];
                        if (entry.count == 0) {
                            continue;
                        }

                        for (uint8_t tr = 0; tr < entry.count; ++tr) {
                            int64_t tri_vid[3];
                            for (int v_i = 0; v_i < 3; ++v_i) {
                                const uint8_t ca = entry.tris[tr].a[v_i];
                                const uint8_t cb = entry.tris[tr].b[v_i];
                                const CornerOffset& oa = tet[ca];
                                const CornerOffset& ob = tet[cb];
                                const uint64_t i0 = uci + static_cast<uint64_t>(oa.dx);
                                const uint64_t j0 = ucj + static_cast<uint64_t>(oa.dy);
                                const uint64_t k0 = uck + static_cast<uint64_t>(oa.dz);
                                const uint64_t i1 = uci + static_cast<uint64_t>(ob.dx);
                                const uint64_t j1 = ucj + static_cast<uint64_t>(ob.dy);
                                const uint64_t k1 = uck + static_cast<uint64_t>(ob.dz);

                                const uint64_t key = make_edge_key(i0, j0, k0, i1, j1, k1, upny, upnz);
                                int64_t vid = 0;
                                if (edge_map.find_or_insert(key, out.n_vertices, vid)) {
                                    if (static_cast<uint64_t>(out.n_vertices) >= kMaxMeshElems) {
                                        return 5;
                                    }
                                    // Interpolate from the canonical lower endpoint u -> upper endpoint w
                                    // so both adjacent tetrahedra yield the exact same coordinate.
                                    const uint64_t ui = std::min(i0, i1);
                                    const uint64_t uj = std::min(j0, j1);
                                    const uint64_t uk = std::min(k0, k1);
                                    const uint64_t wi = std::max(i0, i1);
                                    const uint64_t wj = std::max(j0, j1);
                                    const uint64_t wk = std::max(k0, k1);
                                    const double val_u = cv[ui - uci][uj - ucj][uk - uck];
                                    const double val_w = cv[wi - uci][wj - ucj][wk - uck];
                                    const double t = interp_fraction(val_u, val_w);
                                    const double px = ox + (static_cast<double>(ui) + base_off + t * static_cast<double>(wi - ui)) * sx;
                                    const double py = oy + (static_cast<double>(uj) + base_off + t * static_cast<double>(wj - uj)) * sy;
                                    const double pz = oz + (static_cast<double>(uk) + base_off + t * static_cast<double>(wk - uk)) * sz;
                                    out.vertices.push_back(px);
                                    out.vertices.push_back(py);
                                    out.vertices.push_back(pz);
                                    ++out.n_vertices;
                                }
                                tri_vid[v_i] = vid;
                            }
                            if (static_cast<uint64_t>(out.n_faces) >= kMaxMeshElems) {
                                return 5;
                            }
                            if (flip_winding) {
                                std::swap(tri_vid[1], tri_vid[2]);
                            }
                            out.faces.push_back(tri_vid[0]);
                            out.faces.push_back(tri_vid[1]);
                            out.faces.push_back(tri_vid[2]);
                            ++out.n_faces;
                        }
                    }
                }
            }
            slab0.swap(slab1);
        }
        return 0;
    } catch (const std::length_error&) {
        return 5;
    } catch (...) {
        return 7;
    }
}

int32_t prepare_sleeves(
    const IvnSleeveSpec* sleeves,
    int64_t n_sleeves,
    std::vector<PreparedSleeve>& out,
    bool& sq_safe
) {
    out.clear();
    if (n_sleeves == 0) {
        return 0;
    }
    if (sleeves == nullptr) {
        return 1;
    }
    out.reserve(static_cast<size_t>(n_sleeves));
    for (int64_t i = 0; i < n_sleeves; ++i) {
        const IvnSleeveSpec& s = sleeves[i];
        if (s.reserved != 0) {
            return 2;
        }
        for (int k = 0; k < 3; ++k) {
            if (!std::isfinite(s.bottom_center[k])) {
                return 3;
            }
        }
        if (!std::isfinite(s.outer_radius) || !std::isfinite(s.height) ||
            !std::isfinite(s.lip_radius) || !std::isfinite(s.lip_height) ||
            !std::isfinite(s.bore_radius) || !std::isfinite(s.seat_radius) ||
            !std::isfinite(s.seat_shoulder)) {
            return 3;
        }
        double ax = 0.0, ay = 0.0, az = 0.0;
        if (!normalize_checked(s.coronal_axis, ax, ay, az)) {
            return 4;
        }
        if (!(s.outer_radius > 0.0) || !(s.height > 0.0)) {
            return 4;
        }
        if (s.lip_radius < 0.0 || s.lip_height < 0.0) {
            return 4;
        }
        const bool has_lip = (s.lip_radius > 0.0 || s.lip_height > 0.0);
        if (has_lip) {
            if (!(s.lip_radius > s.outer_radius) || !(s.lip_height > 0.0)) {
                return 4;
            }
        }
        if (s.bore_radius < 0.0 || s.bore_radius >= s.outer_radius) {
            return 4;
        }
        const bool has_seat = (s.seat_radius > 0.0);
        if (s.seat_opening_side != kSeatCoronal && s.seat_opening_side != kSeatApical) {
            return 2;
        }
        const double total_h = s.height + (has_lip ? s.lip_height : 0.0);
        if (!std::isfinite(total_h)) {
            return 3;
        }
        if (has_seat) {
            if (!(s.seat_radius > s.bore_radius) || !(s.seat_radius < s.outer_radius)) {
                return 4;
            }
            if (s.seat_shoulder < 0.0 || s.seat_shoulder > total_h) {
                return 4;
            }
        }

        PreparedSleeve ps{};
        ps.bcx = s.bottom_center[0];
        ps.bcy = s.bottom_center[1];
        ps.bcz = s.bottom_center[2];
        ps.ax = ax;
        ps.ay = ay;
        ps.az = az;
        ps.outer_r = s.outer_radius;
        ps.height = s.height;
        ps.lip_r = has_lip ? s.lip_radius : 0.0;
        ps.lip_h = has_lip ? s.lip_height : 0.0;
        ps.total_h = total_h;
        ps.bore_r = s.bore_radius;
        ps.seat_r = has_seat ? s.seat_radius : 0.0;
        ps.seat_shoulder = s.seat_shoulder;
        ps.has_lip = has_lip ? 1 : 0;
        ps.has_bore = (s.bore_radius > 0.0) ? 1 : 0;
        ps.has_seat = has_seat ? 1 : 0;
        ps.seat_opening_side = s.seat_opening_side;

        double pr[6];
        double pt[6];
        int32_t np = 0;
        pr[np] = 0.0;       pt[np] = 0.0;       ++np;
        pr[np] = ps.outer_r; pt[np] = 0.0;      ++np;
        pr[np] = ps.outer_r; pt[np] = ps.height; ++np;
        if (has_lip) {
            pr[np] = ps.lip_r; pt[np] = ps.height;  ++np;
            pr[np] = ps.lip_r; pt[np] = ps.total_h; ++np;
        }
        pr[np] = 0.0;       pt[np] = ps.total_h; ++np;

        ps.n_segs = np - 1;
        for (int32_t k = 0; k < ps.n_segs; ++k) {
            const double dr = pr[k + 1] - pr[k];
            const double dt = pt[k + 1] - pt[k];
            const double seg_len = safe_norm2(dr, dt, false);
            const double len2 = dr * dr + dt * dt;
            if (!(seg_len > 0.0) || !std::isfinite(seg_len) ||
                !(len2 > 0.0) || !std::isfinite(len2) ||
                len2 < kSafeSqMin || len2 > kSafeSqMax) {
                sq_safe = false;
            }
            ps.p_r0[k] = pr[k];
            ps.p_t0[k] = pt[k];
            ps.p_dr[k] = dr;
            ps.p_dt[k] = dt;
            ps.p_len[k] = seg_len;
            ps.p_ur[k] = (seg_len > 0.0 && std::isfinite(seg_len)) ? (dr / seg_len) : 0.0;
            ps.p_ut[k] = (seg_len > 0.0 && std::isfinite(seg_len)) ? (dt / seg_len) : 0.0;
            ps.p_inv_len2[k] = (len2 > 0.0 && std::isfinite(len2)) ? (1.0 / len2) : 0.0;
        }

        const double max_dim = std::max(ps.outer_r, std::max(ps.lip_r, ps.total_h));
        if (max_dim > kSafeSqMax || ps.outer_r < kSafeSqMin) {
            sq_safe = false;
        }
        out.push_back(ps);
    }
    return 0;
}

int32_t prepare_windows(
    const IvnWindowSpec* windows,
    int64_t n_windows,
    std::vector<PreparedWindow>& out,
    bool& sq_safe
) {
    out.clear();
    if (n_windows == 0) {
        return 0;
    }
    if (windows == nullptr) {
        return 1;
    }
    out.reserve(static_cast<size_t>(n_windows));
    for (int64_t i = 0; i < n_windows; ++i) {
        const IvnWindowSpec& w = windows[i];
        if (w.reserved != 0) {
            return 2;
        }
        if (w.kind != kWindowCuboid && w.kind != kWindowCylinder) {
            return 2;
        }
        for (int k = 0; k < 3; ++k) {
            if (!std::isfinite(w.center[k]) || !std::isfinite(w.axis_x[k]) ||
                !std::isfinite(w.axis_y[k]) || !std::isfinite(w.axis_z[k]) ||
                !std::isfinite(w.half_extents[k])) {
                return 3;
            }
        }
        PreparedWindow pw{};
        pw.cx = w.center[0];
        pw.cy = w.center[1];
        pw.cz = w.center[2];
        pw.kind = w.kind;

        if (!normalize_checked(w.axis_z, pw.ezx, pw.ezy, pw.ezz)) {
            return 4;
        }
        if (w.kind == kWindowCuboid) {
            if (!normalize_checked(w.axis_x, pw.exx, pw.exy, pw.exz)) {
                return 4;
            }
            if (!normalize_checked(w.axis_y, pw.eyx, pw.eyy, pw.eyz)) {
                return 4;
            }
            const double dxy = dot3(pw.exx, pw.exy, pw.exz, pw.eyx, pw.eyy, pw.eyz);
            const double dxz = dot3(pw.exx, pw.exy, pw.exz, pw.ezx, pw.ezy, pw.ezz);
            const double dyz = dot3(pw.eyx, pw.eyy, pw.eyz, pw.ezx, pw.ezy, pw.ezz);
            if (std::abs(dxy) > kAxisOrthoTol || std::abs(dxz) > kAxisOrthoTol || std::abs(dyz) > kAxisOrthoTol) {
                return 4;
            }
            // Enforce right-handed frame (det > 0).
            const double cx_z = pw.exy * pw.eyz - pw.exz * pw.eyy;
            const double cy_z = pw.exz * pw.eyx - pw.exx * pw.eyz;
            const double cz_z = pw.exx * pw.eyy - pw.exy * pw.eyx;
            if (dot3(cx_z, cy_z, cz_z, pw.ezx, pw.ezy, pw.ezz) <= 0.999) {
                return 4;
            }
            if (!(w.half_extents[0] > 0.0) || !(w.half_extents[1] > 0.0) || !(w.half_extents[2] > 0.0)) {
                return 4;
            }
            pw.hx = w.half_extents[0];
            pw.hy = w.half_extents[1];
            pw.hz = w.half_extents[2];
            const double hmax = std::max(pw.hx, std::max(pw.hy, pw.hz));
            const double hmin = std::min(pw.hx, std::min(pw.hy, pw.hz));
            if (hmax > kSafeSqMax || hmin < kSafeSqMin) {
                sq_safe = false;
            }
        } else {
            if (!(w.half_extents[0] > 0.0) || !(w.half_extents[1] > 0.0) || w.half_extents[2] != 0.0) {
                return 4;
            }
            pw.hx = w.half_extents[0];  // radius
            pw.hy = w.half_extents[1];  // half_length
            pw.hz = 0.0;
            const double hmax = std::max(pw.hx, pw.hy);
            const double hmin = std::min(pw.hx, pw.hy);
            if (hmax > kSafeSqMax || hmin < kSafeSqMin) {
                sq_safe = false;
            }
        }
        out.push_back(pw);
    }
    return 0;
}

inline double eval_sleeve_housing_sdf(
    const PreparedSleeve& s,
    double rho,
    double t,
    bool sq_safe
) noexcept {
    double best = std::numeric_limits<double>::infinity();
    for (int32_t k = 0; k < s.n_segs; ++k) {
        const double dr = s.p_dr[k];
        const double dt = s.p_dt[k];
        const double rr = rho - s.p_r0[k];
        const double tt = t - s.p_t0[k];
        double u = 0.0;
        if (sq_safe && s.p_inv_len2[k] > 0.0) {
            u = (rr * dr + tt * dt) * s.p_inv_len2[k];
        } else if (s.p_len[k] > 0.0 && std::isfinite(s.p_len[k])) {
            const double pm = std::max(std::abs(rr), std::abs(tt));
            if (pm > 0.0 && std::isfinite(pm)) {
                const double proj_norm = (rr / pm) * s.p_ur[k] + (tt / pm) * s.p_ut[k];
                if (proj_norm <= 0.0) {
                    u = 0.0;
                } else if (proj_norm >= s.p_len[k] / pm) {
                    u = 1.0;
                } else {
                    u = proj_norm * (pm / s.p_len[k]);
                }
            }
        }
        if (u < 0.0) {
            u = 0.0;
        } else if (u > 1.0) {
            u = 1.0;
        }
        const double dist = safe_norm2(rr - u * dr, tt - u * dt, sq_safe);
        if (dist < best) {
            best = dist;
        }
    }
    bool inside = (t > 0.0 && t < s.height && rho < s.outer_r);
    if (s.has_lip) {
        inside = inside || (t >= s.height && t < s.total_h && rho < s.lip_r && t > 0.0);
    }
    return inside ? -best : best;
}

inline double eval_seat_sdf(
    const PreparedSleeve& s,
    double rho,
    double t,
    bool sq_safe
) noexcept {
    const double sp = (s.seat_opening_side == kSeatCoronal) ? (t - s.seat_shoulder) : (s.seat_shoulder - t);
    const double dx = rho - s.seat_r;
    const double dy = -sp;
    const double ox = (dx > 0.0) ? dx : 0.0;
    const double oy = (dy > 0.0) ? dy : 0.0;
    const double inside = std::min(std::max(dx, dy), 0.0);
    return safe_norm2(ox, oy, sq_safe) + inside;
}

inline double eval_window_sdf(
    const PreparedWindow& w,
    double px, double py, double pz,
    bool sq_safe
) noexcept {
    const double rx = px - w.cx;
    const double ry = py - w.cy;
    const double rz = pz - w.cz;
    if (w.kind == kWindowCuboid) {
        const double qx = dot3_safe(rx, ry, rz, w.exx, w.exy, w.exz, sq_safe);
        const double qy = dot3_safe(rx, ry, rz, w.eyx, w.eyy, w.eyz, sq_safe);
        const double qz = dot3_safe(rx, ry, rz, w.ezx, w.ezy, w.ezz, sq_safe);
        const double dx = std::abs(qx) - w.hx;
        const double dy = std::abs(qy) - w.hy;
        const double dz = std::abs(qz) - w.hz;
        const double ox = (dx > 0.0) ? dx : 0.0;
        const double oy = (dy > 0.0) ? dy : 0.0;
        const double oz = (dz > 0.0) ? dz : 0.0;
        const double inside = std::min(std::max(dx, std::max(dy, dz)), 0.0);
        return safe_norm3(ox, oy, oz, sq_safe) + inside;
    }
    const double t = dot3_safe(rx, ry, rz, w.ezx, w.ezy, w.ezz, sq_safe);
    const double wx = rx - t * w.ezx;
    const double wy = ry - t * w.ezy;
    const double wz = rz - t * w.ezz;
    const double rho = safe_norm3(wx, wy, wz, sq_safe);
    const double dr = rho - w.hx;
    const double dz = std::abs(t) - w.hy;
    const double or_ = (dr > 0.0) ? dr : 0.0;
    const double oz_ = (dz > 0.0) ? dz : 0.0;
    const double inside = std::min(std::max(dr, dz), 0.0);
    return safe_norm2(or_, oz_, sq_safe) + inside;
}

void eval_csg_range(
    void* sdf,
    int32_t dtype,
    int64_t ny,
    int64_t nz,
    const double* origin_mm,
    const double* spacing_mm,
    const PreparedSleeve* sleeves,
    size_t n_sleeves,
    const PreparedWindow* windows,
    size_t n_windows,
    bool sq_safe,
    int64_t idx_begin,
    int64_t idx_end
) noexcept {
    const double ox = origin_mm[0];
    const double oy = origin_mm[1];
    const double oz = origin_mm[2];
    const double sx = spacing_mm[0];
    const double sy = spacing_mm[1];
    const double sz = spacing_mm[2];
    const int64_t sy_stride = ny * nz;

    const double neg_inf = -std::numeric_limits<double>::infinity();
    const double pos_inf = std::numeric_limits<double>::infinity();

    int64_t i = idx_begin / sy_stride;
    int64_t rem = idx_begin - i * sy_stride;
    int64_t j = rem / nz;
    int64_t k = rem - j * nz;

    double px = ox + static_cast<double>(i) * sx;
    double py = oy + static_cast<double>(j) * sy;

    for (int64_t idx = idx_begin; idx < idx_end; ++idx) {
        const double pz = oz + static_cast<double>(k) * sz;

        const size_t uidx = static_cast<size_t>(idx);
        const double f_val = read_scalar(sdf, dtype, uidx);
        double f_tube = pos_inf;
        double f_hard = neg_inf;

        for (size_t si = 0; si < n_sleeves; ++si) {
            const PreparedSleeve& s = sleeves[si];
            const double rx = px - s.bcx;
            const double ry = py - s.bcy;
            const double rz = pz - s.bcz;
            const double t = dot3_safe(rx, ry, rz, s.ax, s.ay, s.az, sq_safe);
            const double wx = rx - t * s.ax;
            const double wy = ry - t * s.ay;
            const double wz = rz - t * s.az;
            const double rho = safe_norm3(wx, wy, wz, sq_safe);

            const double f_h = eval_sleeve_housing_sdf(s, rho, t, sq_safe);
            if (f_h < f_tube) {
                f_tube = f_h;
            }
            if (s.has_bore) {
                const double f_b = s.bore_r - rho;
                if (f_b > f_hard) {
                    f_hard = f_b;
                }
            }
            if (s.has_seat) {
                const double f_st = -eval_seat_sdf(s, rho, t, sq_safe);
                if (f_st > f_hard) {
                    f_hard = f_st;
                }
            }
        }

        double f_out = (f_tube < f_val) ? f_tube : f_val;
        for (size_t wi = 0; wi < n_windows; ++wi) {
            const double f_w = -eval_window_sdf(windows[wi], px, py, pz, sq_safe);
            if (f_w > f_out) {
                f_out = f_w;
            }
        }
        if (f_hard > f_out) {
            f_out = f_hard;
        }
        write_scalar(sdf, dtype, uidx, f_out);

        ++k;
        if (k == nz) {
            k = 0;
            ++j;
            if (j == ny) {
                j = 0;
                ++i;
                px = ox + static_cast<double>(i) * sx;
            }
            py = oy + static_cast<double>(j) * sy;
        }
    }
}

void validate_sdf_finite_range(
    const void* sdf,
    int32_t dtype,
    int64_t idx_begin,
    int64_t idx_end,
    std::atomic<int32_t>& bad_flag
) noexcept {
    for (int64_t idx = idx_begin; idx < idx_end; ++idx) {
        if (bad_flag.load(std::memory_order_relaxed) != 0) {
            return;
        }
        const double v = read_scalar(sdf, dtype, static_cast<size_t>(idx));
        if (!std::isfinite(v)) {
            bad_flag.store(1, std::memory_order_relaxed);
            return;
        }
    }
}

}  // namespace

extern "C" {

IVN_VOX_API int32_t ivn_vox_sleeve_struct_size(void) {
    return static_cast<int32_t>(sizeof(IvnSleeveSpec));
}

IVN_VOX_API int32_t ivn_vox_window_struct_size(void) {
    return static_cast<int32_t>(sizeof(IvnWindowSpec));
}

IVN_VOX_API int32_t ivn_vox_marching_tets(
    const void* sdf,
    int32_t dtype,
    int64_t nx, int64_t ny, int64_t nz,
    const double* origin_mm,
    const double* spacing_mm,
    double iso_level,
    int32_t pad_boundary,
    double* out_vertices,
    int64_t max_vertices,
    int64_t* out_n_vertices,
    int64_t* out_faces,
    int64_t max_faces,
    int64_t* out_n_faces
) {
    if (out_n_vertices == nullptr || out_n_faces == nullptr) {
        return 1;
    }
    *out_n_vertices = 0;
    *out_n_faces = 0;
    const bool query_only = (out_vertices == nullptr && out_faces == nullptr);
    if (!query_only && (out_vertices == nullptr || out_faces == nullptr)) {
        return 1;
    }
    if (!query_only && (max_vertices < 0 || max_faces < 0)) {
        return 2;
    }

    MeshBuffer mesh;
    const int32_t rc = extract_marching_tets_impl(
        sdf, dtype, nx, ny, nz, origin_mm, spacing_mm, iso_level, pad_boundary, mesh
    );
    if (rc != 0) {
        return rc;
    }

    *out_n_vertices = mesh.n_vertices;
    *out_n_faces = mesh.n_faces;
    if (query_only) {
        return 0;
    }
    if (max_vertices < mesh.n_vertices || max_faces < mesh.n_faces) {
        return 6;
    }
    if (mesh.n_vertices > 0) {
        std::memcpy(
            out_vertices,
            mesh.vertices.data(),
            static_cast<size_t>(mesh.n_vertices) * 3U * sizeof(double)
        );
    }
    if (mesh.n_faces > 0) {
        std::memcpy(
            out_faces,
            mesh.faces.data(),
            static_cast<size_t>(mesh.n_faces) * 3U * sizeof(int64_t)
        );
    }
    return 0;
}

IVN_VOX_API int32_t ivn_vox_mt_extract(
    const void* sdf,
    int32_t dtype,
    int64_t nx, int64_t ny, int64_t nz,
    const double* origin_mm,
    const double* spacing_mm,
    double iso_level,
    int32_t pad_boundary,
    void** out_handle,
    int64_t* out_n_vertices,
    int64_t* out_n_faces
) {
    if (out_handle == nullptr || out_n_vertices == nullptr || out_n_faces == nullptr) {
        return 1;
    }
    *out_handle = nullptr;
    *out_n_vertices = 0;
    *out_n_faces = 0;

    try {
        MeshBuffer* mesh = new (std::nothrow) MeshBuffer();
        if (mesh == nullptr) {
            return 7;
        }
        const int32_t rc = extract_marching_tets_impl(
            sdf, dtype, nx, ny, nz, origin_mm, spacing_mm, iso_level, pad_boundary, *mesh
        );
        if (rc != 0) {
            delete mesh;
            return rc;
        }
        *out_n_vertices = mesh->n_vertices;
        *out_n_faces = mesh->n_faces;
        if (mesh->n_vertices == 0 && mesh->n_faces == 0) {
            delete mesh;
            *out_handle = nullptr;
        } else {
            *out_handle = static_cast<void*>(mesh);
        }
        return 0;
    } catch (...) {
        return 7;
    }
}

IVN_VOX_API int32_t ivn_vox_mesh_copy(
    const void* handle,
    double* out_vertices,
    int64_t max_vertices,
    int64_t* out_faces,
    int64_t max_faces
) {
    if (handle == nullptr) {
        return 1;
    }
    if (max_vertices < 0 || max_faces < 0) {
        return 2;
    }
    const MeshBuffer* mesh = static_cast<const MeshBuffer*>(handle);
    if (max_vertices < mesh->n_vertices || max_faces < mesh->n_faces) {
        return 6;
    }
    if (mesh->n_vertices > 0 && out_vertices == nullptr) {
        return 1;
    }
    if (mesh->n_faces > 0 && out_faces == nullptr) {
        return 1;
    }
    if (mesh->n_vertices > 0) {
        std::memcpy(
            out_vertices,
            mesh->vertices.data(),
            static_cast<size_t>(mesh->n_vertices) * 3U * sizeof(double)
        );
    }
    if (mesh->n_faces > 0) {
        std::memcpy(
            out_faces,
            mesh->faces.data(),
            static_cast<size_t>(mesh->n_faces) * 3U * sizeof(int64_t)
        );
    }
    return 0;
}

IVN_VOX_API void ivn_vox_mesh_free(void* handle) {
    delete static_cast<MeshBuffer*>(handle);
}

IVN_VOX_API int32_t ivn_vox_eval_sleeve_csg(
    void* sdf,
    int32_t dtype,
    int64_t nx, int64_t ny, int64_t nz,
    const double* origin_mm,
    const double* spacing_mm,
    const IvnSleeveSpec* sleeves,
    int64_t n_sleeves,
    const IvnWindowSpec* windows,
    int64_t n_windows,
    int32_t n_threads
) {
    if (sdf == nullptr) {
        return 1;
    }
    if (n_sleeves < 0 || n_windows < 0 || n_threads < 0) {
        return 2;
    }
    uint64_t n_nodes_u = 0;
    const int32_t rc_grid = validate_grid_params(dtype, nx, ny, nz, origin_mm, spacing_mm, 1, n_nodes_u);
    if (rc_grid != 0) {
        return rc_grid;
    }
    // Copy origin/spacing onto stack so aliasing inside sdf cannot race with workers.
    const double origin[3] = {origin_mm[0], origin_mm[1], origin_mm[2]};
    const double spacing[3] = {spacing_mm[0], spacing_mm[1], spacing_mm[2]};
    const int32_t rc_os = check_origin_spacing(origin, spacing);
    if (rc_os != 0) {
        return rc_os;
    }
    if (!grid_endpoints_finite(nx, ny, nz, origin, spacing)) {
        return 3;
    }

    const double max_grid_span_x = std::abs(origin[0]) + static_cast<double>(nx) * spacing[0];
    const double max_grid_span_y = std::abs(origin[1]) + static_cast<double>(ny) * spacing[1];
    const double max_grid_span_z = std::abs(origin[2]) + static_cast<double>(nz) * spacing[2];
    const double max_coord = std::max(max_grid_span_x, std::max(max_grid_span_y, max_grid_span_z));
    const double min_spacing = std::min(spacing[0], std::min(spacing[1], spacing[2]));
    bool sq_safe = (max_coord <= kSafeSqMax) && (min_spacing >= kSafeSqMin);

    try {
        std::vector<PreparedSleeve> prep_sleeves;
        const int32_t rc_s = prepare_sleeves(sleeves, n_sleeves, prep_sleeves, sq_safe);
        if (rc_s != 0) {
            return rc_s;
        }
        std::vector<PreparedWindow> prep_windows;
        const int32_t rc_w = prepare_windows(windows, n_windows, prep_windows, sq_safe);
        if (rc_w != 0) {
            return rc_w;
        }
        const int64_t dims[3] = {nx, ny, nz};
        double grid_hi[3] = {0.0, 0.0, 0.0};
        for (int ax = 0; ax < 3; ++ax) {
            grid_hi[ax] = origin[ax] + static_cast<double>(dims[ax] - 1) * spacing[ax];
        }
        for (const PreparedSleeve& s : prep_sleeves) {
            if (!std::isfinite(origin[0] - s.bcx) || !std::isfinite(grid_hi[0] - s.bcx) ||
                !std::isfinite(origin[1] - s.bcy) || !std::isfinite(grid_hi[1] - s.bcy) ||
                !std::isfinite(origin[2] - s.bcz) || !std::isfinite(grid_hi[2] - s.bcz)) {
                return 3;
            }
            const double span = std::max(std::abs(s.bcx), std::max(std::abs(s.bcy), std::abs(s.bcz)));
            if (span > kSafeSqMax) {
                sq_safe = false;
            }
        }
        for (const PreparedWindow& w : prep_windows) {
            if (!std::isfinite(origin[0] - w.cx) || !std::isfinite(grid_hi[0] - w.cx) ||
                !std::isfinite(origin[1] - w.cy) || !std::isfinite(grid_hi[1] - w.cy) ||
                !std::isfinite(origin[2] - w.cz) || !std::isfinite(grid_hi[2] - w.cz)) {
                return 3;
            }
            const double span = std::max(std::abs(w.cx), std::max(std::abs(w.cy), std::abs(w.cz)));
            if (span > kSafeSqMax) {
                sq_safe = false;
            }
        }

        const int64_t n_nodes = static_cast<int64_t>(n_nodes_u);
        const unsigned hw = std::thread::hardware_concurrency();
        const int64_t hw_threads = (hw > 0) ? static_cast<int64_t>(hw) : 1;
        // Hard upper cap on caller-specified n_threads (matches ivn_bvh.cpp).
        const int64_t max_threads = std::max<int64_t>(hw_threads, 256);

        int64_t eff_threads = n_threads;
        if (eff_threads == 0) {
            eff_threads = hw_threads;
            if (n_nodes < kParallelMinVoxels) {
                eff_threads = 1;
            }
        }
        if (eff_threads > max_threads) {
            eff_threads = max_threads;
        }
        if (eff_threads > n_nodes) {
            eff_threads = n_nodes;
        }

        // Validate input SDF values are strictly finite before mutating sdf in-place.
        std::atomic<int32_t> bad_flag{0};
        if (eff_threads <= 1) {
            validate_sdf_finite_range(sdf, dtype, 0, n_nodes, bad_flag);
        } else {
            std::vector<std::thread> workers;
            ThreadJoinGuard guard{workers};
            workers.reserve(static_cast<size_t>(eff_threads));
            const int64_t chunk = n_nodes / eff_threads;
            const int64_t rem = n_nodes % eff_threads;
            int64_t begin = 0;
            for (int64_t t = 0; t < eff_threads; ++t) {
                const int64_t end = begin + chunk + (t < rem ? 1 : 0);
                workers.emplace_back(validate_sdf_finite_range, sdf, dtype, begin, end, std::ref(bad_flag));
                begin = end;
            }
        }
        if (bad_flag.load(std::memory_order_relaxed) != 0) {
            return 3;
        }

        if (prep_sleeves.empty() && prep_windows.empty()) {
            return 0;
        }

        if (eff_threads <= 1) {
            eval_csg_range(
                sdf, dtype, ny, nz, origin, spacing,
                prep_sleeves.data(), prep_sleeves.size(),
                prep_windows.data(), prep_windows.size(),
                sq_safe, 0, n_nodes
            );
            return 0;
        }

        std::vector<std::thread> workers;
        ThreadJoinGuard guard{workers};
        workers.reserve(static_cast<size_t>(eff_threads));
        const int64_t chunk = n_nodes / eff_threads;
        const int64_t rem = n_nodes % eff_threads;
        int64_t begin = 0;
        for (int64_t t = 0; t < eff_threads; ++t) {
            const int64_t end = begin + chunk + (t < rem ? 1 : 0);
            workers.emplace_back(
                eval_csg_range,
                sdf, dtype, ny, nz, origin, spacing,
                prep_sleeves.data(), prep_sleeves.size(),
                prep_windows.data(), prep_windows.size(),
                sq_safe, begin, end
            );
            begin = end;
        }
        return 0;
    } catch (...) {
        return 7;
    }
}

}  // extern "C"
