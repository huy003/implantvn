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
constexpr double kBoundPadFactor = 64.0 * kEps;
constexpr double kMinSqSafeMaxDist = 1e-150;
constexpr double kMaxSqSafeMaxDist = 1e150;
constexpr int64_t kMaxFaces = 1LL << 30;
constexpr int64_t kParallelMinQueries = 4096;
constexpr int kMaxStackDepth = 128;

struct alignas(64) BvhNode {
    double min_x;
    double min_y;
    double min_z;
    double max_x;
    double max_y;
    double max_z;
    uint32_t first;  // Leaf: offset in tris[]; Interior: left child index (right = first + 1).
    uint32_t count;  // Leaf: triangle count (1..kLeafSize); Interior: 0.
};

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
    uint32_t node_idx;
    double dist_sq;
};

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

// Exact squared Euclidean distance from point (px, py, pz) to closed triangle tri.
// Uses Ericson (RTCD 5.1.5) Voronoi regions in local vertex coordinates with a
// scale-independent cross-product roundoff guard for degenerate/collinear/sliver triangles.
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

    const double bcx = tri.cx - tri.bx;
    const double bcy = tri.cy - tri.by;
    const double bcz = tri.cz - tri.bz;

    const double ab2 = dot3(abx, aby, abz, abx, aby, abz);
    const double ac2 = dot3(acx, acy, acz, acx, acy, acz);
    const double bc2 = dot3(bcx, bcy, bcz, bcx, bcy, bcz);
    const double max_edge2 = std::max(ab2, std::max(ac2, bc2));

    const double nx = aby * acz - abz * acy;
    const double ny = abz * acx - abx * acz;
    const double nz = abx * acy - aby * acx;
    const double n2 = dot3(nx, ny, nz, nx, ny, nz);

    const double thresh = kCrossRoundoff * max_edge2;
    const double thresh2 = thresh * thresh;
    if (!(n2 > thresh2) || !std::isfinite(n2) || !std::isfinite(max_edge2)) {
        return min_edge_dist_sq(px, py, pz, tri);
    }

    const double apx = px - tri.ax;
    const double apy = py - tri.ay;
    const double apz = pz - tri.az;
    const double d1 = dot3(abx, aby, abz, apx, apy, apz);
    const double d2 = dot3(acx, acy, acz, apx, apy, apz);
    if (d1 <= 0.0 && d2 <= 0.0) {
        return dot3(apx, apy, apz, apx, apy, apz);
    }

    const double bpx = px - tri.bx;
    const double bpy = py - tri.by;
    const double bpz = pz - tri.bz;
    const double d3 = dot3(abx, aby, abz, bpx, bpy, bpz);
    const double d4 = dot3(acx, acy, acz, bpx, bpy, bpz);
    if (d3 >= 0.0 && d4 <= d3) {
        return dot3(bpx, bpy, bpz, bpx, bpy, bpz);
    }

    const double vc = d1 * d4 - d3 * d2;
    if (vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0) {
        return clamped_edge_residual_sq(apx, apy, apz, abx, aby, abz, d1, d1 - d3);
    }

    const double cpx = px - tri.cx;
    const double cpy = py - tri.cy;
    const double cpz = pz - tri.cz;
    const double d5 = dot3(abx, aby, abz, cpx, cpy, cpz);
    const double d6 = dot3(acx, acy, acz, cpx, cpy, cpz);
    if (d6 >= 0.0 && d5 <= d6) {
        return dot3(cpx, cpy, cpz, cpx, cpy, cpz);
    }

    const double vb = d5 * d2 - d1 * d6;
    if (vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0) {
        return clamped_edge_residual_sq(apx, apy, apz, acx, acy, acz, d2, d2 - d6);
    }

    const double va = d3 * d6 - d5 * d4;
    const double d43 = d4 - d3;
    const double d56 = d5 - d6;
    if (va <= 0.0 && d43 >= 0.0 && d56 >= 0.0) {
        return clamped_edge_residual_sq(bpx, bpy, bpz, bcx, bcy, bcz, d43, d43 + d56);
    }

    const double bary_sum = va + vb + vc;
    if (!(bary_sum > 0.0) || !std::isfinite(bary_sum)) {
        return min_edge_dist_sq(px, py, pz, tri);
    }

    // Interior projection: compute exact signed normal distance directly to avoid
    // barycentric reconstruction cancellation on skinny triangles.
    const double n_len = std::sqrt(n2);
    const double h = dot3(apx, apy, apz, nx, ny, nz) / n_len;
    const double dist_sq = h * h;
    if (!std::isfinite(dist_sq)) {
        return min_edge_dist_sq(px, py, pz, tri);
    }
    return dist_sq;
}

inline double aabb_dist_sq(const BvhNode& node, double px, double py, double pz) noexcept {
    const double dx = std::max(0.0, std::max(node.min_x - px, px - node.max_x));
    const double dy = std::max(0.0, std::max(node.min_y - py, py - node.max_y));
    const double dz = std::max(0.0, std::max(node.min_z - pz, pz - node.max_z));
    return dx * dx + dy * dy + dz * dz;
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
        b.cx = (b.min_x + b.max_x) * 0.5;
        b.cy = (b.min_y + b.max_y) * 0.5;
        b.cz = (b.min_z + b.max_z) * 0.5;
        boxes[i] = b;
        order[i] = i;
    }

    nodes.clear();
    nodes.reserve(static_cast<size_t>(n_faces));
    nodes.push_back(BvhNode{0, 0, 0, 0, 0, 0, 0, 0});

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

        const double ex = cmax_x - cmin_x;
        const double ey = cmax_y - cmin_y;
        const double ez = cmax_z - cmin_z;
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
            if (cl != cr) return cl < cr;
            return lhs < rhs;
        };
        std::nth_element(
            order.begin() + task.start,
            order.begin() + mid,
            order.begin() + task.end,
            cmp
        );

        const uint32_t left_idx = static_cast<uint32_t>(nodes.size());
        nodes[task.node_idx].first = left_idx;
        nodes[task.node_idx].count = 0;
        nodes.push_back(BvhNode{0, 0, 0, 0, 0, 0, 0, 0});
        nodes.push_back(BvhNode{0, 0, 0, 0, 0, 0, 0, 0});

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
        stack[sp++] = StackItem{0, root_d2};

        while (sp > 0) {
            const StackItem item = stack[--sp];
            if (std::isfinite(best_d2) && item.dist_sq >= best_d2) {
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
                    stack[sp++] = StackItem{right_idx, d_right};
                    stack[sp++] = StackItem{left_idx, d_left};
                } else {
                    stack[sp++] = StackItem{left_idx, d_left};
                    stack[sp++] = StackItem{right_idx, d_right};
                }
            } else if (push_left) {
                stack[sp++] = StackItem{left_idx, d_left};
            } else if (push_right) {
                stack[sp++] = StackItem{right_idx, d_right};
            }
        }

        double dist = std::isfinite(best_d2) ? std::sqrt(best_d2) : max_dist;
        if (!(dist < max_dist)) {
            dist = max_dist;
        }
        out_dist[q] = dist;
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

    const size_t n_q_vals = static_cast<size_t>(n_queries) * 3;
    for (size_t i = 0; i < n_q_vals; ++i) {
        if (!std::isfinite(queries[i])) {
            return 6;
        }
    }

    if (n_queries == 0) {
        return 0;
    }

    try {
        std::vector<BvhNode> nodes;
        std::vector<Tri> tris;
        build_bvh(vertices, faces, static_cast<uint32_t>(n_faces), nodes, tris);

        const bool sq_safe = (max_dist >= kMinSqSafeMaxDist) && (max_dist <= kMaxSqSafeMaxDist);
        const double init_best_d2 = sq_safe
            ? (max_dist * max_dist)
            : std::numeric_limits<double>::infinity();

        int64_t eff_threads = n_threads;
        if (eff_threads == 0) {
            const unsigned hw = std::thread::hardware_concurrency();
            eff_threads = (hw > 0) ? static_cast<int64_t>(hw) : 1;
        }
        if (n_queries < kParallelMinQueries && n_threads == 0) {
            eff_threads = 1;
        }
        if (eff_threads > n_queries) {
            eff_threads = n_queries;
        }

        if (eff_threads <= 1) {
            query_range(
                nodes.data(), tris.data(), queries,
                0, n_queries, max_dist, init_best_d2, out_dist
            );
            return 0;
        }

        const BvhNode* nodes_ptr = nodes.data();
        const Tri* tris_ptr = tris.data();
        std::vector<std::thread> workers;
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
        for (std::thread& w : workers) {
            w.join();
        }
        return 0;
    } catch (...) {
        return 8;
    }
}
