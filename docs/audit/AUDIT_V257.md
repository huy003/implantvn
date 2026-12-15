# AUDIT-V257 · Kiểm toán chéo hình học Wave 7 · 16/12/2026
## Kết luận
VERDICT: FAIL

**Chặn merge.** R-1 và R-4 vẫn cho `ESTIMATED` sai với preset gốc. R-2 còn nhận bool lẫn số. R-5 còn phụ thuộc PCA và thứ tự điểm.
Không thấy mão tự cắt được trả về hay xuyên thật bị báo hở trong các probe. Một số phép đo xuyên nông dừng với `CrownError`.
Kiểm độc lập `team/AUDIT-V257@03765ff` so với `689631e`, theo §3 mô-đun 2 và 4 của `carbon_round2_deep_geometry.md`.
`git diff 689631e..03765ff --stat` gồm `ivn/{reg_auto,crown}.py`, test V2-57 và `V2-57_DONE.md`, tổng 4 tệp +1410/−103. Merge-base với `main` là `689631e`.

## Đăng ký · phản ví dụ trên đường gọi thật
- **R-1 (P0)** · `reg_auto.py:297–308,757,853,923,1017–1020`. Với 4/14 răng, 960/3360 = 0,285714 < 0,50. Pháp tuyến hợp lệ hay đảo ở 10 răng xa đều cho `UNKNOWN`, phủ cục bộ 1. Đặt 2400 pháp tuyến xa bằng 0 thì `_pts_nrm` xóa cả tọa độ trước QC. Mẫu số còn 960, phủ 1, `ESTIMATED`, kể cả bỏ các đối số tooth_id. Nên từ chối dữ liệu thiếu hướng hoặc giữ các điểm đó trong mẫu số.
- Đối chứng `_measure` dùng mẫu số toàn bộ điểm **được truyền vào** (665–684). Mảnh 1/14 và IOS treo 13/14 lần lượt cho coverage và overlap 0,071429, cục bộ 1. Đảo toàn bộ pháp tuyến, cố định sign=+1 cho cả hai bằng 0. API chọn −1, coverage vẫn 0,071429, `UNKNOWN`.
- Khi 10 răng xa chỉ còn 48 điểm/răng, cả 14 răng cùng kích thước, pháp tuyến hợp lệ, coverage theo điểm = 960/1440 = 0,666667, `effective_target_coverage` = 0,207849. Cổng chỉ dùng số đầu, cho `ESTIMATED`. Độ phủ theo điểm nhạy với mật độ mẫu.
- **R-2 (P0) / R-6 (P2)** · `102–118,203–208`. Cả hai hàm `_aff` và `teeth_surface_from_mask` trả `AutoRegError` 16/16 lần với I bool, NaN, Inf, det 0/−1, tỷ số SV 1e−9/1e−10 và hàng [9,8,7,6]. Không rò `LinAlgError`. Còn lỗi kiểu hỗn hợp, `A=np.eye(4).tolist()` rồi `A[0][3]=True` được `np.asarray` đổi thành 1. Với `A[1][1]=True` thêm vào, tâm mẫu dịch đúng +1 mm theo X (mask 5×11×11, bật `[2,2:-2,2:-2]`, preset gốc). Kiểm kiểu từng phần tử trước khi ép kiểu.
- **R-3 (P1)** · Mask bool (7,49,61), bật `[3,4:-4,5:-5]`, spacing (0,2 / 0,2 / 2) mm, sigma 1,2 voxel, ô 0,4 mm. Kỳ vọng và đo được Z = 5..7 mm, 546 điểm mỗi phía ±Z (|nz|>0,5), 1372→1372, sai số vị trí cực đại 1,14e−13 mm.
- **R-4 (P1)** · `944–965` chỉ quay quanh ba trục PCA. Mẫu 242 đỉnh bên dưới có nghiệm thứ hai quay 2π/k quanh Q·Z. `_measure` cho coverage 1 ở nghiệm này (trục quay đi qua gốc). Khi σZ = σX, cả 6/6 lượt C3/C4/C6 với Q = I hoặc R trả `ESTIMATED`, mirror_ratio 0,661–0,752. Khi bỏ dòng `p[:,2] *= ...` và thêm k=2, C2/C3/C4/C6 tại R đều bị chặn đúng do đối xứng. Mảnh 360 đỉnh đối xứng gương cùng góc tư hàm bị chặn với mirror_ratio 1.
- **R-4, hộp cắt** · `807–832` chọn dấu theo Z thế giới khi hai phía gần cân bằng. Dùng v,f của ellipsoid dưới đây, đích ghép v, v+12Z, v[:120]−12Z với pháp tuyến tương ứng. Tâm FDI 14–17 cùng Z=0, XY = (−8,1),(−3,−2),(3,−1),(7,2). Quay đồng thời Rx(π) làm `crop_points` 480→360. FDI (16,11,21,26) giữ 480→480. Cả hai vẫn QC toàn đích 600 điểm, coverage 0,4, `UNKNOWN`.
- **R-5 (P2)** · `311–360`. X = `default_rng(257).normal(size=(2000,3))*[4,2,1]`. Lấy 500 điểm, khởi tạo lại RNG 257 mỗi lượt. Chỉ số chung khi dời cứng / nhân 7 / hoán vị seed 258 rồi ánh xạ ngược là 500/500/183. Với `U=svd(X-X.mean(0),full_matrices=False)[0]` và `U*[10,10+1e-13,3]` còn 216/500/178. SVD không cố định cơ sở khi gần đồng trị, `unique(return_index=True)` lấy điểm đầu ô.

### Tái hiện R-1 rồi R-4 bằng cùng preset (Python, từ gốc worktree)
```python
import sys, numpy as np
from scipy.spatial import ConvexHull, cKDTree
from ivn.frames import assert_rigid
from ivn import reg, reg_auto as ra
sys.path.insert(0, "slicer/ImplantVN")
from ImplantVNLib.logic.reg_step import load_registration_preset
pr = load_registration_preset()
def run(v, f, d, n, **kw):
    return ra.propose_ios_to_cbct(v, f, d, n, config=ra.AutoRegConfig(**pr.auto["config"]),
        gates=pr.registration, stability=pr.stability,
        triplet_params={**pr.triplet, **pr.auto["triplet_overrides"]}, **kw)
x = np.random.default_rng(257).normal(size=(240,3))
v = x / np.linalg.norm(x,axis=1)[:,None] * [2.4,1.8,2]
h = ConvexHull(v)
f = h.simplices.copy()
i,j,k = v[f].transpose(1,0,2)
flip = (np.cross(j-i,k-i)*h.equations[:,:3]).sum(1)<0
f[flip] = f[flip,::-1]
u = np.linspace(-1.4,1.4,14)
p = np.c_[40*np.sin(u),32*np.cos(u),np.zeros(14)]
p[:4,2] = [0,2,-2,1]
d = np.vstack([v+c for c in p])
F = np.vstack([f+240*j for j in range(14)])
n = reg._compute_vertex_normals(d,F)
tc = reg.ToothCenters((17,16,15,14),p[:4])
for valid in (True,False):
    if not valid: n[960:] = 0
    out = run(d[:960],F[:4*len(f)],d,n,teeth_ios=tc,teeth_cbct=tc,tooth_jaw="upper")
    print(out.status, out.metrics["target_points"], out.metrics["target_coverage"])
from scipy.spatial.transform import Rotation
R = Rotation.from_rotvec([.73,-.46,1.27]).as_matrix()
for k in (3,4,6):
    radii = [4,3,4.2,3.1,3.9,2.8,3.4,2.4,2.6,2]
    p = [[r*np.cos(a),r*np.sin(a),z] for z,b in zip(np.linspace(-4,4,10),radii)
         for a in np.arange(24)*2*np.pi/24 for r in [b*(1+.32*np.cos(k*a+.51*z))]]
    p = np.array(p+[[0,0,-4],[0,0,4]])
    p[:,2] *= p[:,0].std()/p[:,2].std()
    f = []
    for j in range(216):
        l = j+1 if j%24!=23 else j-23
        f.extend([[j,l,l+24],[j,l+24,j+24]])
    for j in range(24):
        l = (j+1)%24
        f.extend([[240,l,j],[241,216+j,216+l]])
    f = np.array(f)
    shot = np.c_[np.eye(242,352),np.tile(np.eye(3).ravel(),(242,1))]
    for Q in (np.eye(3),R):
        v = p@Q.T
        alt = np.eye(4)
        alt[:3,:3] = Q@Rotation.from_rotvec([0,0,2*np.pi/k]).as_matrix()@Q.T
        assert_rigid(alt)
        n = reg._compute_vertex_normals(v,f)
        m = ra._measure(alt,v,n,cKDTree(v),v,n,1.,ra.AutoRegConfig(**pr.auto["config"]),{})
        assert m["target_coverage"] == m["overlap_fraction"] == 1
        out = run(v,f,v,n,scanbody=ra.ScanbodyFeatures(f,shot,shot,.1))
        print(k,out.status,out.metrics["mirror_ratio"],out.metrics["target_coverage"])
```

## Mão · probe giải tích độc lập (mm)
| Mục | Kỳ vọng và số đo |
|---|---|
| C-1 P0 · 2387–2408 | Năm vòng vuông (Z, nửa cạnh) = `(0,3), (1,3), (1.35,w), (1.8,3.45), (6,3.45)` với w=0,65 hoặc 1,70, cổ cố định Z=1, ramp 0,65. Ép 0,85/0,90/0,975 tạo 12 cặp tự cắt mỗi mẫu dù thể tích dương, 6/6 bị `CrownError`. Ép 0,15/0,75 trả 4/4 `ESTIMATED`, kiểm lại `self_intersections(check_patch=True)` = 0, V ≥ 237,22 mm³. |
| C-2 P0 · 765–771,1578–1634 | A=[0,10]³, B=[10−d,20]×J² với J=[2,8],[0,10],[−2,5]. Chín d từ 1e−9 tới 1e−6 gồm hai phía ±1 ULP của 1e−8. `contact_tolerance_mm=0`, 27/27 xuyên, max sai số 8,28e−16. |
| C-2 / C-4 · giới hạn | Sau R,t tại d=1e−9 và 1e−6, 6/6 hộp trên hết ngân sách, có cận dưới dương và ném `CrownError`. Ví dụ J=[2,8], d=1e−9, khoảng `[1.00027e-9, 8.85468e-4]`. Hộp cạnh phân biệt (10,11,12) và (9+d,6,7) cùng phép dời phát hiện cả hai, sai số <1e−13. |
| C-3 P1 · 2272–2356 | `mesiodistal_lps=None`, 10 phép quay `Rotation.random(10,random_state=257)`, mỗi quay thử 1 và 2 răng kề có chân sâu. Mode 1 dịch 0,11, trôi dọc ≤4,86e−17. Mode 2 co 0,02962749. Độ lệch đỉnh ≤1,61e−13. Trục tường minh song song bị chặn 20/20. |
| C-4 P1 · 1069–1348 | Ép riêng `_BNB_MAX_ITERS` hoặc `_BNB_MAX_DEPTH` bằng 0, `stop_on_contact=False`, cả hai ném `CrownError` với khoảng `[0.967358, 1.92538]`. 72 cặp hộp seed 257 (36 ngẫu nhiên, 18 song song, 18 đối mặt), đo cả hai chiều. 140/144 độ sâu dương, 0 bỏ sót, sai lệch đo trừ chuẩn từ −4,975e−5 tới +1,38e−13 trong dung sai 5e−5. |
| C-5 P2 · 373–416 | Hai hộp dính một đỉnh (χ=3, 1 đỉnh phi đa tạp, V=2) và xuyến 24×12 (χ=0, V=55,905) đều bị `CrownError`. |
| C-6 P2 · 2003–2078,2119–2221 | Lăng trụ U có rãnh rộng 4, sâu 4, hộp rộng 2 đặt trong rãnh. Nghiêng 0/1e−12/2e−12/1e−10/1e−8 rad, khe 0, 1e−12…1e−8 theo thập kỷ. 30/30 đúng dấu và khe, tiếp tuyến cho 0. Xuyên 1e−9 thì `_overlaps=True` 5/5, API độ sâu ném `CrownError` do hết ngân sách. |

Chuẩn C-4 độc lập với OBB và dual convex. Trên từng tam giác nguồn tối đa hóa z với tọa độ barycentric không âm, tổng 1 và |xᵢ|+z≤hᵢ trong hộp đích nửa cạnh h. Duyệt các đỉnh miền ràng buộc, lấy max với 0. Không dùng độ xuyên SAT làm đáp án.

## Kiểm chứng và phạm vi
- `PYTHONPATH=$PWD`, cả Python 3.14.6 và PythonSlicer 3.9.10 đã assert `ivn.__file__=/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V257/ivn/__init__.py`. Probe và pytest qua `resource_guard.py --kind python --wait`, một luồng, VTK Sequential.
- `tests/test_crown.py` vắng tại 03765ff, gọi đủ 6 đường dẫn dừng collection (exit 4). Chạy lại `test_v2_57_reg_auto_and_crown_p0_p1.py`, `test_reg_auto.py`, `contracts/test_wp08_crown.py`, `test_audit_v202.py` và `test_audit_v202r.py` đạt **255 passed, 1 skipped, 4 warnings** trong 39,04 s. Test VTK bỏ qua trong venv, chạy riêng phép carve trong PythonSlicer nhận `CrownTiBaseError` đúng nhánh cho phép.
- `test_crown_extra.py` 19 pass. Riêng `test_audit_a1134.py::test_vertex_joined_shells_keep_hidden_overlap` fail do dòng 67 cố ý đổi đỉnh 8→6, `_mesh_query` ném `CrownEvalError` trước `_overlaps`. C-5 đúng. Lead cần đổi kỳ vọng cho lưới lỗi và giữ phép kiểm chồng với hai vỏ tách rời (đã thử tách 0,01 mỗi trục, True cả hai chiều).
- `AST_39_OK` cả 3 tệp Python trong diff. `check_portability.py` 0 lỗi, `check_windows_readiness.py` 257 tệp 0 phát hiện, `check_wp_gate.py --repo "$PWD" --wp V2-57 --base main` OK.
- **REAL_CASES** · PythonSlicer headless 24,34 s, `LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1`. R từ rotvec (0,73 / −0,46 / 1,27) rad, t=(600,0,800) mm. Mask thật, `_measure` với 10% điểm gần khe nhất. Mão ảo 8×9×7 và hai răng kề mô phỏng tại `find_arch_site` từng ca. Không chạy GUI, ICP toàn ca, toàn bộ pytest hay nghiệm thu lâm sàng.

| Ca | Điểm trước→sau, max sai số (mm) | Phủ toàn / cục bộ trước và sau | Mode 2 trước và sau, sai số đỉnh (mm) |
|---|---|---|---|
| real_lower | 66776→66776, 1,63e−13 | 0,112600 / 0,766932 | 6 bước, co 0,02962749, 2,55e−13 |
| real_upper | 44731→44731, 1,63e−13 | 0,116295 / 0,699382 | 6 bước, co 0,02962749, 1,61e−13 |

Cả bốn mão có 0 cặp tự giao, V=433,064 mm³. Hai độ phủ toàn đều dưới 0,50.

## Nguồn đối chiếu
- **BSR_READ** · `~/Desktop/blue/x/kb/findings/{R_B_verification,R_G2_crown_bottom_L3}.md`, `x/tech/functions.sqlite` (EXE 140b88580/140939380/140b6f660, CAD 180105200/180106b10/180108510), `x/tools/output/BlueSkyPlan_Anatomy/report.json`, `01_Original_Archive-004.7z` → `BlueSkyPlan/BlueSkyPlan4/wizard.xml` (Automatic Model Alignment → Position Crowns).
- **OSS_READ** · `~/Desktop/implant/opensource/` gồm `Dental-CBCT-Viewer/src/core/registration.ts`, `DentCraft/crates/dentcraft-design/src/{contacts,crown}.rs` và `CrownBench/evaluators.py`.
- **BSR_VS_OSS** · BSR dùng tỷ lệ khớp m/N và bước co 0,005. Viewer đối chiếu phép dời cứng, DentCraft kiểm chuyển vị và dấu theo pháp tuyến, CrownBench tính trên mẫu. Dùng nghiệm đối xứng và cực trị trên tam giác để kiểm riêng các giới hạn của phép lấy mẫu.
