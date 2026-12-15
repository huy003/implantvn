VERDICT: PASS (0 P0, 0 P1, 4 P2)

# AUDIT-V252 — Kiểm chéo độc lập khác hãng WP V2-52 (Wave 6, 6 lỗi P1 hình học CAD lõi)

- **Auditor:** Claude Opus (Anthropic), kiểm chéo khác hãng cho bản code của Google `Gemini 4 Neon Extra`.
- **Ngày:** 2026-12-16 · **Worktree / nhánh:** `implantvn-team-wt/AUDIT-V252` (`team/AUDIT-V252`, tách từ `team/V2-52`).
- **Commit được kiểm:** `c95c9bd` (nền `74129d4`). `main` hiện tại `3e55b01` (đã có thêm V2-43, không đụng 5 tệp của V2-52).
- **Mergeability:** `git merge-tree --write-tree main HEAD` → `6e39a5da413152c5fd26bb4c1f3faf9ab57f0f60`, exit 0, không có xung đột.
- **Mức kiểm chứng:** synthetic + probe đối kháng ngoài pytest (oracle `Fraction`/giải tích/brute-force) + `PythonSlicer 3.9.10` trên 2 ca mẫu `real_lower`/`real_upper` (kit mô phỏng). **Chưa** chạy trên máy trạm Windows, **chưa** nghiệm thu lâm sàng.
- **`import ivn`:** `.venv` Python 3.14.6 và `PythonSlicer` 3.9.10 đều trỏ đúng `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V252/ivn/__init__.py`.
- Auditor không sửa code hay test. Commit duy nhất là tệp này.

## 1. Phạm vi diff (`74129d4..HEAD`)

```
 ivn/bridge.py                                      |  21 +
 ivn/drill_protocol.py                              |  64 +-
 ivn/multi_implant.py                               | 145 ++++-
 outputs/agent_mailbox/to_claude/V2-52_DONE.md      |  17 +
 tests/test_v2_52_geometry_p1_bridge_multi_drill.py | 717 +++++++++++++++++++++
 5 files changed, 936 insertions(+), 28 deletions(-)
```
Đúng 5 tệp trong phạm vi. `git diff --stat 74129d4..HEAD -- config tests/contracts ivn/frames.py ivn/geom ivn/review.py ivn/report_guard.py` trả về **rỗng**. Diff không đụng G1–G3, `config/` hay `tests/contracts/`.

## 2. Tóm tắt phát hiện

| ID | Mức | Bản vá | Mô tả ngắn |
|---|---|---|---|
| — | P0 | — | Không có |
| — | P1 | — | Không có. Cả 6 bản vá đều đứng vững trước phản ví dụ |
| P2-1 | P2 | D-2 | Mũi dài hơn tổng **+1 ULP** vẫn qua `build_drilling_sequence` với "cổ ảo" `2e-15..3e-15 mm`. Lưới khoan sau đó chặn nhưng báo sai lý do |
| P2-2 | P2 | M-2/D-2 | Lệch cỡ ULP giữa tổng thập phân chính xác và `drill_depth_mm` (dung sai `_FIT_TOL_MM=1e-9`). Hai đường có thể chọn mũi khác nhau |
| P2-3 | P2 | M-3 | Lấy max độ xuyên theo từng cặp là **cận dưới** của độ xuyên khối hợp sleeve nhưng vẫn gắn nhãn `exact`. Nhãn `LOWER_BOUND` bị dùng lại với nghĩa "độ xuyên" |
| P2-4 | P2 | B-1 | Ngữ nghĩa "pháp tuyến tam giác gần nhất" (kế thừa `_sample_wall`, khớp DentCraft) bỏ sót mặt xa hơn có ngưỡng cao hơn. Một `ThicknessProfile` dùng chung cho bridge nhiều trụ |

Cả 4 P2 đều **không phải hồi quy** do V2-52 gây ra. Không P2 nào mở đường cho một ca không an toàn được báo "an toàn": collision vẫn bị chặn, và cổ ảo bị chặn ở bước dựng lưới.

## 3. Phản ví dụ độc lập (ngoài pytest)

Các script nằm ngoài repo, không commit. Số liệu dưới đây trích nguyên văn từ log.

### B-1 — `_check_relieved_profile` (`ivn/bridge.py`)
Oracle: mỗi cấu hình dựng 2 lần, một lần bằng code thật và một lần bằng **mutant** (thay `_check_relieved_profile` bằng hàm rỗng). Sau đó tính lại quyết định từng mẫu trên lưới trả về bằng khoảng cách điểm–tam giác brute-force (không dùng `_mesh_query`/BVH). Khi có tie, chọn ngưỡng khắt khe nhất.
- **Quét `gap_mm`**, profile `(1.8,1.8,1.8)`, thành 2.0 mm: `0.05/0.1/0.15/0.19` → PASS (biên +0.15/+0.10/+0.05/+0.01). `0.2/0.21/0.25/0.5/0.79` → `REJECT(Insufficient wall after cement relief)` trong khi mutant `PASS`, nghĩa là chính check mới quyết định. Ở `gap=0.2` (biên thập phân đúng, `wall=1.8000`) bản vá **fail-closed**. `0.81` → cả hai cùng REJECT do kiểm vô hướng (`1.19 < 1.2`).
- **`ThicknessProfile` tùy biến, tie 4 mặt (đảo ưu tiên khi wall>occlusal):** `(1.2,1.9,1.3)` và `(1.2,1.3,1.9)` với `gap=0.15` → REJECT (oracle `-0.0500`), mutant PASS. `(1.2,1.3,1.3)` và `(2.5,1.3,1.3)` → PASS (`+0.5500`).
- **SO(3)/SE(3):** pose seed 0, 11 (`t=(120,-85,60)`) và 52 (`t=(-3e3,2e3,4e3)`), mỗi pose × `gap ∈ {0.1, 0.14, 0.25}`. Quyết định giống hệt nhau: PASS `+0.0500`, PASS `+0.0100`, REJECT `-0.1000`. `wall` = `1.5000/1.4600/1.3500` ở cả 3 pose.
- **Nhịp bất đối xứng + mẫu sát đầu nối:** `xs=(-6,0,6)`, `(-6,0.5,7)` và `(-6.5,-0.5,6)`. Mẫu tại đầu nối cách bề mặt `1.4575 mm`: `gap=0.05` → PASS `+0.1075`, `gap=0.1` với profile `1.35` → PASS `+0.0075`, `gap=0.2` với profile `1.3` → REJECT `-0.0425` (mutant PASS). Kết quả như nhau ở cả 3 bố cục.
- **Tổng:** 33 cấu hình, **33/33 khớp oracle**, 0 từ chối nhầm. 15 trường hợp bị chặn **chỉ** nhờ check mới.

### M-1 — `_seg_seg_dist` / `_capsule_lower_bound`
Oracle độc lập: QP lồi hữu tỉ chính xác trên `[0,1]²` (`Fraction`) với đầu mút float thật, căn bậc hai bằng `isqrt` độ chính xác 60 chữ số. Tổng 620 cặp: trùng nhau, trùng ngược chiều, cộng tuyến chồng/tách, song song lệch `1e-9`, đoạn độ dài 0 (một hoặc cả hai), chữ T, chữ X, cặp cắt nhau chính xác dyadic với `θ` tới `2^-45`, quét `θ=1e-12..1e-4` × `L=10/20/1000` × SE(3) `t=1e4/1e5`, cùng 400 cặp gần song song cắt nhau ngẫu nhiên tại tọa độ `±1e4`.
```
NEW max overestimate (computed-exact) = 1.174e-13 mm  [sweep th=1e-09 L=1000 SE3 t=10000]
NEW max underestimate                = -2.138e-14 mm  [sweep th=1e-04 L=1000 SE3 t=100000]
OLD max overestimate                 = 5.000e-05 mm  [sweep th=1e-07 L=1000 SE3 t=10000]
dyadic exact-intersection cases: 56  max new = 0.0
```
Đoạn suy biến độ dài 0: bản mới đúng (`exact=2.06155 new=2.06155`). Bản cũ chia cho 0 (`nan`).
`_capsule_lower_bound`: 90 cặp trục cắt nhau, `θ=1e-12..1e-3`, `T` tới `5e4` (`COORD_MAX_MM=1e5` chặn `1e5`):
```
capsule cases=90; positive LB while GJK overlap = 0; max (LB - exact_capsule) = 2.563e-12 [th=1e-06 L=1000 T=50000]
```
Độ lệch `2.6e-12 mm` đến từ việc oracle làm tròn đầu mút ở tọa độ tuyệt đối 5e4. Con số này nhỏ hơn `CONTACT_TOL_MM=1e-6` khoảng 6 bậc. Không có cận dương giả khi khối cắt/chồng.

### M-2 — `_exact_drill_depth`
- **Lưới thập phân** `offset∈[0,3.0] × height∈[2,6] × lip∈{None,0.1..1.9} × tip∈[0,1.5]`: 24 695 tổ hợp có tổng IEEE lệch khỏi giá trị thập phân (`float-rounds-up=11503`, `float-rounds-down=13192`). Ở cả ba mốc `exact`/`-1 ULP`/`+1 ULP`, kết quả **đúng 24695, sai 0**.
- `10+0.1+0.2` (float `10.299999999999999`): `L=10.3` → `selected total=10.3 spare=0.0`. `L=10.299999999999999` → `no_fit`. `L=10.300000000000002` → `selected spare=2e-15`.
- `10+0.1+2.2+0.3+0.4` (float `13.000000000000002`) → `selected sel=13.0 total=13.0 spare=0.0`.
- Đầu vào xấu: `NaN`, `Inf`, `True`, số âm ở kit length, tip và sleeve đều bị chặn bằng `GuideError` khi dựng đối tượng. `plan.length_mm` `NaN`/`Inf`/`True`/`-10` bị chặn bằng `DecisionError`. Nếu cố ghi đè frozen dataclass để nhét `NaN` (không có trong đường chạy thật) → `ValueError: Invalid literal for Fraction: 'nan'`. Vẫn fail-closed, nhưng là lỗi Python thô thay vì lỗi miền.

### M-3 — `_worst_sleeve_contact`
- **Tổ hợp tổng hợp**, chạy mọi hoán vị: kết quả không phụ thuộc thứ tự (`order-invariant=True`) ở cả 6 kịch bản. `None + positive lip` → `(True, 2.05, 'conservative_lower_bound')`: nhãn `LOWER_BOUND` **không bị nuốt**. `None + touch 0` → `(True, None, 'exact')`: `None` không bị biến thành 0. `LB-touch(None) + positive` → `0.05 LOWER_BOUND`.
- **Hình học thật** qua `check_common_insertion_path`, 3 pose (gồm `t=(1e4,-1e4,5e3)`):
  - chỉ lip xuyên, thân không chạm, `x2=7.0` → độ xuyên `1.0`. Ở 1 pose GJK đình trệ tại tiếp xúc thân–lip nên nhãn chuyển `conservative_lower_bound`; độ xuyên vẫn đúng.
  - `x2=7.5`, `lip_h=2` → `0.5`.
  - cả thân lẫn lip xuyên sâu, `x2=3.0` → `3.0`. Đúng giải tích: thân `min(6-3,4)=3`, lip `min(8-3, lip_h)`.
  - thân `0.05`, không lip → `0.05`.
  - Cả 5 trường hợp đều `compatible=False` và có `sleeve_collision`.
- **Ép EPA trả `None` ở cặp thân–thân** (monkeypatch) trong khi lip xuyên sâu: `compatible=False sleeve_collision=True depth=3.0 exactness=conservative_lower_bound note='giải tích (hai trụ song trục); EPA forced None'`.

### D-1 — dây cung đa giác (PA-A)
Thử 4 cữ (`A5 D9 m2`, `A5 D10 m2`, `A3.1 D7.3 m2.1`, `A4 D14 m5`) × 12 góc mở (`1e-6°, 1, 5, 10, 45, 90, 180, 270, 300, 350, 359, 359.9°`) × `seg ∈ {3,4,8,16,32,64,128}` × 3 bước khoan, tổng 1008 ca. So với dự đoán giải tích độc lập cho đủ 5 điều kiện (mũi, ống, `(D/2)cos ≤ A/2`, `0.995m`, `0.01 mm`). Thành mỏng nhất cũng được đo lại trực tiếp từ đỉnh lưới, bằng hiệu bán kính tại trung điểm cạnh trong/ngoài:
```
D-1 cases=1008; decision mismatches vs analytic=0; max |chord_wall_mm - analytic|=8.882e-16; max |mesh-measured min wall - chord_wall_mm|=5.773e-15
A5 D9 m2 op90 seg=32: chord_wall_mm=1.9945809133573804 analytic=1.9945809133573804 mesh-measured=1.9945809133573769
A5 D9 m2 op90 seg=64: chord_wall_mm=1.998644769176699 analytic=1.998644769176699 mesh-measured=1.9986447691766962
seg=3: REJECT cw=1.41421 · seg=4: REJECT cw=1.66294 · seg=8: REJECT cw=1.91388 · seg=16: REJECT cw=1.97835
```
`dtheta = (360°-opening)/seg` đúng ở mọi góc mở từ `1e-6°` tới `359.9°`. Góc mở `360/720` → `GuideError` (`_check_stop`). `0/-10/NaN` → `GuideError` (`_num`).
Bảng chấp nhận theo `seg` với cữ `A5 D9 m2`: `seg32/64/128` được chấp nhận ở mọi góc mở. Ranh giới cần biết: với `m=2.1`, khi cung gần đủ 360° (`opening ≤ 1°`), `seg=32` bị **chặn** vì vượt trần tuyệt đối 0.01 mm (`2.1·(1-cos 5.625°)=0.0101`). Đúng hợp đồng PA-A; đường chạy thật dùng mặc định `seg=64` nên PASS.

### D-2 — so sánh thập phân chính xác
- **`D ≥ A+2m`** trên lưới `A∈[2.00,5.00]`, `m∈[0.05,2.50]`, tổng 3050 tổ hợp: `old float false-reject=270, old float accept(-1ULP)=274; NEW wrong=0`. Mốc `D` đúng → PASS, `-1 ULP` → REJECT, `+1 ULP` → PASS.
- **`working_length > total`**: 150 tổ hợp ngẫu nhiên có làm tròn IEEE (`up=79, down=71`). Vai phẳng `L=total` → REJECT, `-1 ULP` → REJECT, `+1 mm` → `collar_height_mm == 1.0` đúng. Sai 0. Gọi lại `DrillingSequence.validate()` vẫn ổn định. Vai phẳng không còn sinh cổ ảo `1.776e-15`. Riêng `+1 ULP`, xem P2-1.

## 4. Chi tiết P2

**P2-1 (D-2, cổ ảo khi mũi dài hơn +1 ULP).** Với `L = nextafter(total, +inf)`, `build_drilling_sequence` chấp nhận trong **150/150** ca, `collar_height_mm` chỉ `2e-15..3e-15 mm`. `build_drill_stop_mesh` sau đó chặn, nhưng với thông báo `'Cữ khoan tự giao'` thay vì "không đủ chỗ cho cổ". Ngoài ra, bảng khoan trong `report_data` có thể hiện cổ ≈ 0 mm. Chưa có ngưỡng cổ dương tối thiểu nào có nguồn BSR. Đề xuất: chặn tường minh khi `collar_height_mm` nhỏ hơn một sàn có nguồn trong `config/presets/`, hoặc tối thiểu báo đúng lý do.

**P2-2 (lệch cỡ ULP giữa tổng thập phân và `drill_depth_mm`).**
(a) `DrillingStep.tip_depth_mm` (tổng thập phân) ≠ `drill_depth_mm().total_mm` (tổng float) ở **124/150** chuỗi, lệch chỉ vài fm.
(b) `drill_depth_mm` dùng `_FIT_TOL_MM=1e-9`, còn `_exact_drill_depth` không có dung sai, nên cùng một vị trí có thể chọn mũi khác nhau: `L=(13-5e-10, 18)` cho `drill_depth_mm sel=12.9999999995 spare=-5.000018177270249e-10`, còn `_exact sel=18.0 spare=5.0`.
Trước V2-52, đường multi-implant từ chối hẳn ca này; nay nó chọn mũi dài hơn, an toàn hơn. Tuy vậy, đường một implant và đường multi-implant không còn nhất quán. Đề xuất: hợp nhất một hàm tổng thập phân dùng chung trong `guide.py` (tệp ngoài phạm vi WP này).

**P2-3 (M-3, nhãn chính xác cho độ xuyên khối hợp).** `max` theo từng cặp phần tử chỉ là **cận dưới** của độ xuyên tối thiểu để tách hai khối hợp thân+lip. Ví dụ `x2=3.0, lip_h=3`: hàm báo `3.0 'exact'`, nhưng tách theo phương bán kính cần ≥ `8-3=5` cho lip, và tách theo trục cần qua cả chồng thân+lip. `LOWER_BOUND` vốn được tài liệu hóa là cận dưới của `distance_mm` (`SurfaceDistanceResult`), nay bị dùng lại với nghĩa cận dưới của độ xuyên. Không ảnh hưởng quyết định vì `sleeve_collision` luôn chặn. Đề xuất: ghi rõ ngữ nghĩa, hoặc luôn gắn nhãn cận dưới khi có từ 2 cặp chồng lấn.

**P2-4 (B-1, ngữ nghĩa mẫu thành).** `_check_relieved_profile` lặp lại đúng ngữ nghĩa của `_sample_wall`: ngưỡng tính theo pháp tuyến của **tam giác gần nhất**. Ngữ nghĩa này khớp với khoảng cách theo mặt gần nhất trong DentCraft `contacts.rs:62-77` và `crown.rs:62-74`. Probe: mẫu lệch tâm cách mặt bên `1.95 mm` (ngưỡng 1.25) có biên `+0.55`. Mặt nhai phía trên nó cách `2.0 mm`, sau khi trừ khe còn `1.85 < 1.9`, nhưng không được kiểm cho mẫu này (ca vẫn bị chặn nhờ mẫu ở tâm trụ thứ 2). Ngoài ra, `CollisionSettings.profile` chỉ có **một** vòng margin, nên với bridge nhiều trụ, mẫu ở trụ xa sẽ dùng ngưỡng thành/nhai; nếu `margin_mm > wall_mm`, trụ xa bị kiểm lỏng hơn. Cả hai điểm có từ trước V2-52.

**Ghi chú PA-A (không tính lỗi).** Đa giác nội tiếp dựng nhỏ hơn đường kính ngoài catalog. Khi `D > A+2m`, đa giác thô vẫn được chấp nhận, ví dụ `A5 D10 m2` với `seg=4` khi góc mở ≥ 45°, vì thành vẫn đạt `m`. Lưới cữ vì thế là một ước lượng thiếu của bao ngoài. Nếu sau này dùng lưới này cho kiểm va chạm, cần nội suy ngoại tiếp.

## 5. Kiểm thử, ca thật và cổng

```
pytest (resource_guard --kind python --wait, PYTHONPATH=$PWD, UTF-8, IMPLANTVN_DEMO_BUNDLE_DIR)
  7 tệp yêu cầu: test_v2_52, test_v2_21_multi_implant_bridge, test_audit_v221, test_v2_29, test_multi_implant,
                 slicer/.../test_v2_24_multi_implant_ui, slicer/.../test_v2_33_guide_insertion_drill_ui
  → 182 passed in 57.32s
  7 tệp phụ thuộc (ngoài yêu cầu): test_reg_init_triplet, test_audit_v203, v212, v213, test_bsr_bug_guards,
                 test_safety_link, test_v2_03_catalog_sleeve_kit → 149 passed in 43.95s
```
`PythonSlicer 3.9.10` (bọc resource_guard), `ivn.__file__` trỏ worktree AUDIT-V252:
```
V2-29 real_lower PASS simulated kit ESTIMATED steps=3 stop=17 tip=17.5 components=1 Euler=2 intersections=0 SO(3) invalid=BLOCKED Qt/MRML=False
V2-29 real_upper PASS simulated kit ESTIMATED steps=3 stop=17 tip=17.5 components=1 Euler=2 intersections=0 SO(3) invalid=BLOCKED Qt/MRML=False
bench29 EXIT=0
real_lower: fdi [45,47] faces 12520 components 1 euler 2 intersections 0 center_mm 12.953280875141123 surface_mm 9.458077503500117
            sleeve_mm 8.426910441416112 gingival_mm 2.3138174753154193 occlusal_mm 2.3386492327466786 sleeve_collision_blocked true
real_upper: fdi [14,16] faces 9532 components 1 euler 2 intersections 0 sinus_unknown blocked gingival_mm 1.5527031092073575
            occlusal_mm 1.9731626833418487 sleeve_collision_blocked true
bench21 EXIT=0
```
Các số trên khớp với `V2-52_DONE.md`.
Cổng: `check_portability.py` → `OK: 0 portability violations found.` · `check_windows_readiness.py` → `256 files, 0 findings (advisory)` · `check_wp_gate.py --repo "$PWD" --wp V2-52 --base main` → `OK: WP V2-52 passed anti-shortcut & anti-overfit gate.`

## 6. Đối chiếu BSR (3 tầng) và OSS

- **BSR tầng 1, `x/kb/`:** `K3_guide_dossier.md` mục E5 (drill stop: chiều cao, góc mở, độ dày tối thiểu) và bảng hàm `0x1402567f0`. `K4_multi_implant_dossier.md`: `0x1405eb930` sinh vi phạm khoảng cách/góc implant–implant. `K9`: "Crown cement spacer".
- **BSR tầng 2, `x/tech/functions.sqlite`:**
  - `BlueSkyPlan.exe_7427C8405226!0x140970a70` (2480 B): `A = 2r + w + 2c`; `if ((B - A) * DAT_14279f4e0 < m) B = 2m + A`, tức `D = max(B, A+2m)` so sánh bằng double. Ngay cả BSR cũng dính lệch IEEE ở biên, nhưng BSR tự **nới** D. IVN thì **từ chối** chi tiết thiếu kích thước, và nay so sánh bằng thập phân chính xác. Sàn giữ nguyên, cách xử lý bảo thủ hơn BSR.
  - `0x1402567f0` đọc `guide_drill_stop_opening_angle` và `guide_drill_stop_min_thickness`.
  - `0x1405eb930` chứa "Implant angle violation". Không có `sqrt` trực tiếp; khoảng cách nằm ở hàm con. Chưa xác định được BSR có chặn dây cung hay đo đoạn–đoạn hay không.
- **BSR tầng 3:** `bsdtar -tf 01_Original_Archive-004.7z` có `BlueSkyPlan/BlueSkyPlan4/wizard.xml`. SHA-256 của bản trong archive (`e6c04b0a…3ef9`) **trùng** bản `x/tools/output/BlueSkyPlan_Anatomy/snippets/texts/BlueSkyPlan4_wizard.xml`, có mục "create a digital surgical guide with drill stops according to settings".
- **OSS:**
  - `Dental-CBCT-Viewer/src/core/safety.ts:31-70` dùng đúng Ericson với `EPS = 1e-9` tuyệt đối, cùng họ lỗi triệt tiêu gần song song như bản IVN cũ; V2-52 tốt hơn.
  - `guideGeom.ts:65-80` `cylinderMesh` đặt đỉnh trên bán kính (nội tiếp), không bù dây cung; D-1 tốt hơn.
  - DentCraft `crown.rs:62-74` `required_thickness` (smoothstep ramp margin → wall/occlusal, pháp tuyến ngoài) và `contacts.rs:62-77` (khoảng cách theo mặt gần nhất) khớp ngữ nghĩa B-1.
  - `CrownBench/evaluators.py:57-102` chỉ có kiểm proximal/margin, không có kiểm thành sau khe cement. DONE dẫn nguồn này hơi rộng (thông tin, không tính lỗi).

## 7. Ranh giới đã kiểm / chưa kiểm

**Đã kiểm:**
- Phạm vi diff và merge-tree.
- 6 bản vá với oracle độc lập: B-1 có 33 cấu hình mutant+brute-force; M-1 có 620 cặp `Fraction` + 90 capsule; M-2 có 24 695 tổ hợp; M-3 có hoán vị + hình học thật + ép EPA `None`; D-1 có 1008 ca + đo trực tiếp trên lưới; D-2 có 3050 + 150 tổ hợp.
- SE(3) tới `1e4..5e4 mm`; 14 tệp pytest; 2 bench `PythonSlicer` trên 2 ca thật; 3 cổng.

**Chưa kiểm:**
- Toàn bộ `pytest -q` của repo (chỉ chạy 14 tệp liên quan).
- B-1 trên bridge thật từ ca mẫu: bench V2-21 dựng bridge nhưng không cấp `ThicknessProfile`, nên `_check_relieved_profile` trả về sớm trên ca thật. Phần này mới có bằng chứng synthetic.
- EPA không hội tụ một cách tự nhiên (chỉ có bản ép bằng monkeypatch).
- Slicer GUI đầy đủ.
- Máy trạm Windows và nghiệm thu lâm sàng.
