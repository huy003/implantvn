# R-02 / R-03 — Dossier BSR L3: cửa sổ máng, hốc sleeve/drill-stop, nguồn thickness/g, Ti-base + lỗ vít, CSG mão, ResolveCollisions

Ngày 2026-12-11 · Sonnet Research (WP R-02-03, Integrated R&D theo commit `59ee616`). RESEARCH ONLY — không dùng làm máng/phục hình lâm sàng.
Ký hiệu: `BSP!` = `BlueSkyPlan.exe_7427C8405226` (base 0x140000000), `CAD!` = `BSP_CAD.dll_0A36E0CD3BAC` (base 0x180000000), `SP!` = `Splint.exe_8B5BB9FCAD06`.
Mức bằng chứng: **[A]** đã đối chiếu assembly; **[P]** pseudocode + byte hằng số giải mã từ binary; **[S]** suy luận; **[CXM]** chưa xác minh. Mức L theo `~/Desktop/blue/x/kb/RESEARCH_STANDARD.md`.
Phương pháp: truy vấn `x/tech/functions.sqlite` qua `x/kb/bsr.py` (`func`, `calls`, `assembly`, `fts`, `methods`, `sql`); hằng số `.rdata` đọc từ `BlueSkyPlan.exe` và `BSP_CAD.dll` trích từ `01_Original_Archive-004.7z` bằng `bsdtar` vào thư mục tạm riêng (không chạy binary; script đọc VA→offset theo bảng section PE nằm ở thư mục khác; bản trích đã xóa khi xong). Không chép pseudocode/assembly: mọi thuật toán diễn đạt lại bằng lời/toán.
Nền đã có (không lặp lại, chỉ hiệu chỉnh): `x/kb/findings/R_E_splint_guide_L3.md`, `R_F_bsp_guide_body_L3.md`, `R_G_prosthetic_L3.md`, `R_G2_crown_bottom_L3.md`, `R_D_bspcad_L3.md`; repo `docs/knowledge/K18.md`.

---

## 0. Tóm tắt kết quả

| # | Câu hỏi | Kết quả | Mức |
|---|---|---|---|
| 1 | Cửa sổ kiểm tra (`guideWindows`) | Hộp có hướng (`guide::CBoxGenerator`), **trừ ở mức voxel**, không boolean mesh; ưu tiên cao hơn thân máng, ống sleeve và drill stop | L3 [A] |
| 2 | Toàn bộ thứ tự CSG voxel của thân máng implant | Giải mã hàm phân loại voxel `BSP!0x140df77c0`: 9 bước ưu tiên (mục 2.1) | L3 [A] |
| 3 | Nguồn `thickness` (K18 / R-F #31 "không kiểm được") | QSettings `DefaultGuideThickness`, mặc định **3.0 mm**, kẹp `max(0.5, ·)`, ghi vào `rec0x78c+0x1c`; chế độ endo dùng `DefaultEndoThickness` 0.5 | L3 [P] |
| 4 | Nguồn `g` | `rec0x4e2+0x578` ← QSettings `GuideTubeDistance` (0.2); cùng bản ghi `+0x580` ↔ `DrillGuideWallThickness` (2.7) | L3 giá trị, nơi ghi [S] |
| 5 | Hốc sleeve / drill-stop | Hai lớp trụ nửa vô hạn: "trừ cứng" (`+0x4e8`) và "trừ mềm" (`+0x500`); drill-stop thêm trụ đầu tay khoan; công thức đường kính ở mục 3 | L3 công thức, một trường [CXM] |
| 6 | Trọng số undercut `0x140b107d0` (K18 ghi L2) | Đã giải mã 3 tham số còn thiếu: p6 = s (offset), p7 = s + 3/res, p8 = 0.1 | L3 [A] tham số, công thức giữ L2 |
| 7 | Ti-base / lỗ vít trên mão | Pipeline `CAD!0x18013ec50`: offset Ti-base → (A−B) → hợp (độ dày tối thiểu) → trừ Ti-base → trừ kênh vít, bằng **carve CSG**; mã phép toán đã ánh xạ | L3 trình tự + mã op [A]; offset Ti-base L2 |
| 8 | Carve wrapper | `CAD!0x1801c9a80` → `xCarveProgress` (`0x1800f0b60`); op 0 = Union, 2 = A−B (bảng collector `0x1800577a0`); chỉ chạy carve trên vùng lân cận giao nhau, khi không giao thì Union = ghép, A−B = giữ A | L3 [A]/[P] |
| 9 | ResolveCollisions — chọn chế độ | Máy trạng thái chế độ 0/1/2 theo số va chạm láng giềng và va chạm đối hàm | L2 (+ hằng L3 từ R-G2) |
| — | `narrowCurved` chi tiết | Không đọc thêm được trong WP này | [CXM], giữ L2 |

---

## 1. R-02a — Cửa sổ kiểm tra trên máng (`guideWindows`)

### 1.1 Dữ liệu cửa sổ (`data::CGuideWindowsManager`, `BSP!`)
- Mỗi cửa sổ = id + ma trận 4×4 (`osg::Matrixd`) + 3 kích thước float (rộng X, cao Y, sâu Z) ở `+0xa0/+0xa4/+0xa8` của bản ghi. [P] `BSP!0x140aa7260` (dựng bản ghi), `BSP!0x140b25f60` (`addWindow`, log "refusing window with invalid position"), `BSP!0x140b26f50` (`moveWindow`), `BSP!0x140abc540` (nạp: "discarding window id=").
- Điều kiện hợp lệ `BSP!0x140b27cc0` [P + byte]: mỗi thành phần tịnh tiến |t_i| ≤ **1000.0** (double `BSP!0x14279fab0`) và mỗi kích thước 0 < size ≤ **1000.0** (float `BSP!0x14279fcb8`). Cửa sổ không hợp lệ bị đếm và bỏ qua (không phải lỗi dừng).
- Kích thước mặc định khi người dùng thêm tay (`BSP!0x1406fbc80`, QSettings) [P + byte]: `GuideWindowDefaultXSize` = **10.0**, `GuideWindowDefaultYSize` = **5.0**, `GuideWindowDefaultZSize` = **10.0** (double `0x14279f858`, `0x14279f7f8`, `0x14279f858`), lưu vào bản ghi `0x960` `+0x50..+0x58`. Ghi chú: Splint.exe dùng bảng khác `guideWindowsDefaultWidth/Height/Depth` = 10/10/5 (R-E §3); hai chương trình có mặc định khác nhau.

### 1.2 Cửa sổ đi vào thân máng thế nào (`CImplantGuideGenerator` slot 17 = `BSP!0x140b14680`) [P]
- Dùng chung cho `CImplantGuideGenerator`, `CGuideWithHolesGenerator`, `CGuideWithDrillStopsGenerator` (bảng vtable slot 17 cùng địa chỉ).
- Nếu cờ "có cửa sổ" của bản ghi `0x960` bật: với mỗi cửa sổ hợp lệ và đang bật (hai cờ byte của bản ghi), dựng `guide::CBoxGenerator` (ctor `BSP!0x140b12c20`) với: nửa kích thước h = 0.5·(X, Y, Z) (nhân 0.5 qua `0x14027a7f0`), ma trận M = ma trận cửa sổ × khung cục bộ của generator (`this+0x380`, cùng khung với ống), lưu cả M⁻¹ (`0x1400d0220`) và hộp bao 8 đỉnh trong khung thế giới (`BSP!0x140e0f700`). Chế độ điều kiện = 0 ⇒ nối vào danh sách "điều kiện ưu tiên" `volume+0x4a0`. Đếm số cửa sổ vào `this+0x360` (dùng đặt tên "Guide with Windows" ở `BSP!0x14025d990`).
- Phép thử điểm (`BSP!0x140e0f650`) [P]: đưa điểm về khung hộp, nằm trong khi |x| < h_x, |y| < h_y, |z| < h_z (**bất đẳng thức nghiêm ngặt**); trả 2 (cờ "giữ vật liệu" = 0) ⇒ ở hàm phân loại voxel nghĩa là **rỗng** (mục 2.1, bước 2). Hộp hợp lệ khi cả ba nửa kích thước > 0 (`BSP!0x140b12d40`).
- Kết luận: **cửa sổ = hộp có hướng bị trừ ở mức voxel trước marching cubes**; nó cắt xuyên mọi thứ trừ "lỗ trừ cứng" (vốn cũng rỗng). Không có boolean mesh, không có bo cạnh riêng; độ trơn cạnh cửa sổ đến từ Taubin + hugging chung của thân máng (R-F §1).

### 1.3 Cửa sổ tự sinh theo răng (`GuideWindowGeneratedEveryXTooth`) [P cấu trúc, L3 hằng, L2 chọn răng]
- `BSP!0x140279680`: đọc `GuideWindowGeneratedEveryXTooth` (mặc định **3**), tạo bộ sinh (`BSP!0x140b522f0`: tham số float 5.0 và 1.0), đặt T = max(độ dày endo `rec0x78c+0x2c`, độ dày guide `rec0x78c+0x1c`) (`0x1401fb3e0`, `0x140a8cab0`, `0x1400c5ff0`, `0x140b54ba0`), rồi chạy `BSP!0x140b52310`.
- `BSP!0x140b52310`: cần ≥ 3 điểm đường cong guide và danh sách răng; lấy khoảng số răng [min, max] có dữ liệu, chọn răng (`0x140b532d0`, bảng băm theo số răng) rồi đặt cửa sổ cho từng răng được chọn (`0x140b53a30`). Quy tắc "mỗi X răng" ở `0x140b532d0` đọc tới L2 (chưa trích chính xác chỉ số bắt đầu) [CXM].
- Kích thước cửa sổ theo răng (`BSP!0x140b540e0`) [P + byte]: gọi w_t = khoảng cách giữa hai điểm mốc của răng (hai vector 3D ở `+0xc0..+0xe8` của bản ghi răng; [S] bề rộng gần–xa):
  - rộng = **0.9 · w_t** (`0x14279f5b0`),
  - cao = **1.5 · T + 5.0** (`0x14279f6d0`, `0x14279f7f8`),
  - sâu = **max(2.0, 3.0 · T)** (`0x14279f710`, `0x14279f778`).
  Nếu w_t² < DBL_MIN thì trả vector rỗng. Tịnh tiến dọc trục cục bộ dùng hằng 1.0 (`+0xc` của bộ sinh) trừ nửa kích thước và một độ lệch 1.5 (`0x14279f3c0`), đổi thành 1.0 cho một nhóm 4 loại răng (điều kiện chỉ số loại ∈ {3, 4, 11, 12}) [P; nghĩa nhóm răng [S]].

---

## 2. R-02b — Thân máng implant: CSG ở mức voxel (đóng khoảng trống cho K18)

### 2.1 Hàm phân loại voxel `BSP!0x140df77c0` (đã đối chiếu asm) [A]
Tâm voxel p = gốc lưới + (chỉ số + 0.5)·bước (hằng 0.5 `0x14279f160`). Trả **đúng = có vật liệu**, **sai = rỗng**. Thứ tự ưu tiên (bước trước thắng):
1. Trụ "trừ cứng" (danh sách `+0x4e8`, phần tử 0x60 B): p trong trụ ⇒ **rỗng**.
2. Điều kiện ưu tiên (`+0x4a0`, có lọc hộp bao): mã 1 ⇒ **vật liệu**, mã 2 ⇒ **rỗng** (cửa sổ ở đây).
3. Đối tượng `+0x1e0` (có lọc hộp bao): khác 0 ⇒ **rỗng** [vai trò CXM].
4. Phần tử thân/ống (`+0x4d0`, 0x140 B, lấy mã lớn nhất r ∈ 0..3, `0x140eaf660`) và drill-stop (`+0x518`, 0x1c0 B, mã lớn nhất q ∈ 0..2, `0x140eb10a0`): r = 3 hoặc q = 2 ⇒ **rỗng**; (cờ `+0x530` và r = 1) hoặc r = 2 hoặc q = 1 ⇒ **vật liệu**.
5. Nếu r ≠ 1: trụ "trừ mềm" (`+0x500`): p trong ⇒ **rỗng**.
6. Mô hình giải phẫu/offset (`+0x340`, lọc hộp bao): khác 0 ⇒ **rỗng**.
7. Điều kiện phụ (`+0x4b8`): mã 1 ⇒ **vật liệu**.
8. r = 1 ⇒ **vật liệu**.
9. Vỏ cơ sở (`+0x80`, lọc hộp `+0x90..+0xb8`): khác 0 ⇒ **vật liệu**; còn lại **rỗng**.
Hệ quả: "trừ cứng" thắng tất cả (lỗ khoan/hốc sleeve không bao giờ bị lấp), cửa sổ thắng thân/ống/drill-stop; "trừ mềm" bị phần tử ống (r = 1) che ⇒ chỉ khoét ở ngoài thân ống (vd. khoảng trống tay khoan phía trên).
**Hiệu chỉnh R-F §3**: R-F gọi trụ D = 2·lip + d₁ + g ở `+0x4e8` là "đường kính ngoài ống"; thực tế `+0x4e8` là danh sách **trừ cứng** ⇒ đó là **đường kính hốc trừ** (hốc sleeve kèm vành lip), không phải thành ống. Thân ống vật liệu nằm ở phần tử `+0x4d0` (R-E §4.3 inflate e = 1.1/res áp lên chính các phần tử này).

### 2.2 Phép thử trụ `BSP!0x140df9b50` [A]
Phần tử trụ: P₀, trục đơn vị u, r² (float, = (D/2)², hằng 0.5 `0x14279f4e0` trong `BSP!0x140df85f0`), và một chặn tùy chọn (vector w + giới hạn L + cờ). p nằm trong khi |p−P₀|² − ((p−P₀)·u)² ≤ r² và: nếu không có chặn ⇒ (p−P₀)·u ≤ 0 (**nửa vô hạn** về phía −u); nếu có ⇒ (p−P₀)·w ≤ L. `BSP!0x140df85f0` luôn tạo trụ không chặn (nửa vô hạn). Với P₀ = tâm − u·h₈ (R-F §3) và u là hướng label implant, nửa trụ chứa phía miệng (khớp cắn) nếu u hướng platform → apex [S, cần probe dấu u].

---

## 3. R-02c — Hốc sleeve, vành lip, drill-stop

### 3.1 Implant guide thường (`BSP!0x140b13140`, từ R-F, hiệu chỉnh vai trò) [P]
d₁, d₂, d₃ = float `+0xc/+0x10/+0x14` bản ghi sleeve catalog; g = `this+0x358`; lip = `this+0x338` (= `DrillLipWidth` 0.5 nếu `HaveImplantLip`, ngược lại 0 — `BSP!0x14025bde0`).
- Kiểm trước (`0x140df7d20`): bán kính 0.5(g + d₁), 0.5(g + d₂), độ sâu d₃ ⇒ thất bại ⇒ id implant vào danh sách lỗi `this+0x340`.
- Hốc trừ cứng D_h = d₁ + g + 2·lip (cờ 1). Ống thứ hai (cờ `rec0x78c+0x20`): D = `rec0x78c+0x24` (mặc định **15.0**), cờ = (`rec+0x34` == 0) [S: khoảng trống tay khoan/đầu khoan phía trên].

### 3.2 Guide có drill-stop (`guide::CGuideWithDrillStopsGenerator`, slot 16 = `BSP!0x140b595d0`) [P cấu trúc + byte]
- Chọn lớp này khi kit đang dùng có cờ drill-stop (`BSP!0x140272c60` đọc cờ `+0x7b` của kit trong bản ghi `0x4e2`; `BSP!0x14025bde0` cấp 0x420 B, ctor `BSP!0x140250bd0` đặt trường float `+0x400` = 0).
- Mỗi implant hoạt động (≤ 32): đọc `data::SDrillStopInfo` của implant (`+0x698..+0x6c8`); gọi H_ds = double `+0x6b8` [S chiều cao drill-stop], D_ds = double `+0x6a0` [S đường kính]. Ngưỡng 1 voxel: H_ds > 1.0/res (`0x14279f278` = 1.0).
- Nếu có drill-stop (H_ds > 1/res): thêm phần tử drill-stop (`BSP!0x140df7ed0`, danh sách `+0x518`) theo ma trận drill-stop của implant (`0x1409746c0`) × khung generator; nếu đường kính đầu tay khoan `rec0x4e2+0x568` (= `guide_handpiece_head_diameter`, QSettings `HandpieceHeadDiameter` mặc định **9**) > 0 thì thêm **trụ trừ cứng** đường kính đó tại đỉnh drill-stop (khoảng trống đầu tay khoan).
- Bán kính kiểm thứ hai = max(0.5(g + d₂), 0.5·D_ds) khi có drill-stop.
- Hốc: có drill-stop ⇒ trừ cứng D = 2·f₄₀₀ + d₁ (**không cộng g**), trừ mềm D = d₂ + g, và (nếu cờ ống thứ hai) trụ `rec0x78c+0x24` tại đỉnh drill-stop; không có drill-stop ⇒ trừ mềm D = d₂ + g hoặc ống thứ hai, rồi trừ cứng D = 2·f₄₀₀ + d₁ + g. f₄₀₀ = float `+0x400` (0 sau ctor; nơi ghi chưa tìm thấy) [CXM].
- Tham số drill-stop khác (bản ghi `0x4e2`, ghi vào ca ở `BSP!0x1402567f0`): `+0x4e8` short drill length, `+0x4f0` long drill length, `+0x508` drill tip, `+0x510` metal cylinder lip height, `+0x520` lip_for_all, `+0x568` handpiece head Ø, `+0x570` cylinder–drill-stop distance, `+0x588` drill-stop opening angle, `+0x598` drill-stop min thickness. Mặc định QSettings (`BSP!0x1406fbc80`, byte): ShortDrillLength **20.08**, LongDrillLength **28.08**, DrillDepthCorrection 1.0, DrillLipWidth 0.5, DrillTip **0.7**, DrillStopMinimalThickness **2.25**, SpatialDistanceCylinderDS **0.1**, HandpieceHeadDiameter 9, DrillStopOpeningSizeAngle **150.0** (độ [S]), Short/LongThinDriverLength **12.141/21.107**, Short/LongThickDriverLength = thin + 0.5.

### 3.3 Ống SW (software guide tube) theo implant (`BSP!0x1405e2b80`) [P + byte]
Bản ghi implant (`0x4b1+i`, kiểu `CDBSWGuideTubeInfo`) có 4 float: `+0x548` offset ("-offset", `0x140975630`), `+0x54c` đường kính trong ("-innerDiameter", `0x140976000`), `+0x550` đường kính ngoài ("-outerDiameter", `0x140976550`), `+0x554` chiều cao ("-height", `0x140976b00`).
- Không có sleeve catalog: trong = **4.95**, ngoài = 4.95 + 2·wall (wall = `DrillGuideWallThickness` 2.7 ⇒ 10.35), offset = **9.0**, cao = **4.0** (float `0x14279fae0`, `0x14279f7e8`, `0x14279fb58`, `0x14279fa98`).
- Có sleeve catalog: trong = trường `+0x7c` của sleeve; ngoài = trong + 2·wall; cao = `+0x78` − `+0x84`; offset = giá trị catalog + bù lip (`+0x368` − `+0x1c0` khi có cờ).
- Mặc định tính lại khi chưa tùy chỉnh (cờ `+0x558`): ngoài = max(trong + 2·`rec0x4e2+0x580`, giá trị lưu) ⇒ `+0x580` ↔ wall [S mạnh].

### 3.4 Nguồn `thickness` và `g` (đóng R-F #31 / K18 §2)
- **thickness** [P + byte]: `BSP!0x1406fbc80` đọc QSettings `DefaultGuideThickness`, mặc định = hằng **3.0** (`BSP!0x1401fb3d0` → `0x14279f778`), rồi setter `BSP!0x14024b4f0` ghi `rec0x78c+0x1c` = **max(0.5, giá trị)** (float 0.5 `0x14279f160`). `DefaultEndoThickness` mặc định **0.5** (`0x1401fb3f0`), setter `0x14024b510` ghi `+0x2c` cùng kẹp ≥ 0.5. Chế độ đặc biệt (`BSP!0x14025b880`, điều kiện toàn cục `0x14009bd40` và param_2 = 0): lưu thickness hiện tại vào `this+0x2c8` rồi thay bằng endo thickness; `BSP!0x140261570` khôi phục sau khi sinh và đặt `this+0x2c8` = −1. Thickness đi vào hugging qua R = max(1.5/res, 0.45·thk) và 0.3·thk (R-F §1.2) và ghi vào ca `guide_thickness`.
- **g** [P]: `BSP!0x14025bde0` ghi `this+0x358` = float(`rec0x4e2+0x578`); `rec0x4e2+0x578` cùng bản ghi với các khóa drill preference; ba hàm `0x1405e2b80`, `0x140097db0`, `0x1400958f0` đọc QSettings `GuideTubeDistance` (mặc định 0.2). Hàm ghi trực tiếp `+0x578` chưa thấy ⇒ ánh xạ `+0x578` ↔ `GuideTubeDistance` vẫn là [S mạnh].
- Bug `CFaceHugger` ghi ở K18 (d + (d·n)n; so min_trước với max_hiện) **không đổi** sau WP này: không đọc lại `0x140bc0cc0`/`0x140bc1230`.

### 3.5 Trọng số undercut cho hugging (`BSP!0x140b107d0`, gọi từ `0x140b10290`) [A tham số]
Tại lời gọi (asm `0x140b1047d..0x140b104b1`): p6 = s = `rec0x78c+0x18` (offset, 0.2), p7 = s + **3.0/res** (`0x14279f778` / `this+0x1a0`), p8 = **0.1** (`0x14279f098`). Ghép với cấu trúc R-F §1.6: w = (p7 − d)/(p7 − p6) · ((1 − tỉ lệ láng giềng có d < 0.01) + p8) (kèm một thừa số max(·) chưa xác định) ⇒ trọng số giảm tuyến tính từ 1 tại d = s về 0 tại d = s + 3 voxel. Đây là giá trị quan sát; dạng đầy đủ vẫn L2.

---

## 4. R-03 — Ti-base, kênh vít, CSG mão

### 4.1 Pipeline "Crown on Ti-base" (`CAD!0x18013ec50`, widget `xCustomCrownConnectionWidget`) [A mã op, P trình tự]
Tham số `xCustomCrownConnectionParams` (ctor `CAD!0x18013ab60`, byte float) [P]:
- "Crown margin": giá trị 0.0, [−3.0, 3.0], bước 0.25.
- "Titanium base margin": giá trị 1.0, [−3.0, 3.0], bước 0.25.
- "Minimal thickness": giá trị **0.5**, [**0.05**, **2.5**], bước 0.005 (`+0x2a0..+0x2b0`).
- `+0x3f0` = trường `+0x5c` của cấu hình toàn cục (`0x180173c80` → `0x18023ffe0`, cùng nguồn với `cement_spacer` ở R-G §2.2) [S: khe xi măng].
- "Create crown screw channel": bool, mặc định **bật** (`+0x4b9`).
Trình tự (mã op đọc từ đối số thứ 6 trên stack tại từng lời gọi `CAD!0x1801c9a80`, nhãn tiến trình đọc từ chuỗi `.rdata`):
1. Lấy mesh Ti-base (`0x18013fb00`; nếu thiếu: "Tibase diameter and height have to be defined!", `0x180131710`).
2. `CAD!0x18027fca0(tibase, +0x3f0, min_thickness, ...)`: cắt Ti-base bằng mặt phẳng ngang (vtkPlane `0x1804ab9a0`, pháp tuyến (0,0,−1), tâm XY = tâm hộp bao) ở cao độ h − **0.05** (`0x180e2d978`); giữ phần dưới (vtkClipPolyData `0x1806eda40`), lấy tiết diện (vtkCutter `0x1806f7310`), **đùn thẳng** tiết diện dọc +Z tới quá đỉnh Ti-base **1.0 mm** (vtkLinearExtrusionFilter `0x180769a80`, hằng 1.0 `0x180e23050`), tam giác hóa (vtkTriangleFilter `0x1806eed50`) và ghép ⇒ "ống khói" thẳng phía trên Ti-base để phép trừ không để lại undercut. Phần offset tiếp theo (tạo hai mesh: M_gap và M_thk) chưa đọc tới công thức [L2].
3. Mesh Simplify hai mesh với hệ số 0.5 (`0x180e23030`).
4. "Merge crown": M_thk ← M_thk **A−B** (op 2) với một hình phụ trợ (`0x1802582e0`) [vai trò S].
5. "Apply minimal thickness": mão ← mão **∪** M_thk (op 0) ⇒ bảo đảm quanh Ti-base luôn có ≥ min thickness vật liệu.
6. "Subtract titanium base": mão ← mão **A−B** M_gap (op 2) (lòng gắn Ti-base có khe).
7. Nếu cờ kênh vít và có mesh kênh (`this+0x88`): "Create screw channel": mão ← mão **A−B** kênh (op 2); kết quả phụ (giao tuyến) được lưu thành hai nhãn. Hình kênh = trụ kín N = 100 cạnh, r = 0.5·D, z ∈ [−L/2, L/2] trong khung label (`CAD!0x18016fd00`/`0x1801cf750`, R-D §1.2) ⇒ trục kênh = trục Z khung label implant/abutment.
Không thấy trong đường này: kiểm độ dày còn lại quanh kênh vít, hoặc vát/loe miệng kênh.

### 4.2 Bọc carve (`CAD!0x1801c9a80` → `xCarveProgress`) [A/P]
- Ctor `0x1800f0b60`: lưu A, B, đầu ra, đầu ra phụ, mã op (`+0x30`), hai cờ (`+0x34`, `+0x35`), dung sai double `+0x38` = **1.0**.
- Mã op → collector carve (`0x1800577a0`, RTTI): 0 Union, 1 Intersection, 2 A−B, 3 B−A, 4 SymmetricDifference, 5 All.
- Chạy (`0x1800f10c0`) [P]: đánh dấu ô của A gần B và ô của B gần A theo dung sai 1.0 (`0x1801c8e30`, `0x1800f1980`), tách hai mảnh cục bộ (`0x1800f1d40`), (cờ `+0x35`: bước sửa `0x1800f23c0`), chạy carve chỉ trên mảnh cục bộ (`0x180063560`) rồi ghép lại với phần ngoài vùng. **Khi không có vùng giao**: op 0 ⇒ ghép A và B (append); op khác ⇒ giữ nguyên A. Đây là cách BSR làm CSG nhanh và ổn định hơn trên mesh lớn.

### 4.3 ResolveCollisions — chọn chế độ (`CAD!0x180106b10`) [P, L2]
Gọi từ hai lambda (`0x18010c8a0` cờ 1, `0x18010c960` cờ 0; cờ chỉ đổi cách thêm `antagonistMesh` vào thế giới va chạm). Mỗi vòng, đếm n = số láng giềng đang va chạm với mão động và cờ a = va chạm đối hàm; chế độ m (khởi tạo 0) cập nhật:
- n = 0, a = 0: giữ m nếu m ∈ {1, 2}, ngược lại m giữ 0 (điều kiện thoát vòng thật là "Number of collisions" = 0 hoặc hết vòng).
- n = 1, a = 0: m = 0 → 1 (tịnh tiến rời láng giềng đó); m = 1 → 2 (chuyển sang co).
- n = 2, a = 0, m = 0 → 2 (co theo X: Scale(1 − p₀, 1, 1)).
- a = 1: chế độ 0 (tịnh tiến −p₁ theo hướng p[7..9], [S] trục khớp cắn).
Hằng (R-G2 §8, L3): p₀ = p₁ = 0.005, tối đa 1000 vòng, tia phân loại 100 mm. Đây là biến đổi cứng/co toàn mão, không biến dạng cục bộ.

---

## 5. Đối chiếu OSS và ImplantVN

| Thành phần | BSR (mục) | OSS đã đọc | ImplantVN (worktree `59ee616`) | Đề xuất |
|---|---|---|---|---|
| Cửa sổ kiểm tra | hộp có hướng trừ ở trường (1.2) | không có (DenCT, Slicer-FSP) | chưa có (`ivn/guide_body.py` K18 HOÃN) | **Làm**: trong `build_guide_body` thêm `windows=[WindowSpec(M, size)]`, trường = max(trường, −sd_box) (SDF hộp có dấu, chính xác), ưu tiên sau lỗ khoan |
| Hốc sleeve bậc thang | trừ cứng d₁+g+2·lip + trừ mềm d₂+g (3.1–3.2) | DenCT `planSleeveSeat` (`Dental-CBCT-Viewer@3251032:src/core/guideGeom.ts`, MIT): túi = Ø_ngoài/2 + clearance, kênh = (working + tol)/2, mở quá mặt nhai 2 mm | K18: một trụ vô hạn bán kính (inner+gap)/2 | **Cải tiến**: hai trụ đồng trục (seat + channel) nửa vô hạn, hướng mở về phía miệng; giữ lỗ khoan là bước "trừ cứng" |
| Drill-stop + khoảng tay khoan | phần tử drill-stop + trụ Ø đầu tay khoan (3.2) | không có | `DrillKitSpec` chỉ có độ sâu | Thêm sau (WP riêng), cần schema kit |
| Ti-base / kênh vít | carve: ∪ min thickness, − Ti-base, − kênh (4.1) | DentCraft (MIT/Apache) không có CSG; DenCT dùng `manifold-3d` (WASM, không có trong repo) | `ivn/crown.py` chỉ phân tích tiếp xúc, không CSG | **Làm** theo lớp CAD: SDF/voxel (cùng lõi `mesh_offset.signed_distance_grid`) hoặc VTK C++ Slicer (`vtkImplicitModeller`/marching cubes; `vtkLoopBooleanPolyDataFilter` có sẵn trong VTK nhưng kém ổn định — chưa kiểm trong runtime Slicer 5.8) |
| ResolveCollisions | rời/co cứng lặp (4.3) | DentCraft `contacts.rs` (đẩy đỉnh cục bộ) | `analyze_crown_contacts` chỉ báo | Báo cáo + đề xuất biến đổi; không tự sửa mão khi chưa có bác sĩ duyệt |

---

## 6. Preset quan sát đề xuất (`config/presets/`, nhãn `preset_source="bsr_observed"`, bắt buộc bác sĩ xác nhận)
Chỉ ghi giá trị đã có địa chỉ + ý nghĩa + đơn vị; mọi giá trị là QUAN SÁT, không phải ngưỡng lâm sàng.

| Khóa đề xuất | Giá trị | Đơn vị | Nguồn |
|---|---|---|---|
| `guide.thickness_mm` | 3.0 (kẹp ≥ 0.5) | mm | `BSP!0x1401fb3d0`→`0x14279f778`; `0x14024b4f0` |
| `guide.endo_thickness_mm` | 0.5 | mm | `BSP!0x1401fb3f0` |
| `guide.offset_mm` | 0.2 | mm | `BSP!0x14279f428` (R-F §2) |
| `guide.tube_gap_g_mm` | 0.2 | mm (đường kính) | `GuideTubeDistance` `0x14279f428`; nối `+0x578` [S] |
| `guide.lip_width_mm` | 0.5 (0 nếu không lip) | mm | `DrillLipWidth` `0x14279f4e0` |
| `guide.sw_tube_wall_mm` | 2.7 | mm | `DrillGuideWallThickness` `0x14279f758` |
| `guide.sw_tube_default` | trong 4.95, cao 4.0, offset 9.0 | mm | `BSP!0x1405e2b80`; `0x14279fae0/fa98/fb58` |
| `guide.second_tube_diameter_mm` | 15.0 | mm | `rec0x78c+0x24` (R-F §2) |
| `guide.handpiece_head_diameter_mm` | 9 | mm | `HandpieceHeadDiameter` `BSP!0x1406fbc80` |
| `guide.window.default_size_mm` | X 10, Y 5, Z 10 | mm | `BSP!0x1406fbc80`; `0x14279f858/f7f8` |
| `guide.window.auto_every_x_tooth` | 3 | răng | `BSP!0x140279680` |
| `guide.window.auto_size` | rộng 0.9·w_t; cao 1.5·T + 5.0; sâu max(2.0, 3.0·T) | mm | `BSP!0x140b540e0` |
| `guide.window.size_limit_mm` | (0, 1000] | mm | `BSP!0x140b27cc0` (giới hạn hợp lệ dữ liệu, không lâm sàng) |
| `guide.hug.undercut_weight` | p6 = offset, p7 = offset + 3/res, p8 = 0.1 | mm / – | `BSP!0x140b10290` asm |
| `drill.defaults` | short 20.08, long 28.08, tip 0.7, depth corr 1.0, stop min thk 2.25, stop opening 150 | mm / độ | `BSP!0x1406fbc80` |
| `crown_tibase.min_thickness_mm` | 0.5 [0.05, 2.5] | mm | `CAD!0x18013ab60` |
| `crown_tibase.tibase_margin_mm` | 1.0 [−3, 3] | mm | `CAD!0x18013ab60` |
| `crown_tibase.chimney` | cắt h − 0.05, đùn +1.0 trên đỉnh | mm | `CAD!0x18027fca0` |
| `crown_tibase.screw_channel_enabled` | true | bool | `CAD!0x18013ab60` |
| `csg.local_tolerance_mm` | 1.0 | mm [S đơn vị] | `CAD!0x1800f0b60` |

---

## 7. WP code đề xuất + acceptance test giải tích (cho Lead viết contract)

**WP-A (R-02 code, lõi `guide_body`, Lead đọc từng dòng): cửa sổ + hốc bậc thang trong trường SDF.**
API đề xuất: `WindowSpec(matrix_lps: 4×4, size_mm: (X,Y,Z))`, `SleeveSeatSpec(seat_diameter_mm, channel_diameter_mm, opening_side)`; mọi tham số bắt buộc, preset chỉ qua `config/presets/` có nhãn.
Test giải tích (phantom hộp 10×10×10, offset 0.4, thickness 2.0, spacing s, cận c = √3/2·s):
1. Cửa sổ hộp trục-thẳng tâm trên mặt nắp, kích thước (4, 4, 10): không đỉnh guide nào có |x| < 2 − c, |y| < 2 − c trong vùng nắp; bốn mặt cắt nằm tại |x| = 2 ± c, |y| = 2 ± c; mesh kín, một thành phần.
2. Cửa sổ xoay 30° quanh z: tương tự trong khung cục bộ (đo bằng M⁻¹).
3. Cửa sổ trùm lên ống sleeve: vật liệu ống trong hộp bị xóa (thứ tự ưu tiên 2.1), lỗ khoan vẫn thông (số quấn = 0 trên trục).
4. Kích thước ≤ 0 hoặc > giới hạn, ma trận không cứng (`frames.assert_rigid`) ⇒ `GuideBodyError` (fail closed).
5. Hốc bậc thang: bán kính đo ở đoạn seat = D_seat/2 ± c, ở đoạn channel = D_ch/2 ± c, vai bậc tại t_shoulder ± c; phía apex không có vật liệu trong bán kính channel.
6. Diện tích/thể tích bị trừ của hộp = X·Y·(chiều dày nắp) ± sai số lưới (so thể tích trước/sau).

**WP-B (R-03 code, lớp CAD): mão trên Ti-base + kênh vít bằng CSG trường (hoặc VTK Slicer qua adapter R-01).**
Thứ tự theo 4.1: Ti-base → "ống khói" (cắt h − δ, đùn tới đỉnh + e) → offset khe (khe = preset) → mão ∪ vỏ min thickness → mão − (Ti-base + khe) → mão − kênh vít trụ (D, trục abutment).
Test giải tích:
1. Mão = cầu R = 5, Ti-base = trụ r = 2, h = 4 đồng trục z, khe 0.05: bán kính lòng đo = 2.05 ± c trong đoạn [0, h]; phía trên h là ống khói thẳng cùng bán kính tới đỉnh mão (không undercut: mọi tia +z từ trong lòng không cắt mão).
2. Kênh vít D = 2.5 dọc z: mọi điểm trên trục z trong mão là rỗng; bán kính kênh = 1.25 ± c; thể tích mão giảm π·1.25²·(chiều dài trong mão) ± sai số.
3. Min thickness t = 0.5 quanh Ti-base: khoảng cách từ lòng tới mặt ngoài ≥ t − c tại mọi mẫu (đo theo `min_wall_thickness` K18).
4. Kênh vít lệch trục, cắt mép mão: kết quả kín, một thành phần; nếu thành còn lại < t ⇒ cảnh báo `ESTIMATED`/lỗi ở cổng duyệt, không trả 0.
5. A − B khi A, B rời nhau ⇒ giữ nguyên A (đúng hành vi BSR 4.2); A ∪ B rời nhau ⇒ hai thành phần (báo, không âm thầm ghép).

---

## 8. Còn mở / rủi ro
- `+0x578` ↔ `GuideTubeDistance` và `+0x580` ↔ wall: chưa thấy hàm ghi trực tiếp [S mạnh].
- Trường `+0x400` của `CGuideWithDrillStopsGenerator` (đường kính hốc drill-stop): nơi ghi chưa tìm thấy.
- Dấu của trục u trong trụ nửa vô hạn (phía mở của hốc): cần probe L4.
- Offset Ti-base (M_gap, M_thk) trong `CAD!0x18027fca0` sau bước đùn; hình phụ trợ `CAD!0x1802582e0`: L2.
- `narrowCurved` (`BSP!0x140e2cac0`) và thừa số max(·) trong trọng số undercut: L2.
- Chưa có L4 (probe tái hiện) cho bất kỳ mục nào; không tuyên bố ImplantVN hơn/kém BSR.
