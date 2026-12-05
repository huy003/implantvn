# I008 — Nghiên cứu nguồn & thiết kế port `AREG_IOSCBCT` (`SlicerAutomatedDentalTools`) cho `ivn/reg.py`

> **Work Package:** A3-01 / I008 · **Vai trò:** Neon XHigh · **Ngày kiểm tra nguồn:** 05/12/2026  
> **Repo nguồn:** `https://github.com/DCBIA-OrthoLab/SlicerAutomatedDentalTools`  
> **Commit đã kiểm tra (pinned):** `73af787db8e421decce2a3b1a34fa98d4569a5c5` (`73af787`, ngày `2026-11-30`, *"Merge pull request #298 from Jules-GP/feat/extension-status"*)  
> **Ghi chú HEAD mới hơn trên upstream:** tại thời điểm clone, `HEAD` là `cef1e51534551f6a24ae7ca4fcdb7aacd066383e`, có thêm commit `b055c97` (*FIX: convert each patient's DICOM in a folder of its own*, chỉ sửa `ADTLib/io/dicom.py`, `ALI_CBCT`, `AREG_CBCT`, `ASO_CBCT`) và **không thay đổi bất kỳ dòng nào trong `AREG_IOSCBCT/`**. Mọi trích dẫn dưới đây khóa cứng tại `73af787`.  
> **Mức kiểm chứng:** `research/source-audit` (đọc mã nguồn trực tiếp + kiểm tra metadata GitHub API; **không** sao chép khối mã nguồn, **không** chạy trên dữ liệu bệnh nhân).

---

## 1. Tóm tắt điều hành (cho A3-02 & A3-03)

1. **Tách biệt kiến trúc quan trọng nhất:** Lõi đăng ký **`AREG_IOSCBCT/AREG_IOSCBCT.py`** (`1349` dòng) **KHÔNG dùng mạng nơ-ron, KHÔNG tải trọng số AI, KHÔNG phụ thuộc 3D Slicer / Qt / PyTorch / PyTorch3D / MONAI / Conda / WSL2**. Toàn bộ phần nặng (Deep RL tìm landmark CBCT, PyTorch3D + MONAI UNet tìm landmark IOS, ShapeAXI `dentalmodelseg` phân đoạn mão IOS, Conda/WSL2) chỉ nằm ở tầng điều phối tiền xử lý `AREG/AREG_Method/IOSCBCT.py` (`Auto_IOSCBCT`, `Semi_IOSCBCT`).
2. **Thuật toán lõi đã gần như thuần `numpy` + `scipy`:** ICP point-to-plane tuyến tính hóa 6-DOF + fallback Procrustes/Kabsch, kiểm tra pháp tuyến chống khóa nhầm hàm đối diện khi cắn khít (*closed bite*), thử 2 chiều pháp tuyến (`sign ∈ {+1, -1}`), lọc outlier landmark theo *leave-one-out*, ngưỡng isosurface nửa cực đại (*half-maximum*), cắt ROI trên mảng điểm đều viết bằng `numpy` + `scipy.spatial.cKDTree` + `scipy.spatial.transform.Rotation`. Các chỗ còn gọi `vtk`/`pyvista`/`SimpleITK` rất ít và thay được hoàn toàn trên Windows x64 + macOS ARM64.
3. **Các lỗ hổng an toàn nếu port nguyên xi (PHẢI vá ở A3-02/A3-03):**
   - Trong `AREG_IOSCBCT`, **chỉ duy nhất `MIN_ICP_FITNESS` (5%) là hard gate** (`raise RuntimeError`). Drift landmark (`MAX_ICP_LANDMARK_DRIFT_MM`), độ trải landmark (`MIN_LANDMARK_SPREAD_RATIO`), không hội tụ (`not settled`) chỉ **log warning**; thiếu landmark (`< 3`) hoặc residual `> 10 mm` chỉ **reset về ma trận đơn vị** rồi vẫn chạy ICP!
   - **Không** có TRE trên landmark giữ lại (*held-out*), **không** kiểm tra phản chiếu (`det = -1`), **không** kiểm tra scale/đơn vị, **không** lưu/trả ma trận tổng `T_total = T_icp @ T_init`, **không** đọc trường `coordinateSystem` (`LPS` vs `RAS`) trong `.mrk.json`, **bắt buộc có đủ cả 2 hàm trên/dưới**, chạy Marching Cubes trên **toàn bộ đầu** trước khi crop (tốn RAM), và **không** bảo vệ trước nhiễu kim loại (*metal artifacts*).
4. **Cảnh báo license cho `THIRD_PARTY.md`:** File `LICENSE` gốc là **3D Slicer Contribution and Software License Agreement v1.0** (BSD-style, mục Part B §4 ghi rõ *"research purposes only... CLINICAL APPLICATIONS ARE NEITHER RECOMMENDED NOR ADVISED"*), trong khi `README.md:920` lại ghi nhãn nhầm link tới `LICENSE` là "Apache Licence Version 2.0". License của toàn bộ trọng số `.pth`/`.ckpt` tải từ GitHub Releases đều **`CHƯA XÁC MINH`**.

---

## 2. Luồng thuật toán từng bước của `AREG_IOSCBCT`

### 2.1. Tầng điều phối Slicer (`AREG/AREG_Method/IOSCBCT.py`)

Module `AREG` cung cấp 3 chế độ IOS–CBCT (`SlicerAutomatedDentalTools@73af787:AREG/AREG.py:556-558`, `AREG/AREG_Method/IOSCBCT.py:149-892`):

| Chế độ | Lớp & trích dẫn | Chuỗi CLI gọi tuần tự | Đầu vào yêu cầu |
|---|---|---|---|
| **Registration only** | `Reg_IOSCBCT` (`AREG/AREG_Method/IOSCBCT.py:383-457`) | `AREG_IOSCBCT` (1 bước) | Thư mục IOS (`.vtk`), CBCT (`.nii.gz`), IOS landmarks (`.json`), CBCT landmarks (`.json`) |
| **Semi-Automated** | `Semi_IOSCBCT` (`AREG/AREG_Method/IOSCBCT.py:149-380`) | 1. `CrownSegmentationcli` (`dentalmodelseg`, `Universal_ID`, `:258-285`) → 2. `ALI_CBCT` (12 landmark mặt nhai `LL1O, LL3O, LL6O, LR1O, LR3O, LR6O, UL1O, UL3O, UL6O, UR1O, UR3O, UR6O`, `:291-319`) → 3. `ALI_IOS` (cùng 12 răng, loại `'O'`, `:326-353`) → 4. `AREG_IOSCBCT` (`:358-379`) | IOS (`.vtk`/`.stl`), CBCT, thư mục model `ALI_CBCT` + `ALI_IOS` + Conda env `shapeaxi` |
| **Fully-Automated** | `Auto_IOSCBCT` (`AREG/AREG_Method/IOSCBCT.py:460-892`) | 1. `mri2cbct_resample_cbct_mri` (spacing `[0.3, 0.3, 0.3]` mm + center, `:587-616`) → 2. `PRE_ASO_CBCT` (tịnh tiến tâm ảnh về gốc, `:622-629`) → 3. `ALI_CBCT` (landmark định hướng, `:634-645`) → 4. `SEMI_ASO_CBCT` (xoay CBCT về mặt phẳng chuẩn Frankfurt/Occlusal, `:650-656`) → 5. `CrownSegmentationcli` (`:717-729`) → 6. `PRE_ASO_IOS` (định hướng riêng từng hàm `occlusion="false"`, `:755-765`) → 7. `ALI_CBCT` (12 landmark mặt nhai trên CBCT đã định hướng, `:804-815`) → 8. `ALI_IOS` (12 landmark mặt nhai trên IOS đã định hướng, `:838-849`) → 9. `AREG_IOSCBCT` (`:870-891`) | IOS, CBCT, 3 thư mục model (Orientation + CBCT landmarks + IOS landmarks) + Conda env `shapeaxi` |

> **Chi tiết đáng học từ `Auto_IOSCBCT` (`AREG/AREG_Method/IOSCBCT.py:733-755`):** Tác giả tắt hẳn chế độ định hướng IOS theo khớp cắn (`occlusion="false"`) và định hướng/đăng ký **độc lập từng hàm (Upper, Lower)**, vì hàm dưới trên CBCT không ở cùng tư thế cắn với IOS, và giả định "hai hàm quét sẵn trong khớp cắn" làm lệch hàm dưới 4.1 mm (thậm chí 22 mm nếu lệch 20°) so với 2.3 mm khi xử lý độc lập.

### 2.2. Luồng chi tiết trong lõi `AREG_IOSCBCT/AREG_IOSCBCT.py`

Entry point `main(args)` (`SlicerAutomatedDentalTools@73af787:AREG_IOSCBCT/AREG_IOSCBCT.py:1173-1315`) nhận 5 tham số vị trí (`IOS_folder`, `CBCT_folder`, `IOS_lm_folder`, `CBCT_lm_folder`, `output`; khai báo ở `AREG_IOSCBCT/AREG_IOSCBCT.xml:17-50` và `AREG_IOSCBCT.py:1323-1330`) và chạy 9 bước cho từng bệnh nhân:

1. **Ghép cặp file theo tên bệnh nhân / thời điểm / hàm** (`getPatients`, `extract_jaw`, `:1011-1171`):
   - Quét riêng `.vtk` (IOS), `.nii.gz` (CBCT), `.json` (IOS landmarks và CBCT landmarks).
   - Tách `timepoint` theo regex `[Tt]([0-2])` (`:1063`), `patient_id` theo `([A-Za-z]+)[_]?([0-9]+)[_]?[Tt][0-2]` (`:1072`), chuẩn hóa bỏ `_` và số 0 đầu (`P_0001` → `P1`, `:1077-1096`).
   - Tách hàm bằng `extract_jaw` dùng bộ phân cách chung `ADTLib.naming.ARCH_SEP = r"[_\-\s]"` (`ADTLib/naming.py:97`, `AREG_IOSCBCT.py:29, 1035-1038`); **từ chối** file mang đồng thời dấu hiệu cả hai hàm (tránh nhầm output của `ALI_IOS` kiểu `..._L_SegOr_Upper_O_Pred.json`, `:1039-1043`).
2. **Đọc CBCT và dựng ma trận `ijk_to_lps`** (`load_data`, `:969-985`):
   - Đọc volume qua `SimpleITK.ReadImage` (`:976`), lấy mảng numpy `image_array` thứ tự `(depth, height, width)` = `(k, j, i)`, `origin`, `spacing`, `direction` (3×3).
   - Lắp ma trận `4×4` `ijk_to_lps`: góc trên trái `direction @ np.diag(spacing)`, cột tịnh tiến `origin` (`:982-984`).
3. **Tính ngưỡng isosurface men răng thích nghi theo quy tắc nửa cực đại (*half-maximum*)** (`_enamel_and_soft_levels`, `surface_threshold`, `:847-893, 940-966, 988-990`):
   - Nếu biến môi trường `AREG_CBCT_SURFACE_THRESHOLD` được đặt → dùng thẳng giá trị đó (`:946-950`).
   - Ngược lại, gộp toàn bộ landmark CBCT cả hai hàm (`all_landmarks`), chiếu về chỉ số voxel `(i, j, k)` qua `inv(ijk_to_lps)` (`:866-868`).
   - Quanh mỗi landmark nằm trong volume, lấy cường độ cực đại trong cửa sổ lập phương bán kính `ENAMEL_PROBE_RADIUS_VOXELS = 2` (tức `5×5×5` voxel, `:870-879`); lấy trung vị `enamel = median(peaks)` (`:891`).
   - Lấy hộp bao AABB của tất cả landmark (mở rộng `±2` voxel), lọc các voxel trong dải mô mềm `SOFT_TISSUE_BAND = (-300.0, 300.0)` (`:886-889`), lấy `soft = median(in_band)` (hoặc `region.min()` nếu rỗng, `:892`).
   - Nếu `enamel > soft` → `level = 0.5 * (enamel + soft)` (`:962`); ngược lại fallback về `400.0` kèm cảnh báo (`:953-960`).
4. **Kiểm tra từng landmark CBCT có thực sự nằm trên men răng không** (`_landmarks_on_enamel`, `:896-937, 994-999`):
   - Chạy ngay trong `load_data` trước khi giải phóng `image_array` (`:992-999`).
   - Với mỗi landmark trong JSON hàm trên và hàm dưới, tính `peak = max` trong cửa sổ `5×5×5` voxel quanh vị trí chiếu IJK; đánh dấu `verdict[label] = (peak >= level)` (nếu ngoài biên volume → `False`, `:921-930`).
5. **Trích xuất bề mặt CBCT bằng Marching Cubes & chuyển sang LPS** (`load_data`, `:1001-1006`):
   - `pv.wrap(image_array.transpose(2, 1, 0))` biến mảng `(k, j, i)` thành lưới `(i, j, k)` của PyVista/VTK (`:1001`).
   - `vol.contour(isosurfaces=[level])` trích xuất bề mặt trên **toàn bộ thể tích** (`:1002`), sau đó biến đổi toàn bộ lưới sang không gian vật lý LPS bằng `.transform(ijk_to_lps)` (`:1004`).
6. **Ghép cặp landmark theo nhãn & đọc lưới IOS** (`_pair_landmarks`, `:191-214, 1204-1215`):
   - Đọc JSON bằng `_labeled_landmarks` (`:191-200`), chỉ giữ giao tập nhãn `common = [l for l in ios if l in cbct]` theo cùng thứ tự (`:206-213`), khắc phục lỗi cũ `vtkLandmarkTransform` trả về ma trận đơn vị âm thầm khi số điểm không khớp (`:34-39`).
   - Đọc `ios_upper` và `ios_lower` bằng `pv.read` (`:1210-1211`). *(Lưu ý: `load_data` ở `:1194` đã đọc `lm_ios_u`, `lm_ios_l` nhưng bị ghi đè ngay ở `:1204-1207`.)*
7. **Tiền căn chỉnh cứng theo landmark có loại outlier hai tầng** (`_fit_rigid`, `_fit_rigid_without_outliers`, `align_by_landmarks`, `:216-237, 309-460, 1218-1231`):
   - Khớp rigid bằng `vtk.vtkLandmarkTransform` ở chế độ `SetModeToRigidBody()` (xoay + tịnh tiến, không scale, `:311-328`).
   - **Tầng 1 — Lọc dựa trên ảnh CBCT (`on_enamel`):** bỏ vô điều kiện các cặp có `on_enamel[label] is False`, miễn còn lại `>= MIN_LANDMARK_PAIRS` (3) (`:347-363`).
   - **Tầng 2 — Lọc *leave-one-out* lặp theo phần dư hình học:** trong khi `len(keep) > MIN_LANDMARK_PAIRS_AFTER_TRIM` (4), tính RMS toàn bộ và thử bỏ từng cặp một; chọn cặp `position` cho RMS nhỏ nhất `best`. Nếu đồng thời `residuals[position] > LANDMARK_OUTLIER_FLOOR_MM` (`3.0` mm) **và** `best <= LANDMARK_OUTLIER_IMPROVEMENT * rms` (`0.75 * rms`) → loại cặp đó và lặp lại (`:364-395`).
   - **Kiểm tra sau khớp:**
     - Nếu `len(moving_lms) < 3` → log warning và **đặt lại `matrix = Identity`** (`:415-421`).
     - Nếu `rms` trên tập `kept` `> MAX_LANDMARK_RESIDUAL_MM` (`10.0` mm) → log warning và **đặt lại `matrix = Identity`** (`:423-430`).
     - Tính tỉ số độ trải SVD `singular[1] / singular[0]` trên `moving_lms[kept]` (`_landmark_spread_ratio`, `:216-223`): nếu `< MIN_LANDMARK_SPREAD_RATIO` (`0.10`) → **chỉ log warning**, vẫn áp dụng ma trận (`:436-449`).
   - Biến đổi lưới IOS và tất cả landmark IOS bằng `matrix` (`:451-458`).
8. **Cắt ROI mục tiêu CBCT & ICP Point-to-Plane hai chiều pháp tuyến** (`_Target`, `_point_normals`, `_crown_points`, `_point_to_plane_step`, `_point_to_point_step`, `_icp_run`, `run_icp_point_to_plane`, `:462-802, 1239-1256`):
   - Tính pháp tuyến đỉnh **một lần** trên toàn bộ `cbct_surface` (`auto_orient_normals=False`, `:531-537, 1239`) trước khi cắt để không bị méo pháp tuyến tại biên cắt (`:470-471`).
   - Cắt mục tiêu riêng cho từng hàm bằng `_Target.Around(lm_cbct, CBCT_CROP_MARGIN_MM=25.0)` — chọn chỉ số trên 2 mảng `points`, `normals` trong hộp AABB `[min - 25, max + 25]` mm quanh landmark CBCT của hàm đó (nếu `< 3` điểm hoặc không có landmark → giữ nguyên toàn bề mặt, `:485-521`).
   - Trên lưới IOS đã tiền căn chỉnh, nếu có mảng đỉnh `"Universal_ID"` và tỷ lệ điểm mão (`~isin(labels, (0, 33))`) `>= MIN_CROWN_SHARE` (`0.10`), **chỉ dùng các điểm mão** để tính ICP (bỏ ~60% lợi), nhưng cuối cùng áp ma trận lên **toàn bộ lưới IOS** (`:545-576, 746-754, 792`).
   - Dựng `scipy.spatial.cKDTree(fixed_pts)` **một lần** (`:760`).
   - Nếu có pháp tuyến ở cả hai lưới, chạy `_icp_run` **2 lần** với `sign = +1.0` và `sign = -1.0` (để xử lý trường hợp hai lưới cuốn tam giác ngược chiều nhau mà không đoán từ tư thế đầu có nguy cơ bị hàm đối diện đánh lừa, `:726-734, 763-771`), với `max_dist = 1.0` mm (`:1247, 1253`; mặc định hàm là `1.5`, `:719`):
     - Mỗi vòng lặp (`0 .. ICP_MAX_ITERATIONS - 1`, mặc định `300`):
       1. Tìm láng giềng gần nhất đa luồng `kdtree.query(moving_pts_transformed, k=1, workers=-1)` (`:652`).
       2. Lọc cặp hợp lệ: `distances < max_dist` và (nếu dùng pháp tuyến) `dot(n_moving, sign * n_fixed) > MIN_NORMAL_AGREEMENT` (`0.5`) (`:654-665`). Ghi nhận `rejected_by_normal` lớn nhất qua các vòng.
       3. Tính `inlier_rmse`, `fitness = n_pairs / len(moving_pts)`, `n_pairs` (`:670-673`).
       4. Dừng sớm nếu `settled >= ICP_SETTLED_ITERATIONS` (`3`) hoặc `n_pairs < 3` (`:677-684`).
       5. Tính bước cứng `delta`: giải bình phương tối thiểu tuyến tính hóa point-to-plane `A [ω; t] = b` với hàng `[(p × n), n]` và vế phải `(q - p)·n` bằng `np.linalg.lstsq` (`:590-593`). Nếu `rank < 6`, có `NaN/Inf`, hoặc `||ω|| > 0.5` rad → fallback sang Procrustes SVD point-to-point `_point_to_point_step` có chặn `det(R) < 0` (`:594-624, 687-692`). Chuyển `ω` sang ma trận xoay SO(3) bằng Rodrigues `Rotation.from_rotvec(omega)` (`:604`).
       6. Cộng dồn `transformation = delta @ transformation`, biến đổi lại `moving_pts` gốc (tránh tích lũy sai số làm tròn) và xoay pháp tuyến bằng `transformation[:3, :3].T` (`:694-701`).
       7. Tính độ dịch chuyển cực đại trên mọi điểm `shift = max(||p_new - p_prev||)`; nếu `shift < ICP_SETTLED_SHIFT_MM` (`1e-3` mm) tăng biến đếm `settled`, ngược lại reset về `0` (`:703-705`).
   - Chọn nhánh thắng giữa `sign = +1` và `-1` theo khóa `(round(fitness, 3), -inlier_rmse)` (`:775-776`). Log cảnh báo nếu nhánh thắng không `settled` (`:781-785`).
9. **Kiểm tra sau ICP & lưu kết quả** (`_report_landmark_drift`, `MIN_ICP_FITNESS`, `save_registered_ios`, `apply_matrix_and_save_landmarks`, `:240-307, 804-833, 1259-1315`):
   - Đo độ trôi landmark `drift = rms_after - rms_before` **trên tập landmark đã dùng để tiền căn chỉnh (`kept`)**: nếu `drift > MAX_ICP_LANDMARK_DRIFT_MM` (`1.0` mm) → **chỉ log warning**, không chặn lưu file (`:248-251, 266-278, 1259-1262`).
   - **Cổng cứng duy nhất (Hard Gate):** nếu `quality["fitness"] < MIN_ICP_FITNESS` (`0.05`) ở hàm trên **hoặc** hàm dưới → `raise RuntimeError`, không ghi file nào cho bệnh nhân đó (`:1268-1278`).
   - Lưu `{patient_id}_Reg_U.vtk`, `{patient_id}_Reg_L.vtk` (`:804-808`) và `{patient_id}_lm_Reg_U.mrk.json`, `{patient_id}_lm_Reg_L.mrk.json` (khớp theo nhãn qua `_write_positions`, `:282-306, 810-833`). **Không lưu ma trận biến đổi 4×4.**
   - Cuối batch: nếu `registered == 0` → `raise RuntimeError` để CLI thoát mã lỗi khác 0 (`:1311-1314`).

---

## 3. Bảng đầy đủ mọi hằng số, ngưỡng và cổng kiểm tra (kèm `file:dòng`)

### 3.1. Hằng số cấp module trong `AREG_IOSCBCT/AREG_IOSCBCT.py`

| Tên hằng số / biến môi trường | Giá trị mặc định | Trích dẫn (`SlicerAutomatedDentalTools@73af787`) | Hành vi trong AREG | Lý giải của tác giả trong comment nguồn | Phân loại cho ImplantVN |
|---|---|---|---|---|---|
| `MIN_LANDMARK_PAIRS` | `3` | `AREG_IOSCBCT/AREG_IOSCBCT.py:40` (dùng `:349, :415`) | Soft: `< 3` → bỏ pre-align, đặt `matrix = I` | Rigid 3D thiếu phương trình dưới 3 điểm (1 điểm chỉ tịnh tiến, 2 điểm còn tự do xoay quanh trục) (`:417-419`). | **Bất biến toán học** (`≥3` để fit; cần `≥4` nếu có trim/TRE) — phải **fail closed**, không reset về `I`. |
| `MAX_LANDMARK_RESIDUAL_MM` (`AREG_MAX_LANDMARK_RESIDUAL`) | `10.0` mm | `AREG_IOSCBCT/AREG_IOSCBCT.py:41` (dùng `:424`) | Soft: `> 10` → bỏ pre-align, đặt `matrix = I` | Transform cứng bảo toàn khoảng cách; residual lớn chứng tỏ 2 tập điểm không cùng giải phẫu (`:229-231`). Không nêu nguồn lâm sàng cho con số `10.0`. | **`THAM_SO_MO`** (config bắt buộc, fail closed). |
| `MIN_LANDMARK_SPREAD_RATIO` | `0.10` | `AREG_IOSCBCT/AREG_IOSCBCT.py:49` (dùng `:441`) | Warn-only (`:436-449`), vẫn giữ ma trận | Tỉ số giá trị kỳ dị `σ₂/σ₁`: cả cung răng ~`0.32`, nửa cung ~`0.15`, 3 điểm răng cửa `0.05–0.09`; gần thẳng hàng làm xoay quanh trục phụ thuộc hoàn toàn vào nhiễu mà residual không lộ (`:43-49`). | **`THAM_SO_MO`** (hiệu chuẩn theo ca cấy ghép 1 răng / bán hàm; fail closed ở contract A3-02). |
| `MIN_NORMAL_AGREEMENT` (`AREG_MIN_NORMAL_AGREEMENT`) | `0.5` (`cos 60°`) | `AREG_IOSCBCT/AREG_IOSCBCT.py:57` (dùng `:659`) | Lọc từng cặp điểm ICP (`dot > 0.5`) | Trong cắn khít (*closed bite*), mặt nhai 2 hàm cách nhau 1–3 mm nhưng pháp tuyến ngược chiều; thiếu lọc này IOS hàm trên khóa nhầm vào hàm dưới mà fitness vẫn gần 100% (`:51-56`). Không nêu chứng minh lâm sàng cho `0.5`. | **`THAM_SO_MO`** (tham số thuật toán, cần test trên phantom closed-bite). |
| `MIN_ICP_FITNESS` (`AREG_MIN_ICP_FITNESS`) | `0.05` (5%) | `AREG_IOSCBCT/AREG_IOSCBCT.py:62` (dùng `:1270`) | **Hard gate duy nhất** (`raise RuntimeError`, `:1271-1278`) | Cố tình đặt rất thấp vì IOS mang ~60% lợi không có đối ứng trên bề mặt CBCT (`:59-61`). Không có căn cứ lâm sàng cho mức sàn 5%. | **`THAM_SO_MO`** (quá lỏng nếu làm cổng duy nhất; phải kết hợp TRE + drift). |
| `CBCT_CROP_MARGIN_MM` (`AREG_CBCT_CROP_MARGIN`) | `25.0` mm | `AREG_IOSCBCT/AREG_IOSCBCT.py:71` (dùng `:1240, :1242`) | Cắt ROI trên điểm bề mặt CBCT | Loại nền sọ, đốt sống, thân xương hàm khỏi `cKDTree`; biên phải trùm qua mão + lợi IOS + sai số tiền căn chỉnh vài mm (`:64-70`). | **`THAM_SO_MO`** (tham số ROI/hiệu năng, không phải ngưỡng lâm sàng). |
| `SURFACE_THRESHOLD` (`AREG_CBCT_SURFACE_THRESHOLD`) | `None` (auto half-max; fallback `400.0`) | `AREG_IOSCBCT/AREG_IOSCBCT.py:92` (dùng `:946, :960`) | Override hoặc `0.5*(enamel+soft)`, fallback `400.0` | Đo trên 1 ca thật: ngưỡng cố định 400 trượt 2.2 mm do quầng partial-volume & xương ổ răng; ngưỡng nửa cực đại chỉ dịch 0.7 mm (`:73-91`). | **`THAM_SO_MO`** (fallback `400.0` không an toàn cho CBCT chưa hiệu chuẩn HU; ưu tiên mask răng từ DentalSegmentator). |
| `ENAMEL_PROBE_RADIUS_VOXELS` | `2` voxel | `AREG_IOSCBCT/AREG_IOSCBCT.py:97` (dùng `:870, :915`) | Cửa sổ `5×5×5` voxel quanh landmark | Đủ rộng nếu landmark lệch 1–2 voxel khỏi mão, đủ hẹp không chạm răng kế cận (`:94-96`). Giả định ngầm spacing ~0.3 mm! | **`THAM_SO_MO`** (nên cấu hình theo **mm** rồi quy đổi qua `Volume.spacing`). |
| `SOFT_TISSUE_BAND` | `(-300.0, 300.0)` | `AREG_IOSCBCT/AREG_IOSCBCT.py:102` (dùng `:889`) | Lọc voxel mô mềm để tính `soft` | Nước ở 0 HU, xương xốp > 300 HU nên dải này chứa niêm mạc/lợi/cơ (`:99-101`). **Mâu thuẫn** với comment `:88-91` nói hoạt động trên CBCT không theo HU. | **`THAM_SO_MO`** (chỉ đúng khi CBCT theo thang HU). |
| `GINGIVA_LABELS` | `(0, 33)` | `AREG_IOSCBCT/AREG_IOSCBCT.py:106` (dùng `:565`) | Loại điểm không phải răng khi có `Universal_ID` | Hệ đánh số Universal: 1–32 là răng, 33 là lợi, 0 chưa gán nhãn (`:104-105`). | Quy ước schema của `CrownSegmentationcli` (tùy chọn nếu IOS có nhãn). |
| `MIN_CROWN_SHARE` | `0.10` (10%) | `AREG_IOSCBCT/AREG_IOSCBCT.py:111` (dùng `:567`) | `< 10%` → bỏ nhãn, đăng ký toàn bộ lưới IOS | Quét phân đoạn tốt để lại ~40% là mão; dưới 10% là phân đoạn không tin cậy (`:108-110`). | **`THAM_SO_MO`** (cần cẩn trọng với ca mất răng nhiều/bán hàm ít răng). |
| `MAX_ICP_LANDMARK_DRIFT_MM` (`AREG_MAX_ICP_LANDMARK_DRIFT`) | `1.0` mm | `AREG_IOSCBCT/AREG_IOSCBCT.py:121` (dùng `:267`) | **Warn-only** (`:248-251, :268`) | Kiểm tra độc lập duy nhất mà ICP không tự chấm điểm mình; phát hiện trượt dọc mặt nhai trơn (`:113-120`). Chưa có kiểm định lâm sàng cho mức `1.0` mm; lại đo trên landmark *đã fit*, không phải *held-out*. | **`THAM_SO_MO`** (config bắt buộc có người duyệt; phải là **hard gate** kết hợp TRE *held-out*). |
| `LANDMARK_OUTLIER_IMPROVEMENT` (`AREG_LANDMARK_OUTLIER_IMPROVEMENT`) | `0.75` | `AREG_IOSCBCT/AREG_IOSCBCT.py:142` (dùng `:384`) | Loại 1 cặp mỗi vòng nếu `best <= 0.75 * rms` | Đo trên 1 ca thật có `UR3O` lệch ~10 mm: bỏ 1 điểm hạ RMS từ 4.8 → 2.8 mm (`0.58×`), chứng minh cần đo mức cải thiện thực thay vì chỉ ngưỡng z-score (`:123-141`). | **`THAM_SO_MO`** (kinh nghiệm từ 1 ca, cần kiểm chứng rộng). |
| `LANDMARK_OUTLIER_FLOOR_MM` (`AREG_LANDMARK_OUTLIER_FLOOR`) | `3.0` mm | `AREG_IOSCBCT/AREG_IOSCBCT.py:143` (dùng `:383`) | Điều kiện cần để loại outlier (`res > 3.0`) | Tránh loại nhầm điểm chỉ có nhiễu nhỏ trên một fit vốn đã tốt (`:139-141`). | **`THAM_SO_MO`**. |
| `MIN_LANDMARK_PAIRS_AFTER_TRIM` | `4` | `AREG_IOSCBCT/AREG_IOSCBCT.py:149` (dùng `:371`) | Chặn dưới khi lặp loại outlier | Dừng ở 4 cặp để giữ ít nhất 1 cặp dư thừa: ở 3 cặp, fit rigid luôn khớp chính xác nên không còn thấy phần dư lỗi (`:145-148`). | **Nguyên lý toán/thống kê hợp lý** (nên giữ `≥4` trong `ivn/reg.py`). |
| `CHECK_LANDMARKS_ON_ENAMEL` (`AREG_CHECK_LANDMARKS_ON_ENAMEL`) | `True` (`"1"`) | `AREG_IOSCBCT/AREG_IOSCBCT.py:168` (dùng `:902`) | Bật/tắt lọc landmark CBCT theo ảnh | Đo trên 1 ca: `UR3O=316` (mô mềm) và `UL3O=1050` (xương) dưới ngưỡng `1072`; loại 2 điểm hạ RMS hàm trên 4.8 → 2.7 mm (`:151-167`). | Cờ thuật toán (khi dùng mask răng DentalSegmentator, có thể thay bằng kiểm tra khoảng cách tới mask răng). |
| `ICP_SETTLED_SHIFT_MM` (`AREG_ICP_SETTLED_SHIFT`) | `1e-3` mm (`1 µm`) | `AREG_IOSCBCT/AREG_IOSCBCT.py:180` (dùng `:705`) | Tiêu chí dừng ICP | Thay cho tiêu chí `ΔRMSE & Δfitness < 1e-8` (không bao giờ đạt trên ca thật, quay vòng 1900+ vòng mất ~100s); `1 µm` nhỏ hơn 300 lần so với voxel 0.3 mm (`:170-179`). | Tham số hội tụ số học (hợp lý, không phải ngưỡng lâm sàng). |
| `ICP_SETTLED_ITERATIONS` | `3` | `AREG_IOSCBCT/AREG_IOSCBCT.py:181` (dùng `:677, :709`) | Số vòng liên tiếp `shift < 1e-3` mm | Đảm bảo hội tụ ổn định, không dừng do 1 bước nhỏ ngẫu nhiên (`:170-171`). | Tham số hội tụ số học. |
| `ICP_MAX_ITERATIONS` (`AREG_ICP_MAX_ITERATIONS`) | `300` | `AREG_IOSCBCT/AREG_IOSCBCT.py:188` (dùng `:756`) | Trần số vòng lặp ICP (warn nếu chạm trần) | Ca thật hội tụ sau 20–60 vòng; quá 300 vòng là đang quay vòng (giảm từ trần cũ 2000) (`:183-187`). | Tham số bộ giải số học. |

### 3.2. Ngưỡng & hằng số viết cứng nội tuyến (inline) trong `AREG_IOSCBCT.py`

| Vị trí (`SlicerAutomatedDentalTools@73af787`) | Giá trị | Ý nghĩa & ghi chú |
|---|---|---|
| `AREG_IOSCBCT/AREG_IOSCBCT.py:719` vs `:1247, :1253` | `max_dist = 1.5` (mặc định hàm) vs **`1.0` mm** (lúc `main()` gọi) | Bán kính bắt cặp láng giềng ICP. **Cảnh báo:** `1.0` mm nhỏ hơn sai số pre-align điển hình (2–4 mm được tác giả nhắc ở `:69, :127`), dễ làm đói cặp điểm nếu không dùng lịch giảm dần (*coarse-to-fine*). **`THAM_SO_MO`**. |
| `AREG_IOSCBCT/AREG_IOSCBCT.py:594` | `rank < 6` | Chặn hệ phương trình tuyến tính point-to-plane suy biến → fallback sang Procrustes point-to-point. Bất biến đại số tuyến tính (6 DOF). |
| `AREG_IOSCBCT/AREG_IOSCBCT.py:600` | `np.linalg.norm(omega) > 0.5` rad (~28.6°) | Chặn bước xoay tuyến tính hóa quá lớn (vi phạm xấp xỉ góc nhỏ do outlier kéo) → fallback sang Procrustes. Tham số số học. |
| `AREG_IOSCBCT/AREG_IOSCBCT.py:617-619` | `np.linalg.det(R) < 0` | Khử phản chiếu trong bước Kabsch SVD (`vt[-1, :] *= -1`). Bất biến SO(3). *(Nhưng không dùng để cảnh báo/từ chối mesh IOS bị gương!)* |
| `AREG_IOSCBCT/AREG_IOSCBCT.py:681` | `n_pairs < 3` | Dừng sớm vòng lặp ICP khi quá ít cặp hợp lệ. Bất biến tối thiểu của rigid 3D. |
| `AREG_IOSCBCT/AREG_IOSCBCT.py:510` | `kept < 3` | Nếu ROI cắt quanh landmark còn `< 3` điểm CBCT → fallback dùng lại toàn bộ bề mặt CBCT. |
| `AREG_IOSCBCT/AREG_IOSCBCT.py:776` | `round(fitness, 3)` | Lượng tử hóa fitness tới `0.1%` trước khi phân định hòa bằng `-inlier_rmse` giữa `sign=+1` và `sign=-1`. |
| `AREG_IOSCBCT/AREG_IOSCBCT.py:960` | `400.0` | Ngưỡng isosurface fallback nếu không đọc được độ tương phản men–mô mềm. **`THAM_SO_MO`** (không an toàn trên CBCT non-HU). |

*(Tham chiếu thêm các ngưỡng thượng nguồn nếu quan tâm: `Auto_IOSCBCT` resample CBCT về `[0.3, 0.3, 0.3]` mm tại `AREG/AREG_Method/IOSCBCT.py:596`; `ALI_CBCT` dùng `spacing=[1, 0.3]`, `agent_FOV=[64,64,64]`, `spawn_radius=10` tại `:298-301`, ngân sách `DEFAULT_MAX_STEPS=1000`, `STALL_STEPS=64` tại `ALI_CBCT/ALI_CBCT_utils/agent.py:27, 43`; `ALI_IOS` dùng `REFINE_LIMIT=3.0` mm tại `ALI_IOS/ALI_IOS.py:115` và sửa đảo nhãn hàm với `SAME_TOOTH_MM=12.0`, `MIN_SPLIT_TEETH=3`, `MOSTLY_OTHER_ARCH=0.05`, `MIN_TOOTH_POINTS=2000` tại `ALI_IOS/ALI_IOS_utils/surface.py:215-233`.)*

---

## 4. Hệ tọa độ (Slicer RAS vs CBCT_LPS, VTK/ITK) & ánh xạ sang `ivn.frames`

| Thành phần trong `SlicerAutomatedDentalTools@73af787` | Hệ tọa độ & quy ước ma trận | Trích dẫn nguồn | Rủi ro / Bẫy khi tích hợp vào ImplantVN |
|---|---|---|---|
| **CBCT volume & `ijk_to_lps`** | **LPS (mm)** theo chuẩn ITK/SimpleITK (`direction @ diag(spacing)`, `origin`). Mảng numpy thứ tự `(k, j, i)`, transpose `(2, 1, 0)` thành `(i, j, k)` trước khi `pv.wrap(...).contour()` rồi `.transform(ijk_to_lps)`. | `AREG_IOSCBCT/AREG_IOSCBCT.py:976-1005` | Trùng khớp với `ivn.geom.dicom_io.Volume(data[k,j,i], affine voxel→LPS mm)`. Lưu ý thứ tự trục `(k,j,i)` vs `(i,j,k)` khi trích isosurface (vd `skimage.measure.marching_cubes` trả tọa độ theo đúng thứ tự trục mảng đầu vào!). |
| **File landmark `.mrk.json`** | Các CLI nội bộ (`ALI_CBCT`, `ALI_IOS`, `ADTLib`) đều ghi `"coordinateSystem": "LPS"`. **NHƯNG** `_labeled_landmarks` và `get_landmarks` trong `AREG_IOSCBCT` **KHÔNG hề đọc trường `coordinateSystem`!** | `ALI_CBCT/ALI_CBCT_utils/io.py:39`; `ALI_IOS/ALI_IOS_utils/io.py:74`; `ADT/ADTLib/io/landmarks.py:92`; `AREG_IOSCBCT/AREG_IOSCBCT.py:191-200, 835-845` | **BẪY NGHIÊM TRỌNG:** Nếu bác sĩ đặt fiducial trong 3D Slicer và lưu `.mrk.json` ở hệ `"RAS"`, đọc thẳng sẽ bị đảo dấu `(-x, -y, +z)` (xoay 180° quanh trục Z). Trong ImplantVN **bắt buộc** đọc `coordinateSystem`: nếu `"RAS"` → chuyển qua `ivn.frames.ras_to_lps_points`; nếu khác `"LPS"`/`"RAS"` → fail closed! |
| **Lưới IOS `.vtk` và phép nhân ma trận VTK/PyVista** | Legacy `.vtk` không có header hệ tọa độ. `AREG_IOSCBCT` chỉ yêu cầu IOS mesh và IOS landmarks nằm trong **cùng một hệ cục bộ IOS**, sau đó biến đổi thẳng sang hệ **CBCT_LPS** của `cbct_surface`. Biến đổi điểm dạng `p' = (M @ [p, 1]^T)[:3]` (tức `[p, 1] @ M.T`, khớp `ivn.frames.apply`). Pháp tuyến biến đổi bằng `N @ R.T`. | `AREG_IOSCBCT/AREG_IOSCBCT.py:262, 451, 699, 701, 792, 816` | `N @ R.T` chỉ đúng khi `R` trực giao (`R^{-T} = R`). Không có kiểm tra hậu nghiệm `det(R)=+1` trên ma trận tổng `T_icp @ T_init`. Trong ImplantVN, **mọi transform trả ra phải qua `ivn.frames.assert_rigid(T_total)`**. |
| **3D Slicer UI vs file `.tfm` (ITK)** | 3D Slicer vận hành bên trong bằng **RAS**; file `.tfm` của ITK dùng **LPS** và lưu **ma trận nghịch đảo** (resampling *output → input*). `Review.py` đổi bằng `flip = diag(-1,-1,1,1); lps = flip @ ras @ flip` rồi `nudge.GetInverse()`; `ASO_IOS` nghịch đảo trước khi ghi `.tfm`. | `AREG/AREG_Method/Review.py:594-607`; `ASO_IOS/ASO_IOS_utils/utils.py:172-184` | Khớp công thức `ivn.frames.lps_to_ras_matrix` / `ras_to_lps_matrix` (`ivn/frames.py:10, 25-33`). Theo luật cứng `AGENTS.md` §2.2, **cấm tuyệt đối** tự viết `diag(-1,-1,1,1)` hay `* -1` trong `ivn/reg.py` hoặc `slicer/` — mọi chuyển đổi RAS↔LPS chỉ gọi `ivn.frames`. Đồng thời quy ước rõ chiều ma trận của `ivn.reg` là **forward point transform** `p_lps = apply(T_ios_to_cbct, p_ios)` (KHÔNG dùng quy ước nghịch đảo của ITK resampler trong API lõi). |

---

## 5. Model / trọng số ngoài tải lúc chạy (URL, định dạng, dung lượng & license)

> **Điểm mấu chốt:** Lõi `AREG_IOSCBCT/AREG_IOSCBCT.py` (và chế độ `Reg_IOSCBCT`) **KHÔNG tải hay dùng bất kỳ model/trọng số AI nào** (`AREG/AREG_Method/IOSCBCT.py:422-423`: `getModelUrl()` trả `None`). Các URL dưới đây chỉ được tải bởi tầng điều phối `Semi_IOSCBCT` / `Auto_IOSCBCT` để sinh phân đoạn mão IOS, định hướng thô, và tự động tìm landmark:

| Thành phần & chế độ dùng | URL tải chính xác trong mã nguồn (`73af787`) | Trích dẫn nguồn | Định dạng & dung lượng (kiểm GitHub API 05/12/2026) | License mã nguồn repo | License trọng số / dữ liệu |
|---|---|---|---|---|---|
| **Lõi `AREG_IOSCBCT`** (`Reg_IOSCBCT`) | *Không tải model* | `AREG/AREG_Method/IOSCBCT.py:422-423` | Không có | `LICENSE` gốc = **3D Slicer License v1.0** (BSD-style, *research only*, `LICENSE:1-196`; `AREG_IOSCBCT.xml:9`: `Slicer`); **lưu ý mâu thuẫn:** `README.md:920` ghi "Apache Licence Version 2.0" nhưng trỏ vào chính `LICENSE` này. | *Không áp dụng* (không có weights) |
| **ALI_CBCT weights** (`Semi_IOSCBCT`, `Auto_IOSCBCT` — 8 gói zip) | `https://github.com/DCBIA-OrthoLab/SlicerAutomatedDentalTools/releases/download/v0.1-v2.0_models/{Cranial_Base,Lower_Bones_1,Lower_Bones_2,Lower_Left_Teeth,Lower_Right_Teeth,Upper_Bones_v2,Upper_Left_Teeth_v2,Upper_Right_Teeth_v2}.zip` *(và URL cũ còn sót trong `IOSCBCT.getALIModelList`: `https://github.com/lucanchling/ALI_CBCT/releases/download/models_v01/`)* | `ADT/ADTLib/model_registry.py:14-17`; `AREG/AREG_Method/IOSCBCT.py:117-121, 190-199, 510-519` | PyTorch `.pth` (MONAI 3D `DenseNet` Deep RL, 2 scales/landmark; `ALI_CBCT_utils/brain.py:39-63, 165-168`). **Tổng 8 zip ≈ 12.87 GB** (riêng 4 zip răng ≈ **7.67 GB**). | 3D Slicer License v1.0 (repo chính) | **`CHƯA XÁC MINH`** (Release `v0.1-v2.0_models` không ghi license trọng số) |
| **ALI_IOS / ALIDDM weights** (`Semi_IOSCBCT`, `Auto_IOSCBCT`) | `https://github.com/baptistebaquero/ALIDDM/releases/download/v1.0.3/Models.zip` | `ADT/ADTLib/model_registry.py:78`; `AREG/AREG_Method/IOSCBCT.py:200, 520` | PyTorch `.pth` (MONAI 2D `UNet` 4 kênh cho render đa góc PyTorch3D: `Lower/Upper_{O,C}_model.pth`; `ALI_IOS/ALI_IOS.py:703-715`). **189.45 MB**. | **Không có file LICENSE** trên repo `baptistebaquero/ALIDDM` (`CHƯA XÁC MINH`) | **`CHƯA XÁC MINH`** (không ghi trong repo hay release) |
| **PreASO CBCT weights** (`Auto_IOSCBCT` khai báo tải, nhưng **`PRE_ASO_CBCT.py` tại `73af787` KHÔNG còn đọc `model_folder`**!) | `https://github.com/lucanchling/ASO_CBCT/releases/download/v01_preASOmodels/PreASOModels.zip` | `ADT/ADTLib/model_registry.py:74`; `AREG/AREG_Method/IOSCBCT.py:114, 505`; đối chiếu `ASO_CBCT/PRE_ASO_CBCT/PRE_ASO_CBCT.py:182-277` | `.ckpt` (`IOSCBCT.py:80`), **409.80 MB** (thực tế không dùng ở `73af787`). | **Không có file LICENSE** trên `lucanchling/ASO_CBCT` (`CHƯA XÁC MINH`) | **`CHƯA XÁC MINH`** |
| **ASO CBCT Gold reference** (`Auto_IOSCBCT`) | `https://github.com/lucanchling/ASO_CBCT/releases/download/v01_goldmodels/{Occlusal_Midsagittal_Plane,Frankfurt_Horizontal_Midsagittal_Plane}.zip` | `ADT/ADTLib/model_registry.py:30-32`; `AREG/AREG_Method/IOSCBCT.py:53-54, 506-507` | Scan CBCT tham chiếu + `.mrk.json` (**55.72 MB** / **174.38 MB**). | Không có file LICENSE trên `lucanchling/ASO_CBCT` | **`CHƯA XÁC MINH`** |
| **ASO IOS Gold reference** (`Auto_IOSCBCT`) | `https://github.com/HUTIN1/ASO/releases/download/v1.0.0/Gold_file.zip` | `ADT/ADTLib/model_registry.py:35`; `AREG/AREG_Method/IOSCBCT.py:508` | `Upper_gold.vtk` + JSON landmarks (**5.17 MB**). | `Apache-2.0` (`HUTIN1/ASO`) | **`CHƯA XÁC MINH`** (release không ghi license dữ liệu riêng) |
| **CrownSegmentation (`dentalmodelseg` / `ShapeAXI`)** (`Semi_IOSCBCT`, `Auto_IOSCBCT`) | Cài từ PyPI `shapeaxi>=2.0.2` + wheel PyTorch3D từ `https://ImageMindAnalytics.github.io/pytorch3d-wheels/simple/`; gọi `dentalmodelseg --model latest` (tải trọng số ở runtime bởi thư viện `shapeaxi`). | `ADT/ADTLib/env/install_pytorch.py:35, 385`; `AREG/AREG_Method/IOSCBCT.py:258-270`; `ALI_IOS/ALI_IOS_utils/segmentation.py:106-109` | PyTorch Lightning (`DentalModelSeg`), tải nội bộ bởi `shapeaxi`. | `Apache-2.0` (`ImageMindAnalytics/ShapeAXI`, `SlicerDentalModelSeg`) | **`CHƯA XÁC MINH`** (trọng số tải động từ ngoài repo ADT, không khai báo license trong ADT) |
| **Dữ liệu test mẫu `AREG_IOSCBCT`** (chỉ khi bấm nút Test Files) | `https://github.com/DCBIA-OrthoLab/SlicerAutomatedDentalTools/releases/download/AREG_IOSCBCT/{TestFile,RegTestFiles}.zip` | `ADT/ADTLib/model_registry.py:69`; `AREG/AREG_Method/IOSCBCT.py:153, 387, 464` | Scan + landmarks mẫu (**222.37 MB** mỗi zip). | 3D Slicer License v1.0 | **`CHƯA XÁC MINH`** |

> **Kết luận chiến lược cho ImplantVN:** **KHÔNG tải hay phụ thuộc** vào hệ sinh thái model 8–13 GB chưa rõ license của `ALI_CBCT` / `ALIDDM` / `ShapeAXI` cho `ivn/reg.py`. ImplantVN đã có **DentalSegmentator** (`Apache-2.0` code + `CC BY 4.0` weights trên Zenodo `10829674`, đã ghi trong `THIRD_PARTY.md`) để tách răng CBCT, và bác sĩ/UI Slicer cung cấp 3–6 landmark khởi tạo (hoặc bán tự động sau này) trực tiếp cho lõi đăng ký thuần Python!

---

## 6. Phân rã phụ thuộc & khả năng port sang Python thuần (Windows x64 + macOS ARM64)

### 6.1. Ma trận phụ thuộc theo thành phần

| Thành phần nguồn | Phụ thuộc gốc trong `SlicerAutomatedDentalTools@73af787` | Có cần cho `ivn/reg.py`? | Phương án thay thế thuần Python cho ImplantVN (Win x64 + Mac ARM64) |
|---|---|---|---|
| `AREG.py`, `IOSCBCT.py`, `Review.py`, `ADTEnvSetup.py`, `Progress.py` | **3D Slicer (`slicer`, `qt`, `MRML`)**, `SlicerConda`, **WSL2 bắt buộc trên Windows** (`AREG.py:3115-3142`), `PyTorch`, `PyTorch3D` (wheel riêng ngoài PyPI, `install_pytorch.py:35`), `MONAI==1.3.2`, `shapeaxi>=2.0.2`, `ocnn==2.2.1` | **KHÔNG** (chỉ là UI/pipeline tiền xử lý tự động hóa của Slicer) | Giao diện Slicer của ImplantVN ở `slicer/ImplantVN` (A9-01/A9-04) chỉ gọi API Python `ivn.reg.*`, không chứa logic tính toán (`docs/ARCHITECTURE.md:63`). |
| Đọc CBCT & dựng `ijk_to_lps` (`AREG_IOSCBCT.py:976-984`) | `SimpleITK` | Thay trực tiếp | Dùng sẵn `ivn.geom.dicom_io.Volume(data, affine, spacing)` (`pydicom` + `numpy`, đã có ở A1-00). |
| Đọc/ghi mesh IOS (`AREG_IOSCBCT.py:804-808, 1210-1211`) | `pyvista==0.47.3` (`AREG.py:1704`), `vtk` | Thay trực tiếp | Dùng `ivn.mesh_io.load_mesh` (A1-04) + `ivn.mesh_qc` (A1-03), nhận thẳng `(vertices[N,3], faces[M,3])` dạng `numpy.ndarray`. |
| Khớp rigid theo landmark (`_fit_rigid`, `:309-328`) | `vtk.vtkLandmarkTransform` | Thay trực tiếp | **Thuần `numpy.linalg.svd` (Kabsch/Umeyama)** (~15 dòng; chính `AREG_IOSCBCT.py:609-624` đã tự viết sẵn Kabsch bằng `numpy`!), bổ sung kiểm tra `det(R)` phát hiện gương & tỉ lệ scale + `ivn.frames.assert_rigid`. |
| Tính pháp tuyến đỉnh (`_point_normals`, `:524-542`) | `pyvista.PolyData.compute_normals` (`vtkPolyDataNormals`) | Thay trực tiếp | **Thuần `numpy`**: tổng có trọng số diện tích (cross product cạnh tam giác `np.cross(v1-v0, v2-v0)`) cộng dồn về 3 đỉnh bằng `np.add.at` rồi chuẩn hóa đơn vị (~12 dòng, không cần VTK/PyVista!). |
| Trích bề mặt răng CBCT (`:1001-1004`) | `pyvista.wrap(...).contour()` (VTK Marching Cubes) | Cần thay gọn nhẹ | 2 lựa chọn sạch & tôn trọng giới hạn 16 GB RAM (`ENVIRONMENT.md` §2.8): **(a) Ưu tiên:** nhận trực tiếp bề mặt/điểm biên + pháp tuyến gradient từ **mask răng `LabelMap`** (A2 DentalSegmentator) hoặc **crop ROI CBCT trước** rồi trích isosurface bằng `scikit-image.measure.marching_cubes` (BSD-3-Clause, wheel sẵn cho Win/Mac/Py3.10–3.13); **(b) Dự phòng không thêm thư viện:** tính bề mặt voxel biên + pháp tuyến từ gradient đã làm mượt (`scipy.ndimage.gaussian_filter` + `np.gradient`) trên khối ROI đã crop, hoặc dùng trực tiếp `trimesh` nếu A1-04 đã thêm. |
| **Toàn bộ lõi thuật toán đăng ký:** lọc `on_enamel`, `surface_threshold`, `_landmark_spread_ratio`, leave-one-out outlier trim, `_Target.Around`, `_point_to_plane_step`, `_point_to_point_step`, `_icp_run`, dual-sign normal disambiguation, `_report_landmark_drift` (`:216-279, 331-405, 462-802, 847-966`) | **Chỉ dùng `numpy` + `scipy.spatial.cKDTree` + `scipy.spatial.transform.Rotation`** | **PORT TRỰC TIẾP** | **100% tương thích sẵn với `requirements.txt` hiện tại** (`numpy`, `scipy`) trên cả macOS ARM64, Windows x64 và Python của 3D Slicer (chú ý tương thích `numpy 1.x/2.x` theo `ENVIRONMENT.md` §2.5). |

### 6.2. So sánh: Thuần `numpy + scipy` (kiểu AREG) vs thêm `Open3D` cho `ivn/reg.py`

- **`numpy + scipy` (Khuyến nghị làm lõi chính cho `ivn/reg.py`):**
  - **Không thêm dependency C++ nặng**, không xung đột ABI trong Python của 3D Slicer trên Windows hay macOS ARM64 (Python 3.10–3.13).
  - Hỗ trợ tự nhiên toàn bộ cơ chế đặc thù nha khoa mà `AREG_IOSCBCT` đã kiểm chứng trên ca thật: lọc đối ứng theo hướng pháp tuyến (`dot > MIN_NORMAL_AGREEMENT` chống khóa nhầm hàm đối diện), thử 2 chiều cuốn lưới (`sign = ±1`), dừng theo độ dịch chuyển đỉnh tối đa (`ICP_SETTLED_SHIFT_MM`), `cKDTree(workers=-1)` tận dụng đa nhân CPU.
- **`Open3D` (MIT — dùng làm tham chiếu/benchmark, không bắt buộc vào core):**
  - Ưu điểm: ICP C++ rất nhanh, có sẵn hàm tổn thất kháng ngoại lai (`TukeyLoss`, `HuberLoss`) và FPFH+RANSAC đăng ký toàn cục (như `MRI2CBCT` của ADT dùng, `README.md:512`).
  - Nhược điểm: gói binary rất nặng (>150 MB), hay trễ hỗ trợ Python mới / xung đột thư viện động khi cài vào Python của 3D Slicer trên Windows, và `registration_icp` mặc định **không** có sẵn bộ lọc hướng pháp tuyến chống khóa hàm đối diện hay cơ chế thử 2 chiều cuốn như AREG.

---

## 7. Lỗi đã biết, trường hợp biên & cảnh báo (từ comment tác giả và kiểm toán độc lập)

### 7.1. Các lỗi thực tế tác giả đã ghi nhận & xử lý trong `73af787`

1. **Khóa nhầm hàm đối diện khi cắn khít (*closed bite*):** Răng hai hàm cách 1–3 mm, nằm gọn trong bán kính tìm kiếm ICP; bỏ qua pháp tuyến làm IOS hàm trên bám vào hàm dưới mà fitness vẫn > 90%, RMSE < 0.5 mm (`AREG_IOSCBCT.py:51-56`, minh họa kiểm thử tại `AREG_IOSCBCT/Testing/Python/test_ioscbct_registration.py:116-144`).
2. **Ngưỡng cố định 400 HU làm trượt cung răng trên quầng partial-volume / xương ổ răng:** Đo ca thật cho thấy trượt 2.2 mm ra xa landmark trong khi khoảng cách bề mặt trung vị vẫn giảm 0.09 mm (`AREG_IOSCBCT.py:73-80, 118-120`).
3. **Một landmark sai kéo nghiêng toàn bộ cung răng:** `UR3O` lệch ~10 mm làm RMS hàm trên tăng 2.8 → 4.8 mm; phần dư bị bình phương tối thiểu dàn đều nên ngưỡng dựa trên bội số trung vị không bắt được, phải dùng *leave-one-out* (`AREG_IOSCBCT.py:123-141`).
4. **Landmark thẳng hàng / chỉ nằm vùng răng cửa:** 3 điểm răng cửa có `spread ≈ 0.05–0.09`, khớp cứng đạt residual ≈ 0 mm nhưng góc xoay quanh trục cung răng hoàn toàn do nhiễu quyết định (`AREG_IOSCBCT.py:43-49`, `test_ioscbct_registration.py:281-299`).
5. **ICP quay vòng vô hạn khi dừng bằng `ΔRMSE/Δfitness < 1e-8`:** Trên ca thật hội tụ trong ~60 vòng rồi dao động `3e-5..1e-4` mm hết cả 2000 vòng (~100 giây/hàm/chiều pháp tuyến) (`AREG_IOSCBCT.py:173-179`, `test_ioscbct_registration.py:185-200`).
6. **Chiều cuốn mặt lưới (*face winding*) ngược nhau giữa IOS và CBCT:** Không đoán từ tư thế đầu (dễ nhận nhầm hàm đối diện là đảo ngược), phải chạy cả `sign = +1` và `-1` (`AREG_IOSCBCT.py:726-734`, `test_ioscbct_registration.py:158-170`).
7. **ICP đói điểm trả ma trận đơn vị nhưng vẫn ghi file mang tên "đã đăng ký":** Trước đây làm người dùng tưởng đăng ký thành công (`AREG_IOSCBCT.py:1264-1267`, `test_ioscbct_registration.py:172-182`).
8. **Lệch danh sách landmark & lỗi đặt tên file:** `vtkLandmarkTransform` trả identity âm thầm khi số điểm 2 bên khác nhau (`:34-39`); `_write_positions` từng gán nhầm tọa độ nhãn khác (`:285-287`); tên file chứa khoảng trắng thừa `pt_020_T1_L .stl` gây `KeyError: 'ios_lower'` sau khi chạy xong toàn bộ bước trước (`:1029-1034`, `ADTLib/naming.py:83-88`); giới hạn `TIMEPOINT-SUFFIX` chỉ nhận `T0..T2`, bỏ qua âm thầm `T3+` (`:1068-1071`, `ADTLib/naming.py:11-29`); `ALI_IOS` gán nhãn hàm nhầm tạo file mang cả `L` lẫn `Upper` (`:1020-1028`); phân đoạn mão có thể đảo hoàn toàn số thứ tự hàm trên/dưới (`ALI_IOS/ALI_IOS_utils/surface.py:203-233`).
9. **Lỗi nhỏ chưa sửa trong wrapper:** `DisplayAREGIOSCBCT(0)` khởi tạo `nb_progress_total = 0` (`AREG/AREG_Method/IOSCBCT.py:377, 454, 889`) dẫn tới chia cho 0 tại `AREG/AREG_Method/Progress.py:135` nếu `AREG_IOSCBCT` phát sự kiện `PATIENT_DONE`; `load_data` tải `lm_ios_u`, `lm_ios_l` rồi bỏ (`AREG_IOSCBCT.py:1194, 1204-1207`); `PRE_ASO_CBCT` nhận tham số `model_folder` nhưng không dùng (`PRE_ASO_CBCT.py:182-277`).

### 7.2. Các khoảng trống an toàn CHƯA được `AREG_IOSCBCT` xử lý (bắt buộc giải quyết ở ImplantVN)

1. **Không fail-closed cho các cổng chất lượng cốt lõi:** `drift > 1.0 mm` (`:267-274`), `spread < 0.10` (`:441-449`), `not settled` (`:781-785`) chỉ log cảnh báo; `< 3` landmark hoặc `rms > 10 mm` (`:415-430`) chỉ đặt lại ma trận đơn vị rồi vẫn chạy ICP. Điều này **vi phạm trực tiếp luật cứng §2.5 của `AGENTS.md`**.
2. **Không đo TRE trên landmark giữ lại (*held-out*):** `_report_landmark_drift` (`:256-265`) chỉ tính RMS lại trên chính các landmark `kept` đã dùng để fit — không phát hiện tốt lỗi quá khớp hoặc trượt cục bộ ở vùng răng cấy ghép (vd R46/R16).
3. **Không phát hiện phản chiếu (gương), sai scale hoặc sai đơn vị (`×1000`, `÷25.4`, mét/cm):**
   - `AREG_IOSCBCT` không kiểm tra kích thước bounding box IOS, không so sánh tỉ số khoảng cách cặp landmark `d_ios / d_cbct`, và không kiểm tra dấu định thức `det(R)` của phép khớp không ràng buộc trước khi ép về SO(3). Một lưới IOS bị lật gương hoặc sai đơn vị chỉ gây residual lớn → bị reset âm thầm về `I` rồi chạy ICP thất bại với thông báo mơ hồ về fitness!
4. **Không lưu/trả ma trận rigid tổng `T_total = T_icp @ T_init`:** Hai ma trận (`vtkMatrix4x4` và `np.ndarray`) áp nối tiếp rồi vứt bỏ (`:1218-1299`), không kiểm chứng `assert_rigid(T_total)`, nên cả `Review.py` cũng không điều chỉnh được ma trận (`Review.py:220-223, 797`).
5. **Dễ hỏng khi có nhiễu kim loại (*metal artifacts* — mão sứ kim loại, implant cũ, mắc cài):** `_enamel_and_soft_levels` lấy `window.max()` rồi `median(peaks)` (`:879, :891`). Nếu nhiều landmark rơi gần kim loại (3000–30000 HU), `level = 0.5*(enamel+soft)` bị đẩy vọt lên, làm mất bề mặt isosurface các răng thật; tia sáng kim loại cũng tạo mặt giả quanh mão răng khiến ICP bám sai.
6. **Bẫy CBCT không hiệu chuẩn HU:** `SOFT_TISSUE_BAND = (-300.0, 300.0)` (`:102`) giả định thang HU chuẩn; trên CBCT dùng giá trị xám không dấu (vd 0–4095, mô mềm quanh ~1000), `in_band` rỗng hoặc bắt nhầm không khí.
7. **Bỏ qua `coordinateSystem` khi đọc `.mrk.json`:** Nguy cơ xoay ngược 180° quanh trục Z nếu file từ Slicer lưu `"RAS"` (`:191-200`).
8. **Bắt buộc đủ cả 2 hàm trên và dưới:** Cứng nhắc đọc `ios_upper`, `ios_lower`, `cbct_lm_upper`, `cbct_lm_lower`, `ios_lm_upper`, `ios_lm_lower` (`:1194-1215, 1268-1278`). Ca cấy ghép một răng (R46 hoặc R16) thường chỉ cần đăng ký **một hàm** (hoặc hàm đối diện mất răng toàn bộ) → sẽ lỗi `KeyError` ngay.
9. **Ca mất răng nhiều / toàn hàm không răng / quét bán hàm:** `spread < 0.10` xảy ra dễ dàng khi các răng còn lại nằm cùng một phần tư hàm; cần nhận diện rõ và từ chối đăng ký tự động (*fail closed*) thay vì ép khớp sai.
10. **Tốn bộ nhớ RAM khi Marching Cubes toàn đầu:** `load_data` (`:1001-1004`) trích isosurface trên **toàn volume CBCT** (~2.8 triệu đỉnh theo `:468`) rồi mới cắt theo `±25 mm` ở bước sau (`:1240-1243`). Trên máy 16 GB RAM với CBCT `~10⁸` voxel, vi phạm nguyên tắc crop ROI trước của `ENVIRONMENT.md` §2.8.
11. **Một mức `max_dist = 1.0` mm duy nhất:** Khi tiền căn chỉnh còn lệch 2–4 mm (thực tế phổ biến), bán kính 1.0 mm loại bỏ phần lớn điểm đúng ngay vòng đầu; dễ mắc kẹt cực tiểu cục bộ hoặc tụt fitness.

---

## 8. Khuyến nghị cụ thể cho `A3-02` (I004) và `A3-03` (`ivn/reg.py`)

### 8.1. Cho `A3-02` (`ivn/geom/phantom_ios.py`, `ivn/reg.py` stub, `tests/contracts/test_wp07_reg.py`)

1. **Thiết kế phantom cung răng (`ivn/geom/phantom_ios.py`):**
   - Tạo cung răng synthetic **một hàm** (`≥ 8` răng, tọa độ `CBCT_LPS` mm) có hình học đủ đặc trưng 3D (múi răng/rãnh nhai bất đối xứng, không đối xứng trụ/phẳng để ICP point-to-plane đủ hạng `rank = 6` và không trượt tự do dọc cung), đi kèm volume CBCT DICOM viết theo đúng chuẩn `ivn/geom/phantom.py` và lưới bề mặt chuẩn gốc trong `CBCT_LPS`.
   - Xuất mesh IOS đã áp phép biến đổi cứng biết trước `T_gt` (`T_ios_to_cbct = inv(T_gt)` là đáp án giải tích, kiểm qua `ivn.frames.assert_rigid`), kèm tùy chọn:
     - **Nhiễu bề mặt nhỏ** (Gaussian theo pháp tuyến) và **vùng lợi nhân tạo (~50% diện tích)** không có đối ứng trên CBCT (mô phỏng đặc tính thật của IOS mà `AREG_IOSCBCT` ghi nhận).
     - **Hàm đối diện trong tư thế cắn khít** (`opposing_arch_gap_mm ≈ 1.5–2.5` mm, pháp tuyến ngược chiều): test trực tiếp lỗi nghiêm trọng nhất của AREG!
     - **Đảo chiều cuốn mặt lưới** (`invert_winding=True`): kiểm tra tính bất biến theo quy ước xuất STL/PLY.
     - **Các kịch bản bắt buộc phải gate fail** (đúng yêu cầu `I004`): `few_teeth` / landmark gần thẳng hàng (`spread < min_spread`), `reflected=True` (gương `det = -1`), `unit_scale` (`×1000` µm, `×0.001` m, `÷25.4` inch, và thêm `×1.08` lệch scale tinh vi mà `mesh_qc.check_units` không bắt được!), `metal_artifact=True` (vùng >3000 HU + vệt nhiễu quanh 1–2 răng), và `outlier_landmark_mm` (1 landmark lệch ~10 mm để kiểm tra lọc *leave-one-out*).
   - Tách rõ tập landmark thành **`fit_landmarks`** (để căn chỉnh) và **`eval_landmarks` (*held-out*)** (như điểm gần vị trí mất răng R46/R16 — **không** đưa vào thuật toán đăng ký, chỉ dùng đo **TRE giải tích** trong test!).

2. **Hợp đồng `ivn/reg.py` (stub) & cổng kiểm tra (`RegConfig`, `RegistrationResult`):**
   - **Không đặt ngưỡng lâm sàng mặc định ẩn trong code** (`AGENTS.md` §2.6): mọi ngưỡng kiểm định đều là trường bắt buộc trong `RegConfig` (trong test A3-02 gắn rõ nhãn `THAM_SO_MO` kèm nguồn tham khảo AREG và ghi chú chờ bác sĩ/Lead chốt):
     - `max_tre_mm` (`THAM_SO_MO` — trên landmark held-out hoặc cross-validation khi ca thật không tách sẵn)
     - `max_init_residual_mm` (`THAM_SO_MO`, AREG dùng `10.0`)
     - `min_landmark_spread_ratio` (`THAM_SO_MO`, AREG dùng `0.10`)
     - `max_scale_ratio_err` (`THAM_SO_MO` — phát hiện sai đơn vị / scale tinh vi từ tỉ số khoảng cách cặp landmark, vd `|median(d_ios/d_cbct) - 1|`)
     - `min_icp_fitness` (`THAM_SO_MO`, AREG dùng `0.05`, nên nâng cao hơn nhiều khi đã lọc mão/vùng răng)
     - `max_icp_landmark_drift_mm` (`THAM_SO_MO`, AREG dùng `1.0`)
     - `min_normal_agreement` (`THAM_SO_MO`, AREG dùng `0.5`)
     - `icp_max_dist_schedule_mm` (`THAM_SO_MO`, gợi ý đa mức như `(4.0, 2.0, 1.0)` thay vì một mức `1.0` cố định)
   - **API hướng đơn hàm trong `CBCT_LPS`:** `register_ios_to_cbct(cbct_surface_or_volume, ios_vertices, ios_faces, cbct_landmarks_lps, ios_landmarks, config, *, heldout_cbct_landmarks_lps=None, heldout_ios_landmarks=None, ios_crown_mask=None) -> RegistrationResult`. (Ghép 2 hàm qua bite scan để riêng cho A3-04.)
   - **Đầu ra `RegistrationResult`:** `transform_4x4` (`T_total = T_icp @ T_init`, đã qua `ivn.frames.assert_rigid`), `tre_heldout_mm` (`float | None`, không bao giờ trả `0.0` khi thiếu held-out!), `init_landmark_rms_mm`, `final_landmark_rms_mm`, `icp_landmark_drift_mm`, `icp_fitness`, `icp_inlier_rmse_mm`, `landmark_spread_ratio`, `scale_ratio`, `n_landmarks_in`, `n_landmarks_kept`, `normal_sign`, `converged`, `iterations`, `ok`, `failed_gates: tuple[str, ...]`.
   - **Chính sách Fail-Closed:** Vi phạm bất kỳ cổng cứng nào (sai đơn vị qua `mesh_qc.check_units`, phản chiếu `det < 0`, lệch scale `|s - 1| > max_scale_ratio_err`, `< 3` cặp hoặc `spread < min_spread`, `init_rms > max_init_residual`, `fitness < min_fitness`, `drift > max_drift`, `tre > max_tre`, không rigid theo `assert_rigid`) → **từ chối rõ ràng** (`raise RegistrationError` hoặc `ok=False` kèm `transform_4x4=None` tùy quy ước contract A3-02, **không bao giờ** trả ma trận đơn vị hay đánh dấu thành công).

### 8.2. Cho `A3-03` (implement `ivn/reg.py`)

1. **Thuần `numpy` + `scipy` (ưu tiên không thêm dependency C++ nặng):**
   - Khớp rigid + kiểm tra phản chiếu/scale: tính SVD trực tiếp trên ma trận hiệp phương sai `H = X_c^T Y_c` (Umeyama); kiểm tra `scale_ratio = median(||p_i - p_j||_cbct / ||q_i - q_j||_ios)` và so sánh phần dư với `det(R) = +1` so với `det(R) = -1` (nếu phép gương cho phần dư nhỏ hơn hẳn phép xoay thuần → báo lỗi phản chiếu ngay!).
   - Cổng lọc outlier *leave-one-out* của AREG (dừng ở `≥ 4` cặp), chỉ giữ nếu `init_rms <= max_init_residual_mm` và `spread >= min_spread_ratio`.
   - Nếu trích bề mặt trực tiếp từ volume CBCT (không có sẵn bề mặt từ mask răng `LabelMap`): **crop mảng 3D CBCT theo AABB của landmark `± crop_margin_mm` TRƯỚC khi trích isosurface**, tuân thủ giới hạn 16 GB RAM (`ENVIRONMENT.md` §2.8); kẹp trần HU (loại bỏ đỉnh kim loại quá cao) khi tính mức men răng; đọc `spacing` thực để quy đổi bán kính dò từ mm sang voxel.
   - ICP Point-to-Plane đa mức bán kính (`coarse → fine`) dùng `scipy.spatial.cKDTree(workers=-1)`, tính pháp tuyến đỉnh thuần `numpy`, chạy thử 2 chiều `sign ∈ (+1, -1)` lọc `dot > min_normal_agreement`, tuyến tính hóa `lstsq` có guard `rank == 6` và `||ω|| <= 0.5` rad + fallback Kabsch, trọng số kháng ngoại lai (trimmed/Huber) để chịu nhiễu kim loại, dừng theo `max_vertex_shift < 1e-3 mm` trong 3 vòng liên tiếp.
   - Ghép `T_total = T_icp @ T_init`, kiểm tra cuối cùng qua `ivn.frames.assert_rigid(T_total)`. Mọi file JSON landmark (nếu đọc ở lớp I/O) bắt buộc kiểm tra trường `coordinateSystem` và đổi `"RAS"` → `"LPS"` duy nhất qua `ivn.frames.ras_to_lps_points`.
