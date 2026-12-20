# THIRD_PARTY.md
| Thành phần | Version/commit | License code | License weights/data | Dùng ở | Ghi chú |
|---|---|---|---|---|---|
| numpy, scipy, pydicom, matplotlib | xem requirements | BSD/MIT | — | ivn.geom | |
| comtypes | 1.4.8 | MIT | Không có weights/data | Windows UI Automation (tùy chọn) | `requirements-win-agent.txt` |
| 3D Slicer | ≥ 5.8 | BSD-style Slicer | — | UI, seg edit | |
| DentalSegmentator | 90e1ecc (2026-11-24) | Apache-2.0 | CC BY 4.0 (Zenodo 10829674) | WP-04a | CPU-only trên Apple Silicon |
| SlicerAutomatedDentalTools | 73af787 (2026-11-30) | BSD-style | từng release — chưa xác minh | WP-07 | AREG_IOSCBCT |
| ToothSeg (tùy chọn) | b29d101 | Apache-2.0 | CC BY 4.0, train trên ToothFairy2 | WP-02, K20 (`ivn/fdi_assign.py`) | chỉ nghiên cứu nội bộ; K20: ý tưởng DP min-cost FDI (`assign_mincost_tooth_labels.py`), mã viết lại độc lập, không dùng weights; giữ bản quyền gốc (LICENSE Apache-2.0 của repo ToothSeg, không có NOTICE) |
| SlicerAutomatedDentalTools (AREG_IOSCBCT) | ceebe4e (2026-12-07) | 3D Slicer License v1.0 (BSD-style) | không dùng weights/dữ liệu | K19 `ivn/reg_crown.py` | Chỉ lấy ý tưởng chọn đỉnh thân răng (`AREG_IOSCBCT.py:545-576`); code numpy viết độc lập, KHÔNG chép mã. Đã đọc và đối chiếu `:40-125,191-460,462-803,835-1008` (K19.md) |
| Dental-CBCT-Viewer ("DenCT") | 3251032 | MIT (© 2026 Zoltán Dul) | — | K19 (chỉ đối chiếu) | `src/core/registration.ts:96-348` đọc để so với ICP của reg.py; KHÔNG dùng code (TypeScript, thử mô phỏng ICP cắt tỉa cho kết quả không ổn định) |
| DentCraft (port thuật toán sang numpy, không thêm dependency) | 70882f9 (2026-11-16) | MIT OR Apache-2.0 | không có weights | `ivn/margin_line.py` (K21) | port từ `crates/dentcraft-design/src/margin.rs`, `dentcraft-mesh/src/{curvature,path,smooth}.rs`: chi phí k1 khử nhiễu, chuẩn hóa phân vị 95, đường Dijkstra có chặn đỉnh; giữ ghi nguồn trong docstring; không port hành lang góc `corridor_path`/propose/follow/region ở K21 (thay bằng kiểm fail-closed: dao động dọc trục, tự cắt 2D, quấn 1 vòng); snap có dấu, mảng liên thông, pháp tuyến trọng số diện tích (K21b); lệch nhỏ so với Rust: k1 dự phòng dùng H lưới gốc (Rust: lưới đã làm mịn), ngưỡng suy biến khớp |det| > 1e-14 tr^3 |
| Dental-CBCT-Viewer (DenCT) | 3251032 (2026-11-23) | MIT | — | WP K18 (`ivn/guide_body.py`) | Chỉ đọc tham khảo thuật toán (guideBuilder/guideGeom/guideValidate: union − kênh, túi sleeve, kiểm in). KHÔNG port mã trong K18; nếu sau này port `planSleeveSeat`/`validateGuide` phải giữ header MIT + ghi tên tại đây |
| Slicer-FSP | e016978 | không có file LICENSE (README ghi Apache-2.0) | — | WP K18 | Chỉ tham khảo thuật toán bằng lời (clip theo đường cong, Hollow, Margin); KHÔNG chép mã; muốn dùng mã phải báo Owner quyết |
| [Slicer-FSP, D. Trikeriotis](https://doi.org/10.5281/zenodo.18596636) | e016978 | [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0) theo README và CITATION.cff, không có LICENSE/NOTICE ở gốc bản clone | Không phân phối catalog, mesh hay weights. Quyền dùng dữ liệu do bên cung cấp xác nhận riêng. | A11-33 `ivn/catalog.py`, `tests/test_a1133_bone_graft_catalog.py` | Đối chiếu schema `Modules/GenericImplCreator/Resources/Libraries/{Mis-7,Sleeved,Sleeveless}.json`. Adapter viết độc lập thêm đơn vị, mốc Offset, nguồn giấy phép, loại linh kiện, kiểm tra cỡ và vòng. Fixture tự tạo. |
| Dental-CBCT-Viewer và dentistry-implant-planner | 3251032 và 4934dc0 | MIT (© 2026 Zoltán Dul và Gustavo Formento, tương ứng) | Không dùng weights hay dữ liệu | A11-33 `ivn/bone_quality.py`, `ivn/graft_region.py` | Tham khảo hình học lấy mẫu của `src/core/boneQuality.ts` và tỷ lệ tín hiệu trong `dentistry/ridge.py`. Triển khai độc lập, chỉ dùng để hiển thị và cảnh báo. |
| DentCraft crates/dentcraft-design/src/axis.rs | 70882f9 | MIT OR Apache-2.0 | — | K22 (`ivn/insertion.py`) | Chỉ tham khảo ý tưởng (tia che khuất, độ sâu ngang, tìm trục nón); KHÔNG port code; viết độc lập |
| Slicer-FSP RegisterModule.py | e016978 | không có LICENSE | — | K22 | Chỉ đọc (undercut theo góc pháp tuyến); không dùng code |
| Dental-CBCT-Viewer ("DenCT") `src/core/toothSetup.ts` | 3251032 (2026-11-23) | MIT (© 2026 Zoltán Dul) | — | K24 (`ivn/crown_axis.py`) | Chỉ lấy ý tưởng PCA trục mão + định hướng chóp; viết lại độc lập bằng numpy (PCA bề mặt trọng số diện tích, định hướng bằng mask xương, mọi ngưỡng bắt buộc); KHÔNG chép mã, KHÔNG dùng công thức platform centroid+extent/2 (lệch h/4 với nón). Không thêm dependency |
| DentCraft crates/dentcraft-design/src/inner.rs (`gap`) | 70882f9 | MIT OR Apache-2.0 | — | K23 (`ivn/crown_bottom.py`, `smoothstep_s`) | Chỉ công thức khe smoothstep (3 dòng) viết lại độc lập bằng numpy; KHÔNG port lưới độ cao 2D của inner.rs. Giữ ghi nguồn trong docstring |
| DentalSegmentator weights `Dataset112_DentalSegmentator_v100.zip` (~230 MB) + nnU-Net v2 (`nnunetv2`) + PyTorch | Zenodo 10829675 (md5 b71cd523…); nnunetv2/torch từ PyPI | Apache-2.0 (mã extension gaudot/SlicerDentalSegmentator); nnunetv2 Apache-2.0; PyTorch BSD-3 | CC BY 4.0 (weights, Zenodo 10829675) — ghi công tác giả DentalSegmentator | A9-21 `scripts/run_real_segmentation.py`, `ivn/seg_runner.py` | Owner đã duyệt cài (10/12). Cài NGOÀI bundle Slicer (macOS chặn ghi vào Slicer.app) trong `~/ImplantVN_seg/venv`; weights ở `~/ImplantVN_seg/nnUNet_results`; KHÔNG commit weights/model. Kết quả luôn `draft_ai`, chỉ nội bộ |
| dentistry-implant-planner | 4934dc0 | MIT (© 2026 Gustavo Formento) | — | A11-19 `ivn/bone_audit.py` | Đối chiếu sự hiện diện của vỏ mào, quy tắc FOV và công thức p95 sai số biên có hướng từ `dentistry/{ridge,plan_safety,metrics}.py`. Triển khai bằng NumPy/SciPy. |
| DentCraft `crates/dentcraft-design/src/{margin,crown,contacts}.rs` | 70882f9 | MIT (chọn từ MIT OR Apache-2.0) | Không dùng weights/data | A11-31 `ivn/margin_line.py`, `ivn/crown.py`, `ivn/crown_eval.py` | Chuyển đề xuất waypoint theo sector và join_ring sang NumPy, dùng trục do người gọi cung cấp và kiểm vòng IVN. Tính required_thickness tại mẫu thành trong theo pháp tuyến mặt ngoài gần nhất. Tham khảo kiểm lộn mặt trong contacts, không dùng Rust runtime. |
| DentCraft `crates/dentcraft-mesh/src/{bvh,fill,topology}.rs` | 70882f9 | MIT (chọn từ MIT OR Apache-2.0) | Không dùng weights/data | V2-01 `ivn/mesh_selfint.py`, `mesh_offset.py`, `ios_close.py`, `mesh_ops.py` | Chuyển ý tưởng BVH chia trung vị, chiếu theo trục tia và so ba đoạn suy biến sang NumPy. Đối chiếu vá lỗ, quạt mặt và cạnh chung. |
| SimpleITK / GDCM trong 3D Slicer | 2.4.0rc2.dev213 (ITK 5.4, Slicer 5.8.1) | Apache-2.0 / BSD-3-Clause | Không dùng weights/data | A11-31 `ivn/geom/dicom_io.py` | GDCMImageIO tùy chọn khi thiếu codec pydicom. Không cài gói vào core. |

### DentCraft — MIT (A11-31, V2-01)

MIT License

Copyright (c) 2026 Dr. Mahmoud ElNajar and DentCraft contributors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
