# A11-24 — Kiểm tra widget Slicer và chuỗi Trải nghiệm
BSR_READ: x/kb/coverage_manifest.md (bone_measure, dicom_volume), x/tech/functions.sqlite BlueSkyPlan.exe!0x140cfb170, 0x140cfc7c0, 0x140ee7d50, 0x140ee1480, 0x140ee9b30, x/tools/output/BlueSkyPlan_Anatomy/snippets/texts/Launcher_docs_html5_en-us_Splint_Module.htm, 01_Original_Archive-004.7z → BlueSkyPlan4/wizard.xml (setImplantViewUpAsVolume, restoreImplantViewUp).
OSS_READ: Slicer-FSP/Modules/DentImplImaging/DentImplImaging.py:985, SlicerAutomatedDentalTools/GreedyReg/GreedyReg.py:1237, Dental-CBCT-Viewer/src/core/toolManager.ts, DentCraft/crates/dentcraft-workflow/src/lib.rs.
BSR_VS_OSS: Giữ phép đo trong không gian 3D và khôi phục lát như BSR. Dùng TransformModifiedEvent của MRML sau khi editor cập nhật pose, giữ ma trận cứng qua ivn.frames. Line của Slicer 5.8 có sẵn hai đầu mút. Góc vẫn đo giữa hai đoạn theo quy ước ImplantVN.
GENERALIZATION: Phantom đổi pose lưu ↔ trực tiếp, gỡ observer, chặn pose nháp khi sang audit. Kiểm hai script chỉ chứa ASCII. Không đổi ngưỡng hay cổng duyệt.
REAL_CASES: macOS, Slicer 5.8.1 LANG=C, hai mẫu BlueSky real_lower và real_upper. E2E và L5 exit 0, PASS STL nháp 14.132/17.892 mặt và PDF nháp 23.821/23.659 byte. PythonSlicer UTF-8 PASS MPR và lấy mẫu cả hai. Chưa kiểm định lâm sàng.
M4-01 PASS cả hai, bấm ghép lại và đối chiếu transform IOS trên MRML với đề xuất ESTIMATED, chưa có TRE độc lập.
M2-02 PASS cả hai, Red/Yellow/Green bám khi kéo rồi trả pose, góc +30°, sâu 4 mm chỉ dịch lát Red. M2-04 PASS cả hai, thước khoảng cách và góc, 11 mẫu UNCALIBRATED xóa khi pose đổi.
M7-02/M7-03 PASS cả hai ở nhánh chặn IOS thiếu mốc. Dựng đường viền và đáy mão trên trụ mài synthetic trong từng phiên Slicer.
M7-04 PASS cả hai, kênh vít Ti-base nháp lấy đi 11,095/14,582 mm³. M6-03 PASS cả hai, xem trước 0,38 mm và xuất thân+sleeve 0,23 mm RESEARCH ONLY, chặn đầu vào sai. Chưa thử cửa sổ.
| Kiểm tra | Giải tích | Đo được trên cả hai phiên |
|---|---:|---:|
| Đoạn 3–4 / hai đoạn vuông góc / chu vi đa giác đều 72 cạnh R=0,8 mm | 5 mm / 90° / 5,024953 mm | 5,000 mm / 90,00° / 5,024953 mm |
Pytest 3 tệp `38 passed, 1 skipped` (.venv thiếu VTK, probe roundtrip PASS trong PythonSlicer VTK 9.2). Toàn bộ `3233 passed, 41 skipped, 44 warnings` (pydicom). Portability và gate A11-24 OK.
TIẾP: Cần mốc prep, margin và trục do bác sĩ chỉ định để đối chiếu IOS. Rà soát guide_export_panel.refresh vì khi đổi ca có thể giữ last_result của lần xuất trước. Preview được kiểm không ghi đè kết quả xuất.
