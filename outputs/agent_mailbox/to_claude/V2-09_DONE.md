# V2-09 · DICOM, ROI cung và tín hiệu pano · chờ kiểm chéo độc lập
BSR_READ: /Users/dinhphuhuy/Desktop/blue/x/kb/K1_dicom_dossier.md và exhaust/shards/R-{11,15,33}, x/tech/functions.sqlite?immutable=1 BlueSkyPlan.exe!140ad1cd0, 14147c4c0, 140d749e0, 140d74620, 140d74840, 1410f6ac0, 140d76e50, 140d76ee0, 140d4e2d0. x/tools/output/BlueSkyPlan_Anatomy/snippets/texts/BlueSkyPlan4_CNNRuntime_models_models.xml và 01_Original_Archive-004.7z (wizard.xml, models.xml, PE SHA256 7427c8405226…, so assembly 140d75072, float32 14279f098).
OSS_READ: /Users/dinhphuhuy/Desktop/implant/opensource/Dental-CBCT-Viewer/src/core/dicomLoader.ts, toothSetup.ts, measureStats.ts, archDetect.ts (3251032).
BSR_VS_OSS: Dùng IPP chiếu lên pháp tuyến thay sắp theo Z. Đối chiếu góc danh định theo DICOM PS3.3 C.8.15.3.3, lấy dịch từ IPP, nội suy song tuyến tính trong vùng giao. Từ chối thiếu lát, thiếu tag khi shear, tag xung đột, sai số góc lưới >0,01 mm. Không ngoại suy.
R15 dùng mốc cung phải→trái CBCT_LPS thay dấu PCA bất định. Thử cắt 5 lần 7–20 mm, kiểm thành phần lớn nhất ≥ min(50 mm,80%) từng chiều và khe sau >60° trên 360 ô. Chỉ tạo ROI ESTIMATED trên lưới cũ, không cắt hazard hoặc thay nhãn gốc.
R33 tổng hàng float32 cắt về int32 rồi đọc mẫu float32, bỏ hàng/cột cuối. Chọn lát mask nhiều voxel nhất để ghi điểm tham khảo. Không thay centroid FDI. 6 dãy int16 R31-02 kiểm riêng, không áp ngưỡng mask lên ảnh. Đường gợi ý R31 thuộc V2-12.
GENERALIZATION: G1–G3 giữ nguyên. Phantom nghiêng nhiều file và Enhanced CT đảo thứ tự, spacing 0,25/0,5/1 mm, tag shared/per-frame, thiếu/trùng lát, shear phi tuyến, hai hàm và lật trục. Hòa lấy đầu, chẵn lấy giữa thấp, nextafter quanh 0,1f.
| Kiểm | Đáp án giải tích | Đo được |
|---|---|---|
| Landmark 25 hướng × 5 lát, seed 209 | IPP + 2,25x + 3,5y mm | sai số lớn nhất 2,84×10⁻⁷ mm |
| Trường tuyến tính | 4x+8y+3z | khớp mọi voxel |
| Đế dày, 3 tư thế × 2 hàm | hai nhánh 5 và 8 voxel, affine gốc | khớp từng voxel và affine, từ chối phản chiếu |
| R33-02 | vòng lặp vô hướng | khớp 512/512 tín hiệu |
REAL_CASES: LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1 PythonSlicer 3.9.10 PASS real_lower và real_upper. Nạp lại DICOM khớp toàn ảnh và affine bundle, dựng pano từ mốc trung vị nhóm biên nhãn tham chiếu, seed nằm trong mask. Bỏ nhãn răng, FDI not_computable. ROI giữ 4.545.112/4.545.112 và 1.816.861/1.816.861 voxel do thiếu bề rộng hai phía. Cả hai không nghiêng. Phantom Enhanced CT nghiêng trong PythonSlicer sai số góc lưới 0 mm.
Venv chung và PythonSlicer import ivn từ /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/V2-09/ivn/__init__.py.
pytest -q nhóm 5 file → 118 passed, 44 warnings (24 test V2-09). check_portability.py → OK, 0 lỗi.
Chưa nghiệm thu lâm sàng. Cần kiểm chéo Lead và xác nhận máy trạm Windows.
pytest -q -n 4 --dist loadfile tests slicer/ImplantVN/tests → 3703 passed, 43 skipped, 1 xfailed, 54 warnings in 1201.72s. Lượt này thu thập 20 test V2-09 trước bổ sung 4 ca và hoàn thiện kiểm tag Enhanced CT, ROI, alias nhãn.
Bản cuối đã chạy lại nhóm 118 test ở trên và 61 passed bổ sung (geometry, seg_runner, fdi_assign, pano_step), cùng hai ca PythonSlicer. check_wp_gate.py --wp V2-09 --base main → OK.
