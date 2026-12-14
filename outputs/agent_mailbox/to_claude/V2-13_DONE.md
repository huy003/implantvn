# V2-13 · Trao đổi dữ liệu nghiên cứu · chờ kiểm chéo độc lập
TRACKER_IDS: R11-COORD-EXPORT, R-13-02 (exhaust_gap_backlog.gaps, giữ source_status và nhóm B).
BSR_READ: /Users/dinhphuhuy/Desktop/blue/x/kb/exhaust/shards/R-11_hidden_FUN.jsonl, R-13_Splint_Exports.jsonl, findings/R_H_insertion_nav_L3.md, coverage_manifest.json. x/tech/functions.sqlite?immutable=1 EXE!1404d3ec0, XN!14011d0f0, 140146790, 14015f760, 1401638e0, 140165340. x/tools/output/inventory/binaries.csv, BlueSkyPlan_Anatomy/report.json. 01_Original_Archive-004.7z, BlueSkyPlan/BlueSkyPlan4, help.pdf §22 và hai PE.
SHA-256 khớp inventory. BlueSkyPlan.exe 7427c8405226b12e7497a5de3fdc93e7224be82659558def966b005d3df59a2a, XNavExport.exe ee8d521826f516f54bb25e3ce228e8f8d3a02c1558c09a6a604ce96e2fc4a004.
OSS_READ: /Users/dinhphuhuy/Desktop/implant/opensource/Dental-CBCT-Viewer/src/core/fiducials.ts (matchConstellations), /Users/dinhphuhuy/Desktop/implant/opensource/Dental-CBCT-Viewer/src/core/planIO.ts (PLAN_VERSION, serializePlan, planFromObject), 3251032.
BSR_VS_OSS: Giữ cổ/chóp theo marker của BSR. Kiểm đủ cặp theo ID mẫu và transform đã cho, tránh tự ghép hoán vị hay dùng sai số trung bình 1,5 mm của OSS. planIO.ts chỉ đối chiếu version JSON. Descriptor lấy trực tiếp từ PE.
Schema implantvn.gpi_research 1.0.0 riêng. gpi_dumps kiểm hai chiều từng cặp, gpi_loads kiểm nghịch đảo với NavPlan gốc. CBCT_LPS → GPI_MARKER mm, ESTIMATED, RESEARCH ONLY, not_approved, calibration null.
GENERALIZATION: 2 pose giải tích + 4 seed × 16 pose. Đọc ngoài đường ghi bằng JSON và solve. Từ chối thiếu, trùng, lệch ID, sai tọa độ, thẳng hàng (×1, 10⁸, 10¹²), đảo chiều, scale, phản chiếu, sai hàng cuối, suy biến, NaN/Inf. G1–G3, assert_rigid và ReviewGraph giữ nguyên.
| Kiểm | Đáp án giải tích | Đo được |
|---|---|---|
| Rz 90°, t=(10,-2,7) | (7,0,12) và (3,3,0) | khớp, đảo về (2,3,5) và (5,7,-7) |
| Rx 90°, t=(-4,1,8) | (-2,-4,11) và (1,8,15) | khớp, đảo về cùng hai điểm |
| 64 pose, sai số tuyệt đối tối đa mỗi thành phần | 0 mm | thuận ≤1,43×10⁻¹⁴, nghịch ≤1,34×10⁻¹⁴ mm |
| DescriptorProto XN!1405daadd và 1405e2192 | 23 và 47 trường, tag cuối 49 khuyết 21/27 | khớp 70/70 tag, tên, kiểu, label, type_name với google.protobuf trên máy, không thêm dependency |
| Payload tổng hợp | ImplantPB 3–5 double, PlanPB 12 required | đọc đúng cả số 0, đếm trường lặp, chặn sai wire/tràn/cắt/thiếu 12 |
Probe bổ sung từ chối 470/470 và 952/952 tiền tố thiếu byte của hai descriptor tổng hợp. Lệch marker 10⁻⁹ mm và nextafter về 0 qua kiểm số học, nextafter về +∞ bị chặn.
Giữ R-13-01/03/04, R-18-01…04, R-19-06. Probe ép uint cũ chỉ ghi 1,2 và sai kích thước ZigZag, vẫn chặn mặc định. Đếm message lồng không chứng minh validity hay calibration. Không xuất gói hãng.
REAL_CASES: Theo phạm vi V2-13 chỉ dùng synthetic, không nạp real_lower hoặc real_upper cho GPI/protobuf. Chưa kiểm Windows, thiết bị hay lâm sàng.
LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1 PYTHONPATH=$PWD:$PWD/slicer/ImplantVN. Cả hai import ivn từ /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/V2-13/ivn/__init__.py.
pytest -q nhóm test_nav_export, test_core (frames), test_k24_crown_axis, test_audit_v205, test_v2_13_nav_export_proto → .venv 190 passed in 23.98s, PythonSlicer 3.9.10 190 passed in 51.64s (pytest 8.4.2 từ thư mục tạm).
scripts/check_portability.py mặc định và ba file Python thay đổi → 0 vi phạm.
pytest -q -n 4 --dist loadfile tests slicer/ImplantVN/tests → 1 failed, 4371 passed, 43 skipped, 2 xfailed, 54 warnings in 4584.22s. Lỗi duy nhất là subprocess.TimeoutExpired 120 s khi chạy scripts/run_demo.py.
Chạy lại riêng tests/test_run_demo.py::test_run_demo_cli_full_r46_and_r16 → 1 passed in 116.53s, OPENBLAS_NUM_THREADS=OMP_NUM_THREADS=VECLIB_MAXIMUM_THREADS=MKL_NUM_THREADS=NUMEXPR_NUM_THREADS=1. Giữ nguyên giới hạn 120 s.
python scripts/check_wp_gate.py --wp V2-13 --base main → OK. Cần kiểm chéo Lead và xác nhận trên máy trạm.
