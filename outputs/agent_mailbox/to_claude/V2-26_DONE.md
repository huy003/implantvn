# V2-26 · team/V2-26 · Chờ kiểm chéo độc lập
Cửa sổ ImplantVN Chairside dùng ImplantVNWidget, ImplantVNShellView và layout 4 khung của Slicer. Mở trang 1 trống theo mặc định, --case nạp đúng mẫu, --mode demo hoặc audit. Không đổi panel, CAD, ReviewGraph hay G1–G3.
BSR_READ: $HOME/Desktop/blue/x/kb/coverage_manifest.json, x/tech/functions.sqlite BlueSkyPlan.exe!0x140892b40 (wizard.xml), CWizardWidget!0x1403500a0, x/tools/output/BlueSkyPlan_Anatomy/{report.json,snippets/texts/BlueSkyPlan4_wizard.xml}, 01_Original_Archive-004.7z!BlueSkyPlan/BlueSkyPlan4/wizard.xml.
OSS_READ: $HOME/Desktop/implant/opensource/SlicerDentalSegmentator/DentalSegmentator/DentalSegmentatorLib/{SegmentationWidget.py:28–80,PythonDependencyChecker.py:22–100}, Slicer-FSP/Modules/DentImplImaging/DentImplImaging.py:164–245, SlicerAutomatedDentalTools/Visor/CrownSeg/CrownSeg.py:1–48.
Đối chiếu khởi chạy và nạp mẫu trong DentCraft/crates/dentcraft/src/main.rs, Dental-CBCT-Viewer/src/hooks/useSampleLoad.ts, dentistry-implant-planner/dentistry/config.py, CrownBench/main.py, ToothSeg/toothseg/evaluation/evaluate_instances.py.
Đối chiếu thiết bị và cài đặt ở CrownFusion/utils/ddp_utils.py, mouthtwin/ml/train5.py, Dental-Segment/code/install_trainer.py, DENTEX/HierarchialDet-FinalPhase-Docker/process.py và HierarchicalDet/evaluator.py.
BSR_VS_OSS: Giữ luồng wizard và panel gọn như BSR. Dùng widget Slicer có sẵn với observer đóng MRML, không nhân bản logic và không cài gói hay tải trọng số trong preflight.
GENERALIZATION: Unit test tìm hai vị trí macOS, Windows 5.10.1 > 5.9.9, đường dẫn Unicode/khoảng trắng, biến ghi đè, sai ca, thiếu mask, sai SHA-256, timeout, không lộ đường dẫn/log, kiểm tra GPU. Không đổi công thức hay dung sai.
REAL_CASES: LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1 IMPLANTVN_DEMO_BUNDLE_DIR · PythonSlicer 3.9.10 nạp real_lower và real_upper đủ CBCT, lưới và mask. Slicer 5.8.1 Qt/MRML --no-main-window --headless-smoke --case riêng từng mẫu PASS, cửa sổ 4 bước và 3 lát cắt + 3D, đóng scene exit 0.
Cửa sổ tương tác mở không nạp ca, kiểm tiêu đề và đóng bằng Qt PASS. Launch_ImplantVN.command --mode audit --case real_lower --bundle-dir --headless-smoke exit 0.
Preflight macOS Slicer 5.8.1 UTF-8 OK, CPU, NVIDIA chưa rõ, extension DentalSegmentator không có, phát hiện predictor và checkpoint cục bộ. Khi chưa trỏ thư mục mẫu offline_ready=false, khi trỏ đủ hai mẫu offline_ready=true.
PYTHONPATH=$PWD OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 · .venv chung và PythonSlicer nạp $HOME/Desktop/implant/implantvn-team-wt/V2-26/ivn/__init__.py.
pytest -q -n 1 tests/test_v2_26_launcher.py slicer/ImplantVN/tests/test_slicer_smoke_offline.py → 20 passed in 5.11s.
Hồi quy toàn repo pytest -q -n 1 dừng theo chỉ đạo Lead sau 2003,20 s → 1 failed, 3113 passed, 4 skipped, 3 xfailed, 48 warnings. Không kết luận toàn bộ pass.
Lỗi nền đã giao V2-28 · tests/test_audit_v2ux.py::test_vns_autoplan_cancelled_on_step_change_and_pose_drag dùng object.__new__ thiếu multi_panel tại implant_edit.py:338. Tái hiện trên git archive 33f47b3 không có V2-26. Chạy riêng tệp audit 1 failed, 20 passed. Không sửa panel/test audit.
check_portability.py OK 0 vi phạm. check_windows_readiness.py 230 files, 0 findings. check_wp_gate.py --wp V2-26 --base main OK, chỉ thêm env PYTHONUTF8 cho Git.
Windows kiểm bằng giả lập đường dẫn, chưa chạy .bat trên máy trạm. Chưa kiểm định lâm sàng.
