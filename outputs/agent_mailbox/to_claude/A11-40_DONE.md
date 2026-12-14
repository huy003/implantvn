# A11-40 · team/A11-40 từ team/AUDIT-37 (b241f7c) · Chờ kiểm chéo độc lập
E1 · Đo RBH và độ nhô trước B1. Nếu đo được RBH, khảo sát mào theo yêu cầu trước khi chặn mô phỏng. Khi thiếu đáy xoang, giữ cả lý do và cảnh báo biên.
E2 · Chặn mặt nạ chạm bất kỳ mặt ảnh nào. Ngoài ROI, vẫn chặn hầm mảnh ra thẳng biên và khoang rộng bị cắt. Giữ nguyên mặt nạ xem trước.
Chỉ cảnh báo khi mỗi vùng khí trên biên có lõi riêng tách khỏi lõi chứa hạt sau co một lớp 6 láng giềng. Khi đó mô phỏng ESTIMATED, xóa cả hai cận RBH và trả UNKNOWN.
Đây là phép thử trên lưới, phụ thuộc độ phân giải và vị trí hạt. Không xác định được giải phẫu lỗ thông. Hạt ngoài lõi khi khí thông biên vẫn bị chặn.
E3 · Giữ cảnh báo ổ nhổ, thêm khả năng platform nằm trong khoảng rỗng khi lệch cửa sổ. Giữ ngưỡng B2, K11h và G1–G3.
BSR_READ: /Users/dinhphuhuy/Desktop/blue/x/kb/K5_sinus_graft_bone_dossier.md, x/tech/functions.sqlite BlueSkyPlan.exe!0x1406d5470 và RTTI/FTS sinus, antrum, graft, x/tools/output/BlueSkyPlan_Anatomy/snippets/texts/BlueSkyPlan4_{wizard,CNNRuntime_models_models}.xml, 01_Original_Archive-004.7z!BlueSkyPlan/BlueSkyPlan4/{wizard.xml,CNNRuntime/models/models.xml} (2702 dòng).
OSS_READ: /Users/dinhphuhuy/Desktop/implant/opensource/dentistry-implant-planner/dentistry/ridge.py:195–224,385–401 và worker/cc_filter.py:157–185, ToothSeg/toothseg/toothseg/postprocess_predictions/border_core_to_instances.py:38–62. Rà từ khóa trên kho .py/.rs/.ts.
BSR_VS_OSS: H03/K5 và XML không cho thuật toán lỗ thông. 0x1406d5470 kiểm biên xương. Giữ cảnh báo cắt ảnh như ridge.py, dùng SciPy theo hạt vì chọn thành phần lớn nhất có thể chọn nhầm khoang.
GENERALIZATION: 8/8 biến thể ±x, ±y × cắt rộng hoặc thông hẹp đúng dự kiến. Hầm mảnh ±x/y/z vẫn chặn. Biên B2 hai dấu và hai khoảng lùi giữ 2,5 mm, chặn 2,6 mm.
| Phantom | Đáp án giải tích | Đo được |
|---|---|---|
| E1 · tấm xương từ −0,25 đến 5,25 mm | RBH 5,50 mm, nhô 3,25 mm + đệm √3/4 | 5,50 và 3,68301 mm khi bật lẫn tắt |
| E2 · vòm bán kính 1,5 mm, cao 1 mm | π × 1,5² / 2 ≈ 3,534 mm³ | 3,514 mm³ ESTIMATED, RBH UNKNOWN |
| E3 · ổ 1,5 / 2,5 / 3 / 4 mm | Cảnh báo cả bốn, chặn hai ổ sâu | 4/4 đúng, lệch 2,75 và 3,75 mm ở hai ổ sâu |
REAL_CASES: LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1 PythonSlicer 3.9.10 run_sinus_step bật/tắt khớp số đo và lỗi trên real_lower 5/5, real_upper 4/4 hốc khí thử. Hốc thông biên real_upper giữ RBH tham khảo 0,70 mm, real_lower giữ cảnh báo thiếu đáy và biên. Không hốc nào nâng thành công.
Slicer 5.8.1 scripts/slicer_e2e_real_chain.py PASS real_lower (STL 14132 mặt, PDF 23823 byte), real_upper (STL 17892 mặt, PDF 23660 byte). Luồng này không chạy bước xoang.
PYTHONPATH=$PWD:$PWD/slicer/ImplantVN · .venv chung và PythonSlicer import ivn → /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/A11-40/ivn/__init__.py
pytest -q nhóm 9 tệp theo yêu cầu, gỡ 4 xfail, thêm 3 ca → 239 passed in 31.04s. Không chạy toàn bộ suite theo phân công.
python scripts/check_portability.py và kiểm riêng Slicer cùng hai tệp test → 0 vi phạm. python scripts/check_wp_gate.py --wp A11-40 --base team/AUDIT-37 → OK.
Chỉ kiểm kỹ thuật trên macOS với pose thử. Chưa kiểm Windows, chưa nghiệm thu lâm sàng.
