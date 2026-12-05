# A5-04 DONE — Implant Planner (`ivn/planner.py`)
- Nhánh: `wp/A5-04` (chưa merge `main`). Model: `inherit`/Neon XHigh. Mức kiểm chứng: **synthetic/analytic-unit** (chưa chạy Windows/ca thật).
- File mới: `ivn/planner.py`, `tests/test_planner.py`, `outputs/agent_mailbox/to_claude/A5-04_DONE.md` (0 diff ngoài phạm vi; Python 3.9+ AST & NumPy 1.26+ OK; `check_portability.py ivn/planner.py` exit 0).
- Tính năng: lưới tìm kiếm tất định không seed, khử trùng tilt=0°, không xếp hạng/không lọc ngầm, không ngưỡng lâm sàng mặc định, kiểm affine nghiêm ngặt mọi `LabelMap`, ROI-cropped EDT 1 lần/cấu trúc (16 GB RAM), fail-closed (`None` khi thiếu/ngoài FOV/trục ngoài xương), ước tính chi phí tất định không giả mạo `approved=True`.
- Tương thích `A7-01F`: toàn bộ metric là kiểu Python thuần hữu hạn (`float`/`int`/`bool`/`None`, 0 NaN/Inf/numpy scalar), test tích hợp `decide()` + `KnowledgeBase` dùng `SYNTHETIC-REVIEWER-1` — sẵn sàng `git merge main` ngay sau khi Lead merge `A7-01F`.
| Phép đo (phantom R46 synthetic, `SYNTH-4.0x10.0`) | Đáp án giải tích | Đo được | Sai số |
|---|---|---|---|
| Clearance ống TK (`p0000`, `error_budget=1.0`) | 4.750 mm (eff 3.750) | 4.600 mm (eff 3.600) | -0.150 mm (trùng `clearance_to_structure`) |
| Bề rộng sống hàm min / thành xương ngoài-trong | 4.000 mm / 0.000 mm | 4.200 mm / 0.025–0.175 mm | +0.200 mm (trùng `width_profile`) |
| Góc phục hình (`0°`/`10°`) & dời platform (`0`/`0.5`) | 0.0°/10.0° · 0.0/0.5 mm | 0.0°/10.0° · 0.0/0.5 mm | 0.000 (chính xác) |
| Thể tích GBR dự kiến (`OccupancyMap`, `GT_AUG_MM3`) | 72.000 mm³ | 69.977 mm³ | -2.81% (trùng `planned_augmentation`) |
- R16 xoang (niêm mạc dày 3.0 mm, `mandibular_canal=None`): `RBH = 4.800 mm` (GT 5.000 mm, không đo tới khí 8.0 mm), `clearance_canal_mm is None`.
- Lệnh kiểm: `cd /Users/dinhphuhuy/Desktop/implant/implantvn-wt/A5-04 && PYTHONPATH=. /Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/python -m pytest -q`
- Output pytest dòng cuối: `628 passed, 55 xfailed, 7 warnings in 9.21s` (18 test `test_planner.py` pass với `-W error::DeprecationWarning`, 0 warning từ planner).
TIẾP: Lead review wp/A5-04 (và re-test sau khi merge A7-01F)
