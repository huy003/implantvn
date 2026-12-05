# A5-03bR DONE — Carbon cross-review of A5-03b (wp/A5-03b)
- Verdict: **PASS** · Model tier: `pro` (Carbon role) · Commit reviewed: `d5bc7bd` · Mức kiểm chứng: `synthetic/analytic-unit`
- Scope/Diff: `git diff f67f7da...HEAD -- tests/contracts/test_wp08_crown.py` chỉ gỡ `_XFAIL_A5_03B` + 14 decorator (0 sửa assertion); 0 ngưỡng lâm sàng mặc định, `contact_tolerance_mm`/`min_size_mm`/`max_size_mm` kw-only bắt buộc, QC fail-closed đủ 4 vai (`crown`/`opposing`/`mesial`/`distal`), `None` khi thiếu kế cận.
- Re-verify fixes (1 chặn + 3 nên sửa từ vòng 1 đã sửa dứt điểm):
  - #1 (chặn cũ): `_max_penetration_bnb` thay thế lưới AABB cố định bằng 1-Lipschitz + convex-triangle BnB + connectedness pruning (`_triangles_may_intersect_mesh`); kiểm chéo: 5× SE(3) kim rộng `-0.599972` (GT `-0.60`), 5× SE(3) lăng trụ L `-1.757314` (GT `-1.757359`), lăng trụ tam giác đối xứng A↔B `-1.171534` (lệch `0.0`, GT `-1.171573`), nêm bất đối xứng dày `-0.618019` (GT `-0.618034`).
  - #2 (nên sửa cũ): `_compute_contact_area_mm2` depth `12` + `r_target` thích nghi + convex-accept; kiểm 5× SE(3) mảng `1×1` (`tol=0.01`) = `1.0403` mm² (GT `1.0403`), mảng `0.3×0.3` (`tol=0`) = `0.0873` mm² (GT `0.0900`).
  - #3 (nên sửa cũ): bỏ giới hạn 50k cạnh; mesh dày >50k cặp cạnh qua BnB giữ sai số `<=1.5e-5` mm; #4 (nên sửa cũ): `_is_bool_like` chặn `np.array(True)`/`np.array(False)` 0-d bool -> `CrownError`.
- Frames/Portability: thuần `CBCT_LPS`, 0 hack `*-1`, ủy quyền `ivn.mesh_io`/`ivn.mesh_qc`; `ast.parse(..., feature_version=(3, 9))` OK, 0 API Py3.10+/NumPy 2.0, `scripts/check_portability.py ivn/crown.py` -> `OK: 0 portability violations found.`
- Findings còn lại (0 chặn, 0 nên sửa, 1 ghi chú):
  - `ivn/crown.py:1384-1410` — Hai mesh đóng trùng khít hoàn toàn (`A == B`) trả `min_signed_distance_mm=0.0, penetrating=False` do mọi điểm biên nằm trên nhau (`dist <= 1e-8`) — `ghi chú`.
- Pytest (targeted): `cd /Users/dinhphuhuy/Desktop/implant/implantvn-wt/A5-03b && PYTHONPATH=. /Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/python -m pytest tests/contracts/test_wp08_crown.py tests/test_crown_extra.py -v` -> `87 passed in 8.69s`
- Pytest (full): `cd /Users/dinhphuhuy/Desktop/implant/implantvn-wt/A5-03b && PYTHONPATH=. /Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/python -m pytest -q` -> `946 passed in 68.04s (0:01:08)`
TIẾP: Lead kiểm từng dòng wp/A5-03b (A5-03b + A5-03bR PASS)
