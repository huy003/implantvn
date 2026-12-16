VERDICT: PASS

# AUDIT-V284 — Kiểm toán đối kháng độc lập hotfix `V2-84` (`4d68d63..2a844b6`)

**`0 P0 · 0 P1 · 0 P2 · 2 P3`.** Kiểm định độc lập (Gemini 4 Carbon High) cho `2a844b6` trên `team/AUDIT-V284`; không sửa code/test, không mở Slicer GUI, không merge/push; mọi lệnh Python/pytest chạy qua `resource_guard.py --kind python --wait` (`-q -n 1`).

## 1. Phạm vi & tích hợp
- `git diff 4d68d63..2a844b6 --stat`: đúng **5 tệp** (`ivn/pano.py`, `ivn/canal.py`, `slicer/ImplantVN/ImplantVNLib/logic/reg_step.py`, `tests/test_v2_84_full_pytest_compat_hotfix.py`, `outputs/agent_mailbox/to_claude/V2-84_DONE.md`; `+207/-3`); **`0` chạm `tests/contracts/`**.
- `git merge-tree --write-tree main HEAD` (`main @ 8712b73`, `HEAD @ 2a844b6`): sạch **`0` xung đột** (tree `b4ac5683`). `ivn.__file__` và `ImplantVNLib.__file__` đều trỏ đúng vào worktree `AUDIT-V284`.

## 2. Tấn công phản biện độc lập (`0` nới lỏng cổng `V2-56/67/75/76/77`)
- **`pano.py` / `canal.py` (`38/38` ca đối kháng, `0` bypass):** `sample_s_mm` không đều (thẳng lệch `±0.2`/`±1e-5 mm`, thẳng phân bố bậc hai `t²` đúng độ dài thực, và cung cong U đều theo góc `θ`) bắn đúng `GeometryError` khớp `'cách đều'` ở `canal_continuity_from_mask` nhưng vẫn giữ mặc định `require_uniform_s=False` cho `pano._validate_arch_curve`. Các cung gian lận `sample_s_mm` đều có bước nhảy `4.0 mm` (thẳng + cong + `SE(3)` `1000 mm`), zig-zag trung bình `0` (`±0.6 mm`, sóng sin `1..3` chu kỳ × `0.5..5 mm`, `64°/bước` trên cung U tái lấy mẫu đúng `ds` thực), sóng S `8 mm` (trung bình `0`, lệch trước, S-fold hairpin), tự cắt 2D (alpha-loop trơn & figure-8 -> `'self-intersecting'`), đảo chiều `L→R`, vồng sau, `Z`-zig-zag 3D và `review_status='approved'` đều bị chặn **`100%`**.
- **`reg_step.py:refine_p2v` (`266/266` phép thử mock/stub + P2V thật không mock, `0` bypass):** `22` giá trị `observability_ratio` sai (`True`/`False`/`np.bool_`, `NaN`/`±Inf`, `<0`, `'0.2'`/`''`, `object()`/`[]`/`{}`, `np.float32`, `complex`) × `12` vật mang (`PointToVolumeResult` thật, lớp con, `SimpleNamespace`, `Mock(...)`, `MagicMock(...)`, `Mock` gán thuộc tính sau tạo, `Mock(spec=...)`, `create_autospec`, `@dataclass`, `__slots__`, `namedtuple`, `@property`) + `spec` mock chưa cấu hình + mặt phẳng CBCT suy biến chạy `register_points_to_volume` thật đều bị chặn `RegistrationError` **`100%`**; spy trả `None`, bare `Mock()`/`MagicMock()`, `PointToVolumeResult` 9 đối số cũ (`None`) và ellipsoid 3 trục thật (`obs=0.1751 > 0.08`) pass sạch.
- **Ghi chú P3 (không chặn):** (1) `ivn/canal.py:763` còn giữ phép kiểm `np.allclose` trùng lặp phòng thủ chiều sâu sau `require_uniform_s=True`; (2) `_checked_observability_ratio` (từ `V2-77`) gặp `int` tràn `float64` (`10**400`) ném `OverflowError` thay vì `RegistrationError`.

## 3. Pytest đích & cổng tĩnh
- `pytest -q -n 1` (`test_v2_84*`, `test_a1132_canal_prosthetic`, `test_v2_44_core_hardening_p2`, `slicer/ImplantVN/tests/test_v2_27_reg_dragger_p2v_ui`, `test_v2_76*`, `test_v2_77*`): **`262 passed, 0 skipped, 0 failed`** (`226.38s`, gồm cả `real_lower` và `real_upper`).
- `AST_39_OK 4` (`feature_version=(3, 9)`), `check_portability.py` (`0` vi phạm), `check_windows_readiness.py ivn slicer scripts` (`266` tệp, `0` phát hiện), `check_wp_gate.py --repo "$PWD" --wp V2-84 --base main` -> **`OK`**.

## 4. Mức kiểm chứng & kết luận
Mức kiểm chứng: **synthetic + 2 ca mẫu `real_lower`/`real_upper` qua `.venv` Python (`pytest` headless)**; không mở Slicer GUI, chưa nghiệm thu lâm sàng / máy trạm Windows. **VERDICT: PASS — đủ điều kiện merge `V2-84`.**
