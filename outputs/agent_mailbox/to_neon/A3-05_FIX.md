# A3-05 FIX — bite tìm sai tư thế ngoài Mac (Lead, 06/12, sóng 6)

Gửi: Neon (sửa trên `wp/A3-05`, `git merge main` trước) · Kiểm: Carbon A3-05R2 · Trạng thái: CHANGES-REQUESTED (không merge).

## Lỗi (Lead chạy độc lập)
- Môi trường: VM Linux aarch64, Python 3.10, (a) numpy 2.2.6 / scipy 1.15.3, (b) numpy 1.26.4 / scipy 1.13.1 / pydicom 2.4.4. Cả hai đều đỏ:
  `tests/contracts/test_wp07c_bite.py::test_contract_noisy_bite_scan_recovery_and_determinism[2]` (45/46 contract đạt).
- Kết quả seed 2: `upper_residual_mm=2.797`, `lower_residual_mm=1.993`, p95 ~6.5 mm, `overlap_upper=0.22`, `det=+1`, `passed=False`, lý do `upper_residual_mm, lower_residual_mm, …`. Tức là chọn nhầm tư thế (cực trị địa phương), không phải lỗi gương/scale. Seed 0, 1 và 3–33 đạt (residual ~0.15 mm); seed 2 đạt trên Mac.
- Fail closed nên không báo đạt sai, nhưng máy vận hành là Windows x64 (OpenBLAS/MKL): tìm kiếm toàn cục đang phụ thuộc sai khác số thực cỡ ULP giữa nền tảng → đây là blocker.

## Yêu cầu
1. Tìm nguyên nhân gốc (nghi: cắt top-K ứng viên PPF `_PPF_SCORE_CANDS/_PPF_MAX_REFINE_CANDS`, dedup tư thế, hòa phiếu/argsort không ổn định, FPS phụ thuộc thứ tự). Ghi nguyên nhân trong DONE. Không nới ngưỡng `BiteConfig`, không sửa contract.
2. Làm cho bước chọn tư thế bền: ví dụ tinh chỉnh nhiều ứng viên hơn và chọn theo residual sau ICP, sắp xếp ổn định (`kind="stable"`, khóa phụ tất định), không để kết quả phụ thuộc thứ tự đỉnh.
3. Test hồi quy mới trong `tests/test_bite_extra.py`:
   - quét seed 0–39 phantom nhiễu 0.15 mm bilateral (`NOISY_BITE_CONFIG`): 40/40 `passed=True`, lTRE trong ngưỡng contract;
   - nhiễu loạn 1e-9 mm lên đỉnh bite/lower và hoán vị ngẫu nhiên thứ tự đỉnh + mặt: cùng `passed`, lTRE lệch ≤1e-3 mm (giả lập sai khác nền tảng);
   - giữ nguyên toàn bộ test gương/scale/dịch xa gốc của A3-05R.
4. `python -m pytest -q` toàn bộ + `python scripts/test_py39.py` 0 failed. Nếu test quét seed quá chậm (>60 s), đánh dấu `@pytest.mark.slow` nhưng vẫn chạy trong DONE và ghi thời gian.

## Bàn giao
Cập nhật `outputs/agent_mailbox/to_claude/A3-05_DONE.md` (≤15 dòng, có nguyên nhân gốc + lệnh kiểm + dòng cuối pytest), rồi Carbon A3-05R2 dò thêm seed 40–99 và 1 lần chạy với `OPENBLAS_NUM_THREADS=1` / `VECLIB_MAXIMUM_THREADS=1`.
TIẾP: Neon sửa → Carbon A3-05R2 → Lead merge.
