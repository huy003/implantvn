# AUDIT-39 · thanh tra `team/A11-39` `93f4956` · RESEARCH ONLY · 14/12/2026
Kết luận: **PASS WITH FINDINGS**. Chuỗi A11-34..39 sẵn sàng để Lead merge. Chi tiết: `docs/audit/AUDIT_A11_39.md`; probe: `tests/test_audit_a1139.py`.
- P1 đạt: không thấy đường nào dịch viền mà báo 0. Mép vát trên đáy phẳng: A11-38 dịch 0,035 báo 0, A11-39 báo 0,035 và chặn theo trần.
- P2 đạt: bậc/superellipse đúng trở lại, 0 vòng sai; quét 680 ca N3/N4 không nhận thêm vòng nào so A11-38.
- P3-1 (có từ A11-38): đường không profile để lại bậc 0,205 mm tại đỉnh đáy cao nhất (xfail strict).
- P3-2: mask răng thật luôn đòi profile; khi nối pipeline phải truyền `ThicknessProfile`.
- P3-3: còn từ chối oan vài vị trí click (superellipse 10/20 ở 330°); fail-closed.
REAL_CASES: PythonSlicer UTF-8, real_lower + real_upper (mask răng, cắt nghiêng nhân tạo). Không profile 24/24 raise, không số 0 giả. Có profile 8 lượt: 3 giải (viền 0 mm, báo 0), 5 raise displacement limit.
Test: 9 file giao 296 passed; probe 1138+1139 101 passed, 1 xfailed; full suite 3683 passed, 43 skipped, 1 xfailed; portability 0 vi phạm.
Chưa làm: GUI Slicer, Windows, lâm sàng, mở lại BSR/OSS, full suite trên kết quả merge với `main` (merge-tree thử không xung đột).
