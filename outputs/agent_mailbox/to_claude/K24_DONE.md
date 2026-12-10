# K24_DONE - Trục ứng viên từ mão (I2) + chọn catalog theo sai số tương đối (I1) (nhánh wp/K24)
- Mới: `ivn/crown_axis.py` (PCA bề mặt trọng số diện tích, tích phân chính xác từng tam giác; 3 quy tắc trục; cổng eigengap/extent/góc<90°; chóp định hướng bằng mask xương, mơ hồ/ngoài FOV -> raise; platform KHÔNG suy ra), `ivn/catalog_select.py` (score=max(eD/tolD,eL/tolL)<=1, xếp hạng (score,eD,eL,ref), một phía, rỗng -> raise).
- Planner (chỉ thêm): `SearchGridConfig.extra_axes_lps=()`; ghép mọi offset, tính vào max_candidates, pose đặt sau lưới, `provenance["pose_sources"]="crown_pca"` chỉ khi bật; trục phải đơn vị, lệch <90° so ideal_axis.
- Bit-identical: SHA-256 (id, plan, metrics, provenance trừ series_uid) tính trên planner TRƯỚC K24 = sau K24 (32 ứng viên), test `test_extra_axes_empty_is_bit_identical_to_pre_k24_golden`.
- Test: `tests/test_k24_crown_axis.py` 26 test, đủ 9 mục RS-I2 (quay R <1e-9, lưới không đều, cầu/lập phương, răng hàm max_var sai, mask nửa không gian/đối xứng, nón lệch h/4 của DenCT, biến đổi cứng, hồi quy, I1).
- Full pytest: 2559 passed, 18 skipped, 0 failed (1466 s). check_portability: 0 vi phạm.
- BSR (chỉ đối chiếu bằng lời): P6=dài, P7=đường kính; sort (D↑,L↑); KHÔNG dùng fallback "đầu tiên". Trục BSR là đầu ra CNN, chưa có L3 cho phần trục mão. Công thức score khác Euclid của BSR (dung sai bắt buộc, một phía, fail closed).
- OSS: DenCT toothSetup.ts (MIT) chỉ ý tưởng PCA, viết lại độc lập; THIRD_PARTY.md +1 dòng; DECISIONS +1 dòng; docs/knowledge/K24.md (7 câu).
- Giới hạn: synthetic; trục mão != trục implant lý tưởng; sai số đăng ký mão->CBCT truyền thành sai số góc; chưa chạy Windows/ca thật. Không sửa decision/sinus/geom/reg/guide/margin_line/contracts.
