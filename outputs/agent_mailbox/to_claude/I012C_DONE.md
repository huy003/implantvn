# I012C DONE — Carbon pre-review A9-03 / WP-06 (`wp/A9-03`)
- Verdict: **PASS** · Model tier: `pro` subagent · Verified commit: `63a8a18` · Pytest: `208 passed in 2.46s`
- Đã kiểm xác nhận 4 lỗi trước đó đã khắc phục sạch (`ivn/bone_quality.py:79-174,187-194,212-215,323-325` + `tests/test_bone_quality.py`):
  - `Cf` (`\u200b`/`\u200c`/`\u200d`/`\u00ad`/`\ufeff`), homoglyph Cyrillic/Greek (`\u041dU`, `\u0397U`, `\u0430i`, `\u0441laude`), combining marks (`H\u0301U`, `D\u03011`) đều bị chặn.
  - `grey value`, `gray_value=700`, `density=800`, `bone density 800`, `mật độ xương: 500` và key `mean_grey`, `mean_grey_value`, `roi_gray_value`, `density`, `gray-value` đều bị chặn.
  - `D-1..D-4`, `D 1..D 4`, camelCase `meanHUvalue`/`meanHu`/`typeD2`/`densityD1`, `H.U.`, `H/U`, `Zarb`, `Q&B`, `bone class II`, `density class 3`, `bytes`/`bytearray`, trộn key khác kiểu trong `from_dict` đều fail closed bằng `BoneQualityError`.
  - Không false-positive với `"mào xương hàm dưới đủ dày, hướng trục thuận lợi, chủ yếu xương vỏ"` (NFC/NFD), `"Angle Class I"`, `"Kennedy Class II"`, `"tiểu đường type 2"`, `"3D 1 răng"`, `"BS. Ái"`, `"BS. Gray"`.
  - Cross-platform / Python 3.10+: không `datetime.UTC` (dùng `timezone.utc`, đổi `Z` → `+00:00`), `ensure_ascii=False`, không hardcode path/`open()`.
- `ivn/bone_quality.py:114-130,190` — Biến thể biên (`"type II bone"`, `"xương type 2"`, `"grey level: 700"`, `"mean grey 700"`, key `"quantitative_density_status"` ngoài `root.indicators` khi gọi thẳng `reject_quantitative_density`) và `ivn/bone_quality.py:297,309` giữ `indicators` là `dict` (`to_dict()` vẫn kiểm lại) — **ghi chú**.
TIẾP: Lead review wp/A9-03 (I012 + I012C PASS)
