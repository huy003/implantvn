# I012C DONE — Carbon pre-review A9-03 / WP-06 (`wp/A9-03`)
- Verdict: **CHANGES-REQUESTED** · Model tier: `pro` subagent · Pytest: `161 passed in 2.51s`
- `ivn/bone_quality.py:124-126` — `_normalize_text` chỉ NFKC, không loại ký tự format vô hình (`Cf`: `\u200b`, `\u200d`, `\u00ad`, `\ufeff`) hay homoglyph (`\u041dU`), cho lọt `"H\u200bU 500"`, `"D\u200b1"`, `"a\u200bi"` — **chặn**.
- `ivn/bone_quality.py:101-112,129-145` — `notes`/chuỗi không chặn `"grey value"`, `"gray_value=700"`, `"density=800"`, `"bone density 800"`; khóa chỉ so khớp chính xác nên lọt `"mean_grey"`, `"mean_grey_value"`, `"roi_gray_value"`, `"density"`, `"gray-value"` — **chặn**.
- `ivn/bone_quality.py:77-98` — `_QUANTITATIVE_PATTERNS` lọt `D-1..D-4`/`D 1..D 4`, camelCase `meanHUvalue`/`typeD2`, `H.U.`, `Zarb` đứng riêng, `Q&B`, `bone/density class I..IV` (giữ miễn false-positive `Angle Class I` và tiếng Việt) — **chặn**.
- `ivn/bone_quality.py:169,271` — `reject_quantitative_density` bỏ qua `bytes` (`b"500 HU"`); `from_dict` `sorted(set(data.keys())...)` gây `TypeError` khi trộn key khác kiểu — **nên sửa**.
- `ivn/bone_quality.py:243,255` — `indicators` lưu `dict` sửa được tại chỗ (dù `to_dict()` có kiểm lại và `tests/test_bone_quality.py:267` đang test mutate trực tiếp) — **ghi chú**.
- Đạt: tiếng Việt NFC/NFD (`mào xương hàm dưới đủ dày, hướng trục thuận lợi, chủ yếu xương vỏ`), fullwidth/subscript/NBSP (`Ｄ１`, `D₁`, `500\u00a0HU`, `hu: 450`, `d1-d4`, `Misch`, `Lekholm`), Python 3.10+ (`timezone.utc`, `Z`), `ensure_ascii=False`.
TIẾP: Hydrogen (A9-03) sửa các lỗi chặn trên `wp/A9-03`, bổ sung test hồi quy bypass rồi chuyển I012C kiểm lại trước Lead review.
