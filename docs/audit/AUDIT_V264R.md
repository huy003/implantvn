VERDICT: PASS

# AUDIT-V264R · Kiểm định lại độc lập `V2-64` R2 (`3264f95..bcf52f4`)

**Đủ điều kiện ghép (`0 P0 · 0 P1 · 3 P2`).** `Gemini 4 Neon Extra` kiểm định độc lập bản vá R2 `bcf52f4` (`3` tệp, `+455/−83`; toàn nhánh `main...bcf52f4`: `10` tệp, `+727/−17`, `0` tệp trong `tests/contracts/`) tại `AUDIT-V264R` (`ivn.__file__` trỏ đúng `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V264R/ivn/__init__.py`). Cả **4 P1 + 1 P2** của `AUDIT_V264.md` đã được đóng triệt để và xác minh độc lập; không sửa `ivn/`, `slicer/`, `tests/`, `scripts/`.

## 1. Xác minh độc lập đóng 4 P1 + 1 P2 (`0 P0 · 0 P1`)

- **[P1-1 ĐÓNG] Quét đệ quy mọi trường schema + `narrative_text` + `drill_protocol` + cổng sản xuất `render_sections_pdf`:**
  - Tự chạy probe bổ sung trên `22` trường chuỗi còn lại của `case.schema.json` (`source.*`, `anatomy.*`, `volume.*`, `segmentation.*`, `config.approved_by`, `measurements[*].{note,definition}`, `prosthetic_plan.crown_mesh_id`, `implant.*`, `augmentation.target_bone_version`, `options[*].{note,items}`, `decision.{ordering_rule,objectives,rejected}`, `cost.catalog_version`, `artifacts[*].id`, `price_catalog_version`) × 3 payload PHI (`66/66`) + `drill_protocol_{blocked_reason,status_code}` + `drilling_sequence` mang email trong `kit.source` → **chặn 100%**, `0` echo, `0` tệp/tmp được ghi.
  - Cổng sản xuất `real_plan.build_real_report_sections` → `render_sections_pdf` ([L2106](../../ivn/report_pdf.py#L2106)) và `_render_sections_pdf_pure_python` ([L1540](../../ivn/report_pdf.py#L1540)): chấp nhận sạch `source_sha256_16 = 6efd066d3a23466b` (`real_ok.pdf` sinh thành công) và chặn `real_fdi_confirmed_by = "BS A 0912345678"` (`ECHO=False`, `0` tệp/tmp).
- **[P1-2 ĐÓNG] `0` false-positive quy mô lớn & không mở lỗ hổng cho nhãn PHI ghép hex:**
  - Probe độc lập (seed/prefix khác test của WP): **`0/60,000`** SHA-256 64-hex (trần & `last_hash=`), **`0/60,000`** `sha256[:16]` (trần & ngữ cảnh `real_plan.py:517`), **`0/15,000`** UUID v4 (thường & HOA, gồm RFC 4122 & đuôi toàn số `...-091234567890`), và **`0/35`** mẫu kỹ thuật (DICOM OID gồm nhánh `2.25.*`, ISO datetime có nanosecond, `+12.345 67.890`, `150.000.000 VND`, `1.250.000.000 VND`, `IVN-202612160838`, `case_2026_01`, `BS. Nguyen`, IPv4).
  - Kiểm bảo mật mặt nạ short-hex ([L631–636](../../ivn/report_pdf.py#L631)): `cccd079123456789`, `CCCD079123456789`, `079123456789cccd`, `cmnd012345678`, `id079099001234`, `sdt0912345678`, `a`..`abcde` + `0912345678`, `0x0912345678abcd`, `a09123456789abcd@gmail.com` và `benhnhan@abcdef0123456789.com` đều bị chặn.
- **[P1-3 ĐÓNG] Chuẩn hóa Unicode, SĐT VN/quốc tế, CCCD & lồng sâu:**
  - Toàn bộ fullwidth NFKC (`０９１２...`, `＋８４...`, `ｂｎ＠...`), ký tự ẩn `Cf` (`ZWSP/ZWNJ/ZWJ/SHY/BOM/WJ/RTLM`), dấu gạch Unicode (`U+2011/2013/2014/2212`), SĐT `+84`/`+1`/`+44`/`+33`/`+49`/`+81`/`0084`/`001`, CCCD tách nhóm `3-3-3-3`/`4-4-4`/`3-4-5`/chấm, container lồng (`dict`/`list`/`tuple`/`set`/`frozenset`), khóa dict chứa PHI, độ sâu `>40` và tham chiếu vòng (`cyc["self"] = cyc`) đều fail-closed sạch bằng `ReportPDFError` (không `RecursionError`, không echo).
- **[P1-4 & P2-1 ĐÓNG] Không echo PHI từ lỗi schema/tệp & độ chính xác email:**
  - `generate_report_pdf_from_file` ([L2210–2214](../../ivn/report_pdf.py#L2210)): kiểm `8` kịch bản (`top_str`, `top_list`, khóa lạ, khóa chứa PHI, `review_status` chứa PHI, UTF-8 BOM, JSON cụt, `NaN`+PHI) → **`ECHO=False`, `FILES=[]`** cả 8/8.
  - `width@4.0mm`, `depth@3.5mm`, `node@1.0.2`, `x@4.com`, `temp@37.5c` qua sạch (`None`); `bn@gmail.com`, `a.b+c@sub.clinic.vn`, `Nguyễn@clinic.vn`, `(bn@clinic.vn)`, `<bn@clinic.vn>` bị chặn; `notes` kiểm đúng kiểu `string | null`.

## 2. Ghi nhận P2 tư vấn (không chặn ghép, phạm vi quét best-effort)

1. **[P2-1]** SĐT ngoặc mã vùng không có khoảng trắng sau `)` (`(028)3822-1234`, `(091)234-5678`, `(+84)912 345678`, `(+1)415-555-2671`) hoặc trộn dấu cách với `.` (`+84 912.345.678`, `0912 345.678`, `0912/345/678`) trả `None` tại [L654, L661](../../ivn/report_pdf.py#L654).
2. **[P2-2]** Caller gọi trực tiếp `render_sections_pdf` với giá trị lá phi-`str` (`int` `912345678`/`79099001234`, `bytes`, đối tượng có `__str__`) không bị `_scan_phi_obj` ([L731](../../ivn/report_pdf.py#L731)) quét nhưng bị `str(...)` khi vẽ ([L1594, L1619, L2126](../../ivn/report_pdf.py#L2126)); các đường nội bộ (`build_report_sections`, `real_plan.py`, `shell_logic.py`) đã chuẩn hóa sang chuỗi nên không bị ảnh hưởng.
3. **[P2-3]** `_PHI_MASK_RES[2]` ([L631–636](../../ivn/report_pdf.py#L631)) mask 16–31 hex cả hoa/thường thay vì chỉ đúng 16 hex chữ thường như `real_plan.py:517`, nên chuỗi tổng hợp 17 ký tự `cccd079123456789a` lọt ngoài lookahead; ngoài ra `_PHI_EMAIL_RE` miễn trừ domain toàn số như `bn@163.com` (đánh đổi có chủ đích để giữ `x@4.com` sạch).

## 3. Kiểm thử đích, cổng tĩnh & sẵn sàng ghép

- **Pytest (`resource_guard.py --kind python --wait`, `-n 1`):** đủ 12 tệp đích (`test_v2_64_dibix_pdf_and_dialog_branding.py`, `test_report_pdf.py`, `test_v2_41_report_drill_pdf.py`, `test_v2_43_chairside_streamline.py`, `test_v2_59_windows_rtx4070_hardening.py`, `tests/e2e/test_e2e_{full_chain,r46_r16}.py`, `test_explain.py`, `test_report_k14.py`, `slicer/ImplantVN/tests/test_session_{adapter,state}.py`, `test_v2_31_session_roundtrip.py`) → **`363 passed in 100.17s`** (`0 failed`).
- **Cổng tĩnh & Git:** `AST_39_OK (8 files)`; `check_portability.py` → `0 violations`; `check_windows_readiness.py ivn slicer scripts` → `266 files, 0 findings`; `check_wp_gate.py --repo "$PWD" --wp V2-64 --base main` → `OK` (`--wp AUDIT-V264R` báo thiếu `AUDIT-V264R_DONE.md` đúng theo thiết kế tên WP); `git merge-tree --write-tree main HEAD` → `759bbaa2cd5f12940c94ec4d99d770227597691a` (ghép sạch với `main` sau `V2-63`, `0` xung đột); `git diff --check main...HEAD` sạch.
- **Mức kiểm chứng:** synthetic + probe phản biện độc lập (60k SHA-256 / 60k `sha256[:16]` / 15k UUID v4 / 66 trường schema / `real_plan` / `drilling_sequence`, macOS, không GUI, không PHI thật); chưa kiểm máy trạm Windows, chưa nghiệm thu lâm sàng.
