# AUDIT — S3-WIRE-5-DRILL-KIT-COMPAT-CARD-UI (Step 5, independent cross-ecosystem)

- Auditor: Claude Opus 5.5 (High · max5x), read-only on source/tests
- Ngày: 19/12/2026
- Target SHA: `1b6f74577bf2c428871545feaf440c888082d3e3` (HEAD == 1b6f7457 ✔)
- Base: `c89d7d09` (2 commits: `f25b9b21`, `1b6f7457`)
- Mức kiểm chứng: pytest synthetic + Qt/ctk fake PythonQt trên Mac (Py 3.14.6 venv). **Chưa** chạy PythonSlicer thật, **chưa** chạy Windows, **chưa** nghiệm thu lâm sàng.

## VERDICT: **PASS** — P0 = 0 · P1 = 0 · P2 = 1 · P3 = 3 (+1 lỗi test pre-existing ngoài phạm vi, không tính)

---

## 1. Phạm vi & vệ sinh mã

| Kiểm | Kết quả |
|---|---|
| `git diff --stat c89d7d09 HEAD` | đúng 2 file: `slicer/ImplantVN/ImplantVNLib/ui/drill_protocol_panel.py` (+1344/−5), `tests/test_s3_wire_5_drill_kit_compat_card_ui.py` (+1159) ✔ |
| `main_shell.py`, `guide_export_panel.py`, `ivn/*`, `tests/contracts/*` | 0 thay đổi ✔ |
| `ast.parse(..., feature_version=(3,9))` cả 2 file | OK ✔ |
| bare `except:` / `except Exception` / `except BaseException` | 0 / 0 / 0 trong cả 2 file ✔ |

## 2. Lệnh đã chạy

```
PYTHONPATH=... .venv/bin/pytest -o addopts='' -q tests/test_s3_wire_5_drill_kit_compat_card_ui.py \
  tests/test_s3_dod6*.py tests/test_s3_dod8*.py tests/test_s2_2*.py
→ 1 failed, 166 passed, 3 skipped in 12.46s
.venv/bin/python scripts/check_portability.py           → OK: 0 portability violations found.
.venv/bin/python scripts/check_windows_readiness.py --strict → 369 files, 0 findings (strict)
```

(Ghi chú: 2 mục `PYTHONPATH` `/Users/dinhphuhuy/Desktop/implant/slicer/ImplantVN` và `/Users/dinhphuhuy/Desktop/implant` không chứa `ivn/` → import thực tế lấy từ worktree, đúng SHA đang audit.)

**Test fail duy nhất** — `tests/test_s3_dod8_kit_compatibility_matrix.py::test_import_loads_zero_gui_vtk_numpy_network_modules`: `import ivn.kit_compatibility_matrix` kéo `urllib.parse`. `-X importtime` cho thấy nguồn là `ivn.catalog` (import `urllib.parse` trực tiếp, cạnh `tempfile`). `git diff --quiet c89d7d09 HEAD -- ivn tests/test_s3_dod8_kit_compatibility_matrix.py` → giống hệt base ⇒ **pre-existing, ngoài phạm vi WP này** (không tính vào verdict; nên mở ticket riêng cho `ivn.catalog`/DoD8 import-hygiene). Toàn bộ test S3-WIRE-5 PASS.

## 3. Kiểm an toàn (đọc từng dòng panel + probe độc lập)

Probe đặt ngoài repo (`/tmp/wire5_probe/test_probe_wire5.py`, tái dùng helper của test WP), 5/5 chạy:

| Hạng mục | Kết quả |
|---|---|
| **Bịa thông số hãng** | Không có. Không bundle → `MISSING_CATALOG_BUNDLE`/`EMPTY_BUNDLES`; ngoài VERIFIED, `manufacturer` = `SYNTHETIC_DEMO`/`UNSPECIFIED_VENDOR`, `catalog_ref` lấy từ kit/plan hoặc `UNSPECIFIED`; bước khoan lấy từ `DrillStepRow.from_drilling_step(seq.steps)`. ✔ |
| **Cổng READY_FOR_L6** | `_validate_ready_for_l6_bundle` gọi `_validate_commercial_dicts(strict_provenance=True)`, đòi `valid is True`, `status == "READY_FOR_L6"`, `clinic_unlock_allowed is True`, `revision` khác rỗng, `pdf_sha256` dài 64; chặn `is_placeholder`, PHI, F06; chặn `drill_kits` (số nhiều). Binding chỉ ghi khi `not matrix.demo_only`. VERIFIED đòi thêm: combo khớp ref + `compatible`, kit không simulated/untrusted, `enforce_declared_order is True`, khớp `catalog_version/revision/pdf_sha256/source_note` + 7 kích thước hình học (tol 1e-9). Combo khác bundle (cross-vendor) không có binding → SYNTHETIC. Ref trùng giữa 2 bundle → matrix bị chặn `DUPLICATE_COMPONENT_REF` (probe). ✔ |
| **Symlink/TOCTOU khi nạp catalog** | Probe: thư mục cha là symlink → `CATALOG_SYMLINK_REJECTED`; FIFO → `CATALOG_FILE_REJECTED` (O_NONBLOCK + `S_ISREG` trên fstat). `O_NOFOLLOW` + kiểm reparse NTFS; giới hạn 10 MB đọc có chặn; JSON chặn NaN/Infinity + khóa trùng; thông báo lỗi không echo đường dẫn. Còn tồn dư P3-1 bên dưới. ✔ |
| **Watermark CS-2** | `SurgicalCardInput.requires_demo_watermark` = `is_demo_or_synthetic or research_only or provenance != VERIFIED`; panel luôn đặt `research_only=True`, `review_status="draft_ai"`; export với `card_input` đòi `research_only` và `draft_ai`. ⇒ Mọi phiếu xuất từ panel đều BẬT watermark, kể cả VERIFIED (test bước 7 + probe: `watermark_applied=True`). ✔ |
| **PHI/F06** | case_code, clinical_notes, ref đi qua validator của `ivn.surgical_card_export` (zero-echo); `seq.kit.implant_ref` qua `validate_clean_identifier` trước khi hiện ở `compat_status`; test xác nhận `BN_NGUYEN_VAN_A`, `Misch D2 850 HU`, `/Users/...` không bị echo. ✔ |
| **Không tự duyệt** | `review_status != "draft_ai"` → `UI_AUTO_APPROVE_FORBIDDEN`; `ReviewGraph` không bị đụng tới (snapshot trong test bằng nhau). ✔ |
| **PythonQt an toàn** | `rowCount`/`columnCount` đọc dạng property (`int(table.rowCount)`); `checked`, `value`, `currentIndex`, `text` đọc dạng property; grep không còn `rowCount()`/`columnCount()`/`.value()`/`.checked()`/`.text()`. ✔ |
| **Mặc định thu gọn** | `ctkCollapsibleButton` với `collapsed = True` đặt trước khi thêm con (ctk ẩn con thêm sau khi đang collapsed); test kiểm `compat_group.collapsed is True`, `card_group.collapsed is True`. ✔ (xem P3-2) |
| **Trạng thái cũ** | `refresh()`/`clear()` xóa matrix + binding; đổi demo/độ há miệng → xóa matrix + phiếu (probe: bật demo → `compat_matrix is None`, binding `{}`); đổi case_code/FDI → xóa preview; export lỗi → xóa toàn bộ trạng thái phiếu. ✔ |

## 4. Phát hiện

### P2-1 — `implants=`/`card_input=` do caller truyền được gắn nhãn `VERIFIED_VENDOR` dù không gắn với dữ liệu đã xác minh (chỉ API lập trình)
- File: `slicer/ImplantVN/ImplantVNLib/ui/drill_protocol_panel.py:1138-1178`, `:1396-1405`.
- `build_surgical_card_input` tính `provenance_status` từ **sequence đang hoạt động** + binding, rồi khi `implants is not None` thì dùng nguyên các dòng của caller. Tương tự, `export_surgical_card_bundle(card_input=...)` chỉ kiểm có binding đang hoạt động (`self._verified_bundle_bindings` khác rỗng), không đối chiếu nội dung phiếu với combo/binding.
- Probe (verified bundle + vendor sequence khớp đang hoạt động):
  - `preview_surgical_card(implants=[row(manufacturer="FakeVendorX", catalog_ref="FAKE-REF-1", Ø5.5×13)])` → `catalog_provenance_status == VERIFIED_VENDOR`.
  - `export_surgical_card_bundle(card_input=SurgicalCardInput(FakeVendorX..., VERIFIED_VENDOR, draft_ai, research_only=True))` → xuất thành công, manifest ghi `VERIFIED_VENDOR`.
- Hậu quả đã giảm: watermark CS-2 vẫn BẬT, `research_only=True`, `draft_ai`; ReviewGraph không đổi. **Không có đường UI** (nút xuất chỉ đưa `preview[0]` do chính panel dựng; `guide_export_panel` chỉ gán `vendor_sequence`). Vì vậy xếp P2, không phải P1.
- Đề xuất: khi `implants`/`card_input` do caller cung cấp thì ép `SYNTHETIC_DEMO_ONLY` (hoặc đối chiếu từng dòng với `matched_combo` + binding: manufacturer, catalog_ref, sleeve_ref, Ø/L/offset/H).

### P3-1 — Tồn dư race TOCTOU ở chuỗi thư mục cha khi nạp catalog
`load_vendor_catalog_json` kiểm `lstat` cả chuỗi cha rồi mới `os.open(..., O_NOFOLLOW)`; `O_NOFOLLOW` chỉ bảo vệ thành phần cuối. Kẻ tấn công cục bộ có thể đổi thư mục cha thành symlink giữa hai bước. Giống mẫu trong `ivn/surgical_card_export.py`; rủi ro thấp với một app máy trạm chạy một người dùng. Nếu cần chặt hơn thì kiểm lại sau khi mở (ví dụ so `realpath` hoặc `fstat` dev/ino với `lstat` sau khi mở).

### P3-2 — Fallback không có ctk dùng `QGroupBox`, không thu gọn được
`_make_collapsible_section` (`:285-295`) rơi về `qt.QGroupBox(title)` khi thiếu `ctk` ⇒ không còn thu gọn mặc định. Trong 3D Slicer luôn có ctk nên chỉ ảnh hưởng môi trường stub/không phải Slicer. Có thể dùng `setCheckable(True)/setChecked(False)` cho fallback.

### P3-3 — `guide_export_panel._render_vendor_drill_readonly` gọi `panel.clear()` nên mỗi lần render lại vendor sequence đều xóa catalog JSON đã nạp
`clear()` giờ gọi `_clear_all(clear_bundles=True)` (`:753-754`). Đây là hành vi fail-closed (an toàn) nhưng gây phiền khi dùng: nạp catalog trước rồi mới tải/xuất lại kit thì phải nạp lại catalog. Lúc đó `compat_status` hiện `BLOCKED`, nên lỗi không bị che. Không cần sửa trong WP này, chỉ nên ghi lại hướng dẫn thứ tự thao tác, hoặc thêm `clear(..., keep_bundles=True)` ở một WP sau.

### Pre-existing (ngoài phạm vi, không tính)
- Lỗi `test_s3_dod8...::test_import_loads_zero_gui_vtk_numpy_network_modules`: `ivn.catalog` import `urllib.parse` (mục 2).

## 5. Kết luận
Phạm vi đúng 2 file. Không bịa thông số hãng. Từ đường UI, không có cách nào vượt cổng READY_FOR_L6 hay dùng symlink. Watermark CS-2 luôn bật và không có tự duyệt. Lọc PHI/F06 zero-echo. Truy cập PythonQt dạng property an toàn, panel mặc định thu gọn (ctk). Test của WP đạt; portability 0 lỗi, Windows strict 0 lỗi. **VERDICT: PASS (P0=0, P1=0, P2=1, P3=3).** Nên xử lý P2-1 trước khi mở API phiếu cho caller bên ngoài panel.
