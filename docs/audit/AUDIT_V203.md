VERDICT: FAIL

# AUDIT-V203: thanh tra độc lập nhánh `team/V2-03` (`a190c6d`, gốc `896f0a3`)

RESEARCH ONLY. Thanh tra độc lập: Gemini (`gultra`), 14/12/2026. Chỉ thêm probe phản ví dụ (`tests/test_audit_v203.py`), báo cáo (`docs/audit/AUDIT_V203.md`) và phiếu DONE (`outputs/agent_mailbox/to_claude/AUDIT-V203_DONE.md`). Không sửa `ivn/`, `slicer/`, `config/`.

## Tóm tắt lỗi phát hiện (P0/P1/P2)
- **P0:** Không có.
- **P1 — `ivn/safety_link.py:279-281` chặn sai mọi kế hoạch nhiều implant hợp lệ khi bật `canal.drill` + `catalog_review`:**
  `measure_safety` gọi `check_catalog_guide(config.catalog_review, (plan,), (drill.sleeve,), drill.kit)` bằng tuple 1 phần tử `(plan,)`, trong khi `check_catalog_guide` (`ivn/guide.py:221`) bắt buộc `len(plans) == len(review.implants)`. Với plan `>= 2` implant hợp lệ (đã xác minh `review.differences == ()`, `pairs` chạy bình thường qua `review.implant_for(plan)`), chỉ cần bật `canal.drill` là `measure_safety` luôn raise `SafetyLinkError("Thiếu hoặc thay đổi implant trong plan")`. Probe: `tests/test_audit_v203.py::test_measure_safety_with_drill_on_valid_multi_implant_plan` (`xfail`).
- **P2 — Lọt `OverflowError` chưa bọc sang domain error khi gặp số nguyên JSON quá lớn (`10**400`):**
  `ivn/catalog.py:162` (`abs(value) > sys.float_info.max`), `CatalogItem.__post_init__` (`ivn/catalog.py:66`), `LipHeight.__post_init__` (`ivn/guide.py:76`), `ivn/guide.py:42`, `ivn/multi_implant.py:74`, `ivn/safety_link.py:74` gọi `abs/math.isfinite/float` trực tiếp trên `int` vượt `sys.float_info.max`, làm `load_case_plan` (`except (OSError, ValueError, CatalogError)`) và các constructor văng `OverflowError` thay vì `CaseError`/`CatalogError`/`GuideError`/`MultiImplantError`/`SafetyLinkError`. Lưu ý nhánh `main` hiện tại (`A11-33..40`) đã có `_positive_finite` xử lý `OverflowError` trong `ivn/catalog.py`, dẫn tới **xung đột merge** `git merge-tree --write-tree main HEAD` tại `ivn/catalog.py`. Probe: `tests/test_audit_v203.py::test_huge_int_overflow_handled_as_domain_error` (`xfail`).

## Phạm vi diff & trạng thái merge
- Diff `git diff 896f0a3..a190c6d`: 9 file (`+690/-21`), gồm `ivn/case_store.py`, `ivn/catalog.py`, `ivn/guide.py`, `ivn/guide_body.py`, `ivn/guide_pipeline.py`, `ivn/multi_implant.py`, `ivn/safety_link.py`, `tests/test_v2_03_catalog_sleeve_kit.py`, `outputs/agent_mailbox/to_claude/V2-03_DONE.md`.
- `git merge-tree --write-tree main HEAD`: **CONFLICT (content) tại `ivn/catalog.py`** do `main` (`A11-33..40`) đã thêm `_positive_finite`, `_unique_keys`, `load_fsp_catalog` từ `896f0a3`. Cần rebase/merge giải xung đột và giữ `_positive_finite` chống `OverflowError` khi sửa `V2-03`.

## Đối chiếu 3 tầng BSR và OSS + xác minh `[CXM_EXHAUSTED]`
| Hạng mục | Nguồn BSR (3 tầng) & OSS đã đọc | Kết quả đối chiếu |
|---|---|---|
| Kiểm tra kit toàn plan (`R-26-02`) | `functions.sqlite`: `BlueSkyPlan.exe!1407ebe50`, `1407eb900`; `K3_guide_dossier.md`; OSS `Dental-CBCT-Viewer/src/core/guideValidate.ts` | `1407eb900` lặp tối đa 32 slot (`iVar13 < 0x20`) và `1407ebe50` cho hộp thoại chọn tiếp tục. `ivn/guide.py:check_kit_compatibility` kiểm mọi slot (`1..34+` đạt) và chặn cứng, chặt hơn BSR. OSS chỉ kiểm độ dày thành/kênh khoan, không có quan hệ kit. |
| Đối chiếu lại kích thước khi mở ca (`R-21-02`, `R-26-01`) | `functions.sqlite`: `14096d9e0`, `14096cc70`, `140d477b0`; OSS `dentistry-implant-planner/dentistry/implants.py`, `DentCraft/crates/dentcraft-case/src/case.rs` | `14096d9e0` so bằng tuyệt đối float `!=` apical/occlusal/length khi `version > 10` và tiếp tục nạp kèm cảnh báo. `ivn/catalog.py:review_catalog` so `==` tới 1 ULP và chặn qua `require_match()`, không tự ghi đè `plan/plan.json`. `implants.py` dùng lưới kích thước chung; `case.rs` chỉ chặn file version mới hơn. |
| `[CXM_EXHAUSTED]` `collar_diameter` schema `<= 10` | `functions.sqlite`: `14096d9e0` L197 (`*(longlong*)(param_1+0x130)==0 \|\| 10 < *(int*)(param_1+8)`), `14096cc70` L107; `BlueSkyPlan4_handpieces.xml` & `01_Original_Archive-004.7z!BlueSkyPlan/BlueSkyPlan4/handpieces.xml` (cùng SHA1 `c71fcf4fe7f25cbd88526cfbe1bc4292d964a849`); `implants.py` | **Xác nhận đúng:** cả ghi (`14096cc70`) lẫn đọc (`14096d9e0`) đều bỏ qua không lưu/đọc 3 float kích thước (`+0x1c0/+0x1c4/+0x1c8`, gồm cổ `0x1c4`) khi project có `catalog_ref` ở schema `<= 10`. `handpieces.xml` chỉ có cặp `short`/`long`, `implants.py` chỉ có lưới chung, file `.bsc` trong 7z là catalog hiện hành (không chứa snapshot lịch sử của ca cũ). Không thể khôi phục cổ thiếu của ca schema `<= 10`; đánh dấu `unverified_neck` và chặn là đúng. |
| Ưu tiên sleeve & `LipHeight` (`R-25-03`, `R33-01`) | `functions.sqlite`: `1405db110`, `14025d990`; `K3_guide_dossier.md`; OSS `guideBuilder.ts`, `guideValidate.ts` | `resolve_sleeve` giữ đúng thứ tự `saved -> catalog -> bsr_observed_*` (`6.95` chung / `4.95+2*wall` slot); `LipHeight` tách riêng metadata (`0` hợp lệ, `<0` là sentinel chuyển `shared`) khỏi bề rộng hướng kính (`bore_diameter_mm`, `seat_spec_bsr`). |

## Kết quả probe độc lập (`tests/test_audit_v203.py`)
- **Tampering ±1 ULP (`np.nextafter`):** `load_case_plan`, `review_catalog`, `SafetyLinkConfig`, `check_catalog_guide`, `run_guide_pipeline`, `run_guide_from_pose` bắt 100% sai lệch ±1 ULP trên mọi trường kích thước (`implant`, `scanbody`, `sleeve`, `lip`, `abutment`, `pin`, `HandpiecePreset`), không sửa file gốc. Ghi nhận K3 `drill_depth_mm` giữ dung sai `_FIT_TOL_MM = 1e-9` cho tổng chiều dài mũi khoan (`nextafter(17.5, -inf)` chọn với `spare < 0`, lệch `2e-9` -> `no_fit`).
- **NaN / Inf / âm / 0 / sai kiểu:** bị từ chối ở `CatalogItem`, `HandpiecePreset`, `SleeveSpec`, `LipHeight`, `ImplantSolid`, `seat_spec_bsr`, `bore_diameter_mm`; riêng `10**400` lọt `OverflowError` (P2).
- **Ưu tiên sleeve, schema `<= 10` và lip:** `saved` bị sửa lệch 1 ULP không bị `catalog` ghi đè ở `resolve_sleeve` và bị `check_catalog_guide` chặn; `schema_version` 1/9/10 thiếu cổ báo `unverified_neck` và chặn (khác `schema >= 11` báo `diameter_mm`); `LipHeight` kiểm đủ `local in (-5, -1e-16, 0, 1e-16, 1.5, None)` × `for_all in (False, True)` + `NaN`/`Inf`/`<0`.
- **Kit toàn plan & safeguard:** `1, 2, 32, 34` slot đều chặn cả plan khi slot cuối lệch kit (vượt giới hạn 32 slot của BSR); giữ `G1–G3`, cận dưới ống thần kinh `<= 0`, va chạm chóp côn và chặn xuất STL khi vi phạm độ dày mỏng (`G1`).

## Ca mẫu thật (`PythonSlicer`, UTF-8, `import ivn` -> `AUDIT-V203/ivn/__init__.py`)
Chạy `bench_a11_21_guide_speed.prepare -> load_case_plan -> run_guide_from_pose` (`spacing_mm=0.23`, `IMPLANTVN_DEMO_BUNDLE_DIR=/Users/dinhphuhuy/Desktop/implant/implantvn/outputs/demo_bundles`):
- `real_lower`: kit khớp xuất STL `38496` mặt, `closed=True`, `comps=1`, `self_int=0`, `min_thk=2.638322` mm, `kit_ref=SYNTH-KIT`, `sleeve_src=saved`; kit đổi -> chặn; lệch 1 ULP đường kính -> chặn; schema 10 thiếu cổ -> chặn (`unverified_neck`).
- `real_upper`: kit khớp xuất STL `49036` mặt, `closed=True`, `comps=1`, `self_int=0`, `min_thk=2.622053` mm, `kit_ref=SYNTH-KIT`, `sleeve_src=saved`; kit đổi -> chặn; lệch 1 ULP đường kính -> chặn; schema 10 thiếu cổ -> chặn (`unverified_neck`).

## Kiểm thử & cổng
- `pytest -q tests/test_audit_v203.py` (`.venv`): **47 passed, 2 xfailed** in 11.43s.
- `pytest -q -n 4 --dist loadfile` nhóm `catalog / guide / safety_link / case_store / multi_implant / v2_03 / audit_v203` (11 file): **350 passed, 2 xfailed, 2 warnings** in 437.23s.
- `scripts/check_portability.py`: **OK (0 portability violations found)**.
- `scripts/check_wp_gate.py --wp AUDIT-V203 --base team/V2-03`: chạy trước khi commit.
