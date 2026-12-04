# ARCHITECT_TASK — bảng phạm vi (mỗi việc được ghi vào đâu)

Việc chưa có dòng ở đây → agent dừng, ghi ASK. Thiếu dòng là lỗi của Lead.
Mọi việc đều được ghi thêm: thư DONE/ASK của mình trong `outputs/agent_mailbox/to_claude/`.
**Không branch, không lệnh git ghi** — mọi agent dùng chung một thư mục làm việc; phạm vi các việc chạy song song không được chồng file. `requirements.txt`, `THIRD_PARTY.md`, `docs/metrics.csv` chỉ Lead sửa (agent ghi nhu cầu vào thư DONE). Lead commit sau khi việc kiểm PASS.

| Việc | WP | Ai | Được ghi | Cấm ghi | Kiểm |
|---|---|---|---|---|---|
| I001 | WP-13 chi phí | Neon | `ivn/cost.py`, `tests/test_cost_extra.py`; gỡ dòng xfail trong `tests/contracts/test_wp13_cost.py` | phần còn lại của `tests/contracts/` | I001C → Lead (đụng tiền: Lead kiểm kỹ) |
| I001C | Kiểm sơ bộ I001 | Carbon | thư DONE | mọi file code | — |
| I002 | WP-01b QC mesh | Neon | `ivn/mesh_qc.py`, `tests/test_mesh_qc_extra.py`; gỡ xfail trong `tests/contracts/test_wp01b_mesh_qc.py` | như trên | I002C → Lead |
| I002C | Kiểm sơ bộ I002 | Carbon | thư DONE | mọi file code | — |
| I003 | WP-01c case store | Neon | `ivn/case_store.py`, `tests/test_case_store_extra.py`; gỡ xfail trong `tests/contracts/test_wp01c_case_store.py` | như trên | I003C → Lead |
| I003C | Kiểm sơ bộ I003 | Carbon | thư DONE | mọi file code | — |
| I004 | WP-07c phantom IOS + contract registration | Carbon | `ivn/geom/phantom_ios.py`, `ivn/reg.py` (chỉ stub + docstring), `tests/contracts/test_wp07_reg.py` (xfail strict) | `ivn/frames.py`, các file geom đã có | I004R → Lead |
| I004R | Kiểm I004 | Neon | thư DONE | mọi file code | — |
| I005 | WP-09 SPEC planner (đầu ra = `ivn.decision.Candidate`) | Carbon | `docs/specs/WP09_planner_SPEC.md` | mọi file code | Lead |
| I006 | WP-04bc phantom xoang + contract | Carbon | `ivn/geom/phantom_sinus.py`, `ivn/sinus.py` (stub), `tests/contracts/test_wp04b_sinus.py` (xfail strict) | file geom đã có | I006R → Lead |
| I006R | Kiểm I006 | Neon | thư DONE | mọi file code | — |
| I007 | WP-03 SPEC Slicer shell | Carbon | `docs/specs/WP03_slicer_shell_SPEC.md` | mọi file code | Lead |
| I008 | Nghiên cứu AREG_IOSCBCT | Neon | `docs/research/I008_areg_ioscbct_notes.md` | mọi file code | Carbon lấy mẫu |
| I009 | Nghiên cứu Slicer API | Neon | `docs/research/I009_slicer_api_notes.md` | mọi file code | Carbon lấy mẫu |
| I010 | Benchmark DentalSegmentator M1 (chờ Owner duyệt tải) | Carbon | `docs/research/I010_dentalseg_m1_benchmark.md` | mọi file code | Lead đọc số |
| I011 | WP-14a JSON schema | Neon | `ivn/schema/case.schema.json`, `ivn/schema_validate.py`, `tests/test_schema.py` | `tests/contracts/` | I011C → Lead |
| I011C | Kiểm sơ bộ I011 | Carbon | thư DONE | mọi file code | — |
| I012 | WP-06 form chất lượng xương | Neon | `ivn/bone_quality.py`, `tests/test_bone_quality.py` | `tests/contracts/` | I012C → Lead |
| I012C | Kiểm sơ bộ I012 | Carbon | thư DONE | mọi file code | — |
| I013 | WP-07 implement registration | Neon | `ivn/reg.py`, `tests/test_reg_extra.py`, gỡ xfail `tests/contracts/test_wp07_reg.py` | `ivn/frames.py`, `ivn/geom/` | I013R → Lead |
| I013R | Kiểm I013 | Carbon | thư DONE | mọi file code | — |
| I014R | Kiểm nháp WP-16/17 Decision Engine + Knowledge Base (code của Lead) | Carbon | thư DONE | mọi file code | — |
| I014N | Kiểm độc lập nháp WP-16/17 (không đọc thư I014R trước khi viết xong) | Neon | thư DONE | mọi file code | — |
| I015 | WP-17 báo cáo đánh giá từ kho tri thức | Neon | `scripts/ekb_report.py`, `tests/test_ekb_report.py` | `ivn/decision/`, `ivn/knowledge/`, `tests/contracts/` | I015C → Lead |
| I015C | Kiểm sơ bộ I015 | Carbon | thư DONE | mọi file code | — |
| I016 | Nghiên cứu đối thủ / tính mới | Neon | `docs/research/I016_decision_support_landscape.md` | mọi file code | Lead |
| I017 | SPEC bảng quyết định trong Slicer | Carbon | `docs/specs/WP16b_decision_panel_SPEC.md` | mọi file code | Lead |
| I019R | Kiểm chéo I019 | Neon | thư DONE | mọi file code | — |
| I019 | WP-16a contract adapter planner → Candidate | Carbon | `ivn/decision/adapter.py` (chỉ stub + docstring), `tests/contracts/test_de03_adapter.py` (xfail strict) | file khác trong `ivn/decision/`, `ivn/geom/` | I019R → Lead |

Việc cũ I001R–I013X (Sol, Astra) và việc của cc đã hủy 05/12: Owner bỏ Codex/Claude headless khỏi đội; Lead kiểm thay.
