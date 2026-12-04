# ARCHITECT_TASK — bảng phạm vi (mỗi việc được ghi vào đâu)

Việc chưa có dòng ở đây → agent dừng, ghi ASK. Thiếu dòng là lỗi của Lead.
Mọi việc đều được ghi thêm: thư DONE/ASK của mình trong `outputs/agent_mailbox/to_claude/`.
**Không branch, không lệnh git ghi** — mọi agent dùng chung một thư mục làm việc; phạm vi các việc chạy song song không được chồng file. `requirements.txt`, `THIRD_PARTY.md`, `docs/metrics.csv` chỉ Lead sửa (agent ghi nhu cầu vào thư DONE). Lead commit sau khi việc kiểm PASS.

| Việc | WP | Được ghi | Cấm ghi | (cũ) |
|---|---|---|---|---|
| I001 | WP-13 chi phí | `ivn/cost.py`, `tests/test_cost_extra.py`; gỡ dòng xfail trong `tests/contracts/test_wp13_cost.py` | phần còn lại của `tests/contracts/` | — |
| I001C | Kiểm sơ bộ I001 (Carbon) | thư DONE | mọi file code | — |
| I001R | Kiểm I001 (Sol, khác hãng với Neon) | `outputs/agent_mailbox/to_claude/I001R_DONE.md` | mọi file code | — |
| I001X | Kiểm khác hãng I001 (Astra, đụng tiền) | thư DONE | mọi file code | — |
| I002 | WP-01b QC mesh | `ivn/mesh_qc.py`, `tests/test_mesh_qc_extra.py`; gỡ xfail trong `tests/contracts/test_wp01b_mesh_qc.py` | như trên | — |
| I002C | Kiểm sơ bộ I002 (Carbon) | thư DONE | mọi file code | — |
| I002R | Kiểm I002 (Sol) | thư DONE | mọi file code | — |
| I003 | WP-01c case store | `ivn/case_store.py`, `tests/test_case_store_extra.py`; gỡ xfail trong `tests/contracts/test_wp01c_case_store.py` | như trên | — |
| I003C | Kiểm sơ bộ I003 (Carbon) | thư DONE | mọi file code | — |
| I003R | Kiểm I003 (Sol) | thư DONE | mọi file code | — |
| I004 | WP-07c phantom IOS + contract registration | `ivn/geom/phantom_ios.py`, `ivn/reg.py` (chỉ stub + docstring), `tests/contracts/test_wp07_reg.py` (xfail strict) | `ivn/frames.py`, các file geom đã có | — |
| I004R | Kiểm I004 (Carbon) | thư DONE | mọi file code | — |
| I004X | Kiểm I004 (Astra) | thư DONE | mọi file code | — |
| I005 | WP-09 SPEC planner | `docs/specs/WP09_planner_SPEC.md` | mọi file code | — |
| I006 | WP-04bc phantom xoang + contract | `ivn/geom/phantom_sinus.py`, `ivn/sinus.py` (stub), `tests/contracts/test_wp04b_sinus.py` (xfail strict) | file geom đã có | — |
| I006R | Kiểm I006 | thư DONE | mọi file code | — |
| I007 | WP-03 SPEC Slicer shell | `docs/specs/WP03_slicer_shell_SPEC.md` | mọi file code | — |
| I008 | Nghiên cứu AREG_IOSCBCT | `docs/research/I008_areg_ioscbct_notes.md` | mọi file code | — |
| I009 | Nghiên cứu Slicer API | `docs/research/I009_slicer_api_notes.md` | mọi file code | — |
| I010 | Benchmark DentalSegmentator M1 (chờ Owner duyệt tải) | `docs/research/I010_dentalseg_m1_benchmark.md` | mọi file code | — |
| I011 | WP-14a JSON schema | `ivn/schema/case.schema.json`, `ivn/schema_validate.py`, `tests/test_schema.py` | `tests/contracts/` | — |
| I011C | Kiểm sơ bộ I011 (Carbon) | thư DONE | mọi file code | — |
| I011R | Kiểm I011 (Sol) | thư DONE | mọi file code | — |
| I012 | WP-06 form chất lượng xương | `ivn/bone_quality.py`, `tests/test_bone_quality.py` | `tests/contracts/` | — |
| I012C | Kiểm sơ bộ I012 (Carbon) | thư DONE | mọi file code | — |
| I012R | Kiểm I012 (Sol) | thư DONE | mọi file code | — |
| I013 | WP-07 implement registration (cc) | `ivn/reg.py`, `tests/test_reg_extra.py`, gỡ xfail `tests/contracts/test_wp07_reg.py` | `ivn/frames.py`, `ivn/geom/` | — |
| I013R | Kiểm I013 (Carbon) | thư DONE | mọi file code | — |
| I013X | Kiểm I013 (Astra) | thư DONE | mọi file code | — |
