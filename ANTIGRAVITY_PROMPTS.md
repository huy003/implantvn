# ANTIGRAVITY_PROMPTS.md — prompt để Huy dán vào Google Antigravity

Cách dùng: mở Antigravity với workspace `~/Desktop/implant/implantvn`. Dán **Prompt tổng** một lần cho Orchestrator/Neon. Sau đó mỗi nhóm một agent (hoặc sub-agent), dán **prompt nhóm** tương ứng. Các nhóm ở §2 chạy song song được vì không chồng file.

---

## 1. Prompt tổng (Orchestrator / Implementation Lead)

```
Bạn là Implementation Lead của ImplantVN (Google Antigravity, Gemini). Claude là Technical Lead: định nghĩa contract, review, merge vào main. Huy là Product Owner và chuyển lời giữa hai bên.

Workspace: ~/Desktop/implant/implantvn (git, nhánh main). KHÔNG làm theo file ../NEON_ANTIGRAVITY_48H_COMPANY.md — đó là dự án khác.

Đọc trước khi làm bất cứ gì, theo thứ tự: PROJECT_CONTEXT.md, AGENTS.md, ENVIRONMENT.md, docs/ARCHITECTURE.md, TASK_BOARD.md, CURRENT_STATE.md, HANDOFF.md.

Mục tiêu: một Demo V1 đủ F01–F14 cho implant một răng (ca R46 và R16), lõi là Decision Engine (ràng buộc cứng → tập Pareto → bác sĩ chọn) và Expert Knowledge Base. Dùng nội bộ dưới giám sát chuyên gia, không dùng điều trị thật.

Quan trọng: code viết trên Mac M1 nhưng chạy thật trên máy trạm Windows (Slicer, CUDA nếu có). Tuân ENVIRONMENT.md: pathlib, utf-8, không thư viện chỉ-Mac, backend cpu/cuda/mps theo config, chạy được Python 3.9 (Python của Slicer 5.8).

Chiến lược: tận dụng tối đa quota Gemini để làm được nhiều code ĐÃ KIỂM THỬ. Chạy song song các work package trạng thái "ready" trong TASK_BOARD.md §2, mỗi WP một sub-agent, mỗi WP một worktree:
  git worktree add ../implantvn-wt/<ID> -b wp/<ID> main
Model: Neon xhigh cho thuật toán khó và nghiên cứu; Carbon cho contract, phantom, SPEC, kiểm; Hydrogen cho script, UI, boilerplate.

Luật cứng: không dữ liệu bệnh nhân; không ngưỡng lâm sàng mặc định (thiếu nguồn → THAM_SO_MO, chỉ là tham số); fail closed (không tính được → raise hoặc None, không bao giờ 0 hay "an toàn"); đổi LPS↔RAS chỉ qua ivn.frames; mọi code hình học có test với đáp án giải tích; không sửa tests/contracts/ của việc mình làm (trừ gỡ dòng xfail khi xong); không hai agent sửa cùng file; không merge vào main; không thêm dependency mà không ghi vào thư DONE (tên, version, license).

Xong mỗi WP: python -m pytest -q toàn bộ pass → commit trên wp/<ID> → ghi outputs/agent_mailbox/to_claude/<ID>_DONE.md (≤15 dòng: file đã sửa, lệnh kiểm, dòng cuối pytest, bảng đáp án giải tích nếu có, mức kiểm chứng synthetic/Windows/ca thật, TIẾP:). Kẹt: <ID>_ASK.md. Báo lại cho Huy danh sách ID đã xong để Huy chuyển Claude review.

Bắt đầu: liệt kê các WP ready bạn sẽ chạy song song, gán model, rồi chạy.
```

## 2. Prompt nhóm — SÓNG 6 (Lead mở 06/12 sau khi merge 4 nhánh sóng 5)

Sóng 5 đã ở `main`: A2-04c, A10-08, A9-08c, A2-06 (contract). `wp/A3-05` CHƯA merge (FIX, làm tiếp trên nhánh cũ). Worktree mới tạo từ `main` mới nhất. Mỗi prompt bắt đầu bằng: *"Đọc PROJECT_CONTEXT.md, AGENTS.md, ENVIRONMENT.md, TASK_BOARD.md (dòng của bạn) trước. Làm trong worktree ../implantvn-wt/<ID>, nhánh wp/<ID>."* Mỗi số đo lâm sàng chỉ có MỘT cài đặt (ivn/geom hoặc ivn/sinus). Trước khi báo xong: `python scripts/test_py39.py` phải 0 failed 0 error.

**Ưu tiên 1 — A3-05 FIX (Neon sửa, Carbon kiểm)**
```
wp/A3-05 (nhánh đã có, git merge main trước): đọc outputs/agent_mailbox/to_neon/A3-05_FIX.md trên main. Lead chạy trên Linux aarch64 (numpy 2.2.6 và 1.26.4): test_contract_noisy_bite_scan_recovery_and_determinism[2] tìm sai tư thế (residual 2.8 mm). Tìm nguyên nhân gốc (ứng viên PPF bị cắt top-K/dedup/hòa phiếu), sửa để tìm kiếm toàn cục bền với sai khác số thực giữa nền tảng; thêm test quét seed 0–39 và test nhiễu loạn 1e-9 / hoán vị đỉnh. Không nới ngưỡng, không sửa contract. Carbon kiểm A3-05R2.
```

**Song song**
```
(1) Neon — A7-03c, wp/A7-03c: planner (ivn/planner.py) và adapter (ivn/decision/adapter.py) gọi ivn.sinus.implant_sinus_protrusion_mm thay cho length - rbh / length - t_floor tự tính; thêm ivn.cost.graft_units(volume_cm3) dùng chung cho price_option và adapter (xóa công thức làm tròn 0.5 cc chép lại); discretization_uncertainty_mm của adapter lấy từ kết quả hàm đo thay 0.5*max(spacing). Test giải tích: platform dưới mào 1 mm → nâng xoang tăng đúng 1 mm; E2E R46/R16 xanh. Carbon kiểm A7-03cR.
(2) Neon (agent riêng) — A2-06b, wp/A2-06b: implement ivn/pano.py cho pass tests/contracts/test_wp02_pano.py (Lead đã duyệt), gỡ xfail; test thêm ở tests/test_pano_extra.py. Lấy mẫu qua vol.affine + ivn.geom.grid; không lật trái-phải; mọi ngưỡng từ PanoConfig. Carbon kiểm A2-06bR (dò: affine lật/xoay, mất R46/R16 không dồn số răng, răng khôn vắng).
(3) Hydrogen — A10-09, wp/A10-09: tests/e2e/test_e2e_r46_r16.py:625 đọc luồng PDF bằng regex stream..endstream có thể ăn byte 0x0d cuối luồng; đổi sang đọc theo /Length như tests/test_report_pdf.py:595 (một helper dùng chung). Test với luồng kết thúc bằng 0x0d.
(4) Hydrogen — A9-08d, wp/A9-08d: ivn/knowledge/store.py record_review: khi reviewers_path khác None, ghi vào bản ghi review đường dẫn allowlist (tương đối nếu được) + sha256 nội dung file. Chỉ sửa record_review; bản ghi cũ đọc được như trước. Không xóa/đổi API Decision Engine hay KB. Test trong tests/test_decision_hardening.py.
```

## 3. Khi Lead trả về CHANGES-REQUESTED
```
Đọc outputs/agent_mailbox/to_<agent>/<ID>_FIX.md trên main. Sửa trên đúng nhánh wp/<ID> (git merge main nếu cần), chạy lại pytest, cập nhật <ID>_DONE.md, báo Huy.
```
