VERDICT: FAIL

# AUDIT-V260 · Kiểm chéo Wave 7

16/12/2026 · `team/AUDIT-V260` · `d714fa6..51ba1dc` · Đối chiếu trực tiếp `opus_round2_clinical_phi_windows_audit.md` §1 và hợp đồng V2-50.
Phát hiện 3 P1, không phát hiện P0. Chặn tích hợp trước khi sửa và kiểm chéo lại. Đường dẫn UI và logic dưới đây tính từ `slicer/ImplantVN/ImplantVNLib/`.

## P1-A · CS-2 · Kiểm vị trí A nhưng xuất STL cho vị trí B đang va chạm

`logic/real_plan.py:92–112` kiểm pose hiện hành A. `ui/guide_export_panel.py:636–645,1148–1189` ưu tiên trục thủ công B và kiểm lại A khi đóng hộp thoại. Không có kiểm tra B khớp phương án Bước 8 trước khi chuyển B vào `SleeveInput`.
Phantom hàm dưới, demo, giả lập đủ duyệt 1–9. A đạt +2,847 mm hiệu dụng. B cách A 9 mm, khe hình học −3,000 mm, `collision_canal=True`, `FAIL`. CAD mặc định ghi `guide.stl` 6.979.284 byte và `metadata.json` 3.929 byte. Cổng vẫn mở cho A.
Tái hiện tại root với `PYTHONPATH="$PWD:$PWD/slicer/ImplantVN"` bằng Python .venv qua resource_guard. Dùng dữ liệu tổng hợp, ngưỡng thử V2-50, thay nguồn widget, điểm, lưới và tình trạng bảng giá. Giữ nguyên kiểm duyệt, phép đo và bộ ghi CAD.

```python
import sys, tempfile, numpy as np
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch
from tests import test_v2_60_clinical_gates_and_multi_canal as t
from tests.test_mesh_offset import box
from scripts.slicer_v250_canal_consistency_check import _approved
from ImplantVNLib.logic import real_plan, real_unlock
from ImplantVNLib.logic.implant_edit import evaluate_pose
from ImplantVNLib.ui import guide_export_panel as ui
sys.modules["qt"] = NS()
sys.modules["vtk"] = NS(vtkMatrix4x4=lambda: NS(GetElement=lambda i,j: float(i==j)))
s = t.ShellSession(pathway="mandible", workflow_mode="demo")
s.load_real_bundle(t._synthetic_real_bundle("lower"))
s._approved = _approved()
s.set_real_implant_seed((15,24,30), (0,0,-1), 4, 10, t.DOCTOR)
s.real_decision_pose = s.current_real_pose()
path = t.build_canal_draft([(24,y,25) for y in (12,24,36)], 1., input_frame="CBCT_LPS").path
s.real_inputs.update({t.CLINICIAN_CANAL_INPUT: lambda: path, "canal_points": lambda: 3})
for i in range(1,10):
    s.gate.approve_step(i, t.DOCTOR)
axis = np.array([[24.,24.,30.],[24.,24.,20.]])
rim = np.array([[16.,16.,32.],[32.,16.,32.],[32.,32.,32.],[16.,32.,32.]])
v,f = box((11.,11.,4.))
v += [24.,24.,28.]
params = dict(implant_diameter=4,channel=2,outer=11,height=7,offset=2.4,seat=3.6,
              shoulder=4,undercut=.5,eps=.05,spacing=.23)
with tempfile.TemporaryDirectory() as d, patch.object(real_unlock,"price_list_status",return_value=(None,"")):
    p = t._guide_panel_for(s,Path(d),manual=True)
    del p.step.export  # bỏ mock của fixture, gọi GuideExportStep.export thật
    p.fields = {k:(NS(text=str(x)),k) for k,x in params.items()}
    points = lambda node,minimum=3: axis if minimum==2 else rim
    with patch.object(ui,"points_from_markups_node",points), patch.object(ui,"mesh_from_model_node",return_value=(v,f)):
        ctx,a,ra = real_plan.evaluate_current(s)
        b = t.EditPose.from_pose(p._implant_plan())
        rb = evaluate_pose(ctx,b)
        assert not a.same_as(b) and ra.verdict=="PASS" and rb.verdict=="FAIL"
        print(ra.metrics["clearance_canal_effective_mm"],rb.metrics["clearance_canal_mm"],rb.metrics["collision_canal"],flush=True)
        p._on_export()
        print(s.gate.can_export_report(),s.current_real_pose().same_as(a),p.step.last_result.stl_path.stat().st_size)
```

Khắc phục bằng cách ràng buộc đúng plan đưa vào CAD với pose đã chốt khi kiểm quyền và trước ghi. Đổi trục hoặc đường kính phải đo lại và duyệt lại.

## P1-B · CS-2 · Xem trước vẫn ghi STL khi chưa duyệt

Trên cả hai bundle, tạo bản sao trong RAM mang `LOCAL_CLINIC_CBCT`, đặt mã giả và thông tin hash khớp, giữ IOS đúng hàm, qua `load_real_bundle` và `validate_clinic_identity`. Mở demo, 13/13 artifact nháp. Dùng `propose_auto_registration`, `find_arch_site` và `research_sleeve_input` như `bench_a11_18_real_guide.prepare` để đặt mốc L8.
Truyền lưới đã ghép cho panel, gọi `_on_preview()`, chờ `_preview_future.result()`. `_preview_key` hợp lệ dù `can_export_report()==False`. `ui/guide_export_panel.py:880–885,983–1004,730–756` gọi `ivn/guide_pipeline.py:414–453` ghi `guide.stl` và metadata vào `guide-preview-draft-*/preview`.
`real_lower` 727.884 byte / 14.556 tam giác, `real_upper` 893.484 byte / 17.868 tam giác. Header PREVIEW, `preview_only=True`, đúng 84 + 50×N byte. Tệp tạm tồn tại đến `_clear_preview()`, đã xác nhận dọn cả hai. Không xuất gói chính thức. Giữ bản xem trước của ca phòng khám trong RAM để đáp ứng yêu cầu không ghi STL.

## P1-C · V2-54 · Lỗi khởi tạo ống bị hiểu là chưa vẽ

Dùng `_multi_implant_fixture(step_mm=14.)` của V2-60, R41/R43, WaxUp như test bridge, `height=5.0`. Đăng ký `CanalPanel.clinician_canal` trên phiên đang mở, cho phép vẽ. Trong `_toggle_placement(True)`, cho constructor `ui.canal_panel.SlicerCanalScene` ném `CanalStepError("MRML failed")`.
UI báo “Chưa đo được”, giữ `_startup_error` với `_scene=None`. `ui/canal_panel.py:226–236,427–430` trả None, `logic/implant_edit.py:733–738` chỉ kiểm `_sync_error`. `resolve_clinician_canal` trả `(None,None)`, `logic/multi_implant_step.py:373–381` bỏ qua phép gộp.
Cả hai nhánh lấy 7,998 mm từ mask, không có vi phạm ống. WaxUp trả `blocked=False`. Implants-only vẫn blocked vì thiếu cầu theo `ivn/planner.py:2089–2090`. Cần chuyển lỗi khởi tạo của ca hiện hành thành lỗi nguồn tới khi khởi tạo thành công.

## Kiểm tra đối chứng và giới hạn

- CS-1/3 đạt ma trận yêu cầu. 130 lần thử 5 trạng thái cấm × 13 artifact × 2 tác nhân bị từ chối. Chặn 4 mã rỗng/sai kiểu ở draft, 145/145 thử sửa phiên bản hoặc chuyển 4 trạng thái người dùng, giữ nguyên đồ thị và log. 15/15 thao tác với `dr.botha`, `dr.claudette`, `codexa.nguyen` thành công.
- Hai `is_ai_actor` khớp 527/527, chặn `GPT4o`, `c\u200do\u2060dex2`, `Aİ`. Cả hai vẫn lọt `Grok-4` và `Сlaude` chữ С Cyrillic, đúng giới hạn CS-4 ngoài phạm vi vá. Riêng `draft_ai` nhận `by="\u200d"` và ghi log với mã vô hình vì `strip()` không loại ký tự này (`ivn/review.py:136`).
- CS-6 chặn nguyên tử 6 tổ hợp rejected/superseded, 2 mức chưa duyệt upstream và 6 lỗi chèn sau từng transition Bước 3. Trạng thái, log không đổi, Bước 4 vẫn khóa.
- P2 CS-6 còn biên mở sẵn. Sau 1–2, gọi `approve_step("anatomy_teeth",actor)`, từ chối `anatomy_canal`, rồi `approve_step(3,actor)` thất bại. Bước 4 mở cả trước và sau do chỉ phụ thuộc răng và intake (`workflow_gate.py:210,271–280`). Xóa hẳn `fdi_site` trong đồ thị thử gây KeyError khi duyệt và hỏi Bước 4, không ghi log. Xóa `anatomy_canal` khiến `step_artifacts` bỏ qua nó và duyệt được Bước 3.
- CS-2 đã khóa 10 đường kiểm/xuất trực tiếp gồm `require_export`, PDF nháp, PDF chính thức, XNav, `_on_export` tự động và thủ công, `_export_from_pose`, `start_package`, `_finish_package` với Future hoàn tất và Package thật, `_on_export_pdf`. Không ghi tệp trên hai phantom clinic ở từng mức 0–8, hàm dưới đủ 9 với ống FAIL, lỗi hình học hoặc đọc lỗi, và hai mẫu đổi nhãn ở mức 0. Demo gốc xuất PDF hợp lệ trực tiếp và qua shell, lần lượt 9.911 và 9.727 byte.
- V2-54 phantom cả hai nhánh, mask xa 7,998 mm. Khe tay hiệu dụng dự kiến/đo được +0,300/+0,300 và −0,700/−0,700 mm. Mask chạm thắng ống xa với −0,200 mm. Chỉ có ống hợp lệ +2,800 mm. Thiếu cả hai, mask rỗng, hình học lỗi hoặc provider ném lỗi đều UNKNOWN và blocked. Dừng worker thật tại `_site_clearances`, đổi ống, xóa ống hoặc gây lỗi rồi nhả. `_finish` hủy 6/6 kết quả cũ và giữ 2/2 đối chứng.
- PythonSlicer trên ROI hai mẫu, pose và cầu giả lập. R41 `real_lower` cả hai nhánh từ +4,005 xuống −3,200 mm rồi UNKNOWN, vẫn có vi phạm thành xương. R43 giữ UNKNOWN do mask không cho số đo tin cậy. `real_upper` bỏ qua ống hàm dưới. `slicer_v250_canal_consistency_check.py` toàn ảnh đạt cả hai mẫu, Bước 7/8 và nội dung PDF nhất quán.
- macOS UTF-8, PythonSlicer 3.9.10 và .venv 3.14.6 cùng nạp `AUDIT-V260/ivn/__init__.py`. Không mở GUI, mô phỏng widget và một số đầu vào MRML. Chưa chạy máy trạm Windows hay nghiệm thu lâm sàng.
- Đúng 7 tệp pytest yêu cầu qua `resource_guard.py --kind python --wait`, giới hạn một luồng, `-q -rs -n 1` → **530 passed in 96.69s**. AST_39_OK 10 tệp, portability 0, Windows readiness 0/258, WP V2-60 base main OK, `git merge-tree --write-tree main HEAD` sạch.
- Đối chiếu BSR K2/K4, `x/tech/functions.sqlite` BSP 0x140b2eb30 / 0x140e19010, `x/tools/output/BlueSkyPlan_Anatomy/snippets/texts` và `01_Original_Archive-004.7z` wizard.xml/models.xml. OSS `Dental-CBCT-Viewer/src/core/guideValidate.ts` và `dentistry-implant-planner/dentistry/plan_safety.py`. Dùng cận bảo thủ và lỗi nguồn theo V2-50, không thay ngưỡng.
