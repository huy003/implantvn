# A9-12R — Sonnet Reviewer — VERDICT: PASS (3 ghi chú, 0 chặn)
- Test: slicer 91 passed; e2e 7 passed; check_portability 0 vi phạm; diff không chạm `ivn/` (0 file).
- LPS<->RAS: probe độc lập (affine xoay 17/-33/41 độ + spacing 0.3/0.45/1.2 + dịch): ijkToRAS == diag(-1,-1,1)@M_lps, round-trip khớp, tâm voxel (không lệch nửa voxel). Trụ: platform/apex đúng tâm, thể tích có dấu dương (pháp tuyến ra ngoài); markup line điểm 1 = platform, điểm 2 = chóp.
- Ca phantom: platform nằm trong mask xương, chóp trong xương (R46) / vùng ghép-xoang (R16, đúng nâng xoang); mão nằm ngoài xương phía ngược trục (-4.4/-4.6 mm). Phantom affine chỉ trục-thẳng nên phép xoay chỉ được kiểm bằng probe này.
- API Slicer: addVolumeFromArray(ijkToRAS=), AddEmptySegment(id,name), updateSegmentBinaryLabelmapFromArray(arr,node,id,ref), CreateClosedSurfaceRepresentation, vtkMRMLModelNode.SetAndObservePolyData, MarkupsLine.AddControlPoint khớp tài liệu 5.x; không có Slicer thật trên máy nên chưa chạy slicer_smoke live (SKIP offline).
- Cổng: phiên mới chỉ mở Bước 1; export chặn khi actor rỗng/agent/claude hoặc Bước 9 chưa duyệt; bind Bước 8 chỉ sau mở khóa; cảnh báo phantom là QLabel luôn tạo, không có nhánh ẩn.
- run_case_pipeline vs base (5268a5e): chạy run_demo 2 lần nhánh + 1 lần base; options_table giống hệt; khác biệt chỉ UID/sha/notes/last_hash/thời gian, y hệt nhiễu giữa 2 lần chạy cùng nhánh => không đổi kết quả.
- Ghi chú 1 (thấp): PDF dựng sẵn lúc nạp với reviewer tổng hợp của fixture, gắn vào PlanTolerance.approved_by; xuất PDF chỉ chép file, không tái tạo theo bác sĩ thật.
- Ghi chú 2 (thấp): bind_demo_decision_panel đổi actor sẽ addWidget lần nữa (trùng widget); chưa có hook gọi lại sync_layer_display_nodes khi bật/tắt layer sau khi nạp (cổng bước vẫn thắng lúc refresh).
- Ghi chú 3 (thấp): build_demo_bundle chạy ~10-20 s trên luồng UI, không processEvents; smoke chỉ kiểm segment không rỗng chứ không so đếm voxel với bundle.
