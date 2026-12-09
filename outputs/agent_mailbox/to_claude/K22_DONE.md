# K22_DONE - Nav export trung lập + undercut/hướng lắp (nhánh wp/K22)
- Mới: `ivn/nav_export.py` (JSON schema 1.0.0, CBCT_LPS mm, ma trận cột x=y×z, hash volume, provenance RESEARCH ONLY, đọc lại fail closed), `ivn/insertion.py` (undercut_map, insertion_direction_check, search_insertion_direction opt-in).
- Quy ước: direction = hướng ĐẶT máng, tháo = -d; undercut = tia theo -d gặp lại mesh; khớp block-out guide_body (test D_sw<0 trên cùng SDF).
- Test: test_nav_export 31, test_insertion 12 (cầu, cầu nghiêng, trụ, nấm + nghiêng tính tay, độ sâu R-ρ, nhất quán block-out, ca lỗi).
- Full pytest: 2525 passed, 18 skipped, 0 failed (1538s). check_portability: 0 vi phạm.
- Khác đề: trụ đóng kéo ngang chỉ nửa lưng là undercut (không "toàn bộ"), nhất quán với cầu; test chứng minh.
- Giới hạn: synthetic; chưa BVH (O(n·m) theo bbox); chưa kiểm dấu hướng theo cung hàm, FDI→Universal, nerve, transform CT.
- OSS: DentCraft axis.rs chỉ tham khảo ý tưởng (không port), FSP chỉ đọc; THIRD_PARTY.md +2 dòng. Không sửa guide_body/planner/decision/sinus/reg/contracts.
- R-H dossier: dùng làm danh sách khía cạnh; sau kiểm chứng (R_H_verification) đối chiếu trong K22.md §8. Tài liệu: docs/knowledge/K22.md; DECISIONS +1 dòng.
