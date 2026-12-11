# A11-14 DONE (Sonnet Dev) - khoa ca that theo du lieu
- Moi: slicer/.../logic/real_unlock.py (loader + khoa), logic/real_plan.py (Buoc 8-9 ca that), ui/real_seed_panel.py (moc L8), tests/test_real_unlock.py (12 test).
- File duyet: config/real_case_unlock.local.json (gitignored; env IVN_REAL_UNLOCK_FILE). Chi tinh khi du approved_value + approved_by (trong reviewers.json) + approved_at; proposed khong bao gio tinh; *_TEMPLATE khong nap.
- Khoa = danh sach THIEU (tieng Viet): nguong chua duyet, buoc truoc chua duyet, moc L1/L2/L3/L8 chua dat, thieu catalog that (config/catalogs/real_catalog.local.json) / bang gia (config/real_price_list.local.json).
- Buoc 4: T01-T10 (ghi de preset dang ky). B5: T15,T16. B6: T17-T19. B7: T20(ham duoi),T23,T25 + B5,B6 duyet + moc + catalog. B8: T26,T27(ham tren),T28,T29. B9: bang gia + B8 duyet.
- Editor B7 ca that bat khi du dieu kien; _from_real_bundle lay error_budget/min_wall/rang buoc tu gia tri duyet, thieu -> UNKNOWN. B8: 1 ung vien = pose bac si dat. B9 PDF (nguon duyet tung nguong + ESTIMATED) / XNav NGHIEN CUU.
- Chuoi khoa cu 4-9 da bo; bundle luu ban cu (meta.locks 4-9) bi bo qua. Buoc 2/3 van khoa khi thieu phan doan.
- Test: 3130 passed (lan 1, 5 fail da sua: test_real_sample x4, test_reg_step) + slicer/tests 270 passed sau sua; portability OK; Slicer synthetic click-through R46/R16 PASS 9/9.
- Slicer that real_lower/real_upper (file duyet TEST trong scratchpad): Buoc 1 mo; B2/B3 KHOA (bundle khong co seg.npz, chua chay DentalSegmentator); bo qua khoa seg (chi probe) -> B2,B3 duyet, B4 MO (lock None) nhung khong duyet duoc: can moc IOS/CBCT + QC; B5-9 khoa dung ly do (B4 chua duyet; B7 thieu L1/L2,L3,L8,catalog; B9 thieu bang gia).
- Mo: T11-T14,T21,T22,T24 chua noi vao panel (khong khoa); Buoc 7 chua co 3D scene implant cho ca that (chi nhap so); doi tuong B8 hinh thuc (1 ung vien); chua chay Buoc 7-9 trong Slicer that vi thieu moc; chi phi PDF = UNKNOWN (khong co bang hang muc).
