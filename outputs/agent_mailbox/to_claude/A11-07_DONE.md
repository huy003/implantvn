# A11-07 DONE - dong luoi IOS ho o lop CAD (ESTIMATED)
- Commit: xem `git log -1 team/A11-07` (nhanh team/A11-07, chua push).
- Code: `ivn/ios_close.py::close_open_scan` (+ `IOSCloseParams`, `load_preset`), preset `config/presets/ios_close_ivn.json` (preset_source=ivn_estimated_no_bsr_formula, requires_doctor_confirmation=true), doc `docs/research/A11-07_ios_close.md`.
- Wired: `slicer/.../logic/real_sample.py::build_real_sample_bundle` -> `logic/ios_close_step.py::close_bundle_meshes` (bundle.cad_meshes + meta["ios_close"]; loi = UNKNOWN, khong chan nap ca; `cad_mesh_for` fail closed).
- Slicer: nut "Dong luoi IOS ho (ESTIMATED)" = `ui/ios_close_panel.py::IOSClosePanel`, dang ky Buoc 4 trong `ui/main_shell.py` (+5 dong). Khong tu approved.
- BSR evidence: L1-L2 chi nhan/luong ("Holes Closing Tool", "Hole Diameter" nguoi dung nhap, `is_patch_face`, "Failed to close all holes" @0x1402f74e0, 0x140c31fb0); KHONG co cong thuc. Dong day (extrude+nap) la phuong an IVN.
- Tests: full `pytest -q tests slicer/ImplantVN/tests` = 2953 passed, 22 skipped; portability 0 violations. Moi: tests/test_ios_close.py (ban cau ho/ong ho: chi=2, the tich giai tich, fail-closed), slicer/ImplantVN/tests/test_ios_close_step.py.
- Benchmark (Slicer 5.8, giay, may dang tai; 2 scan that, ~0.47M / 0.58M mat; spacing 1.5 mm, offset 1.0 mm):
| scan | close VTK | close numpy | offset flying_edges | offset marching_tets |
|---|---|---|---|---|
| mandible 466789 f, 6 loops | 2.49 | 1.55 | 26.4 (12584 f) | 28.3 (39612 f) |
| maxilla 582090 f, 5 loops | FAIL (patch sai chieu, fail closed) | 1.98 | 32.8 (13430 f) | 34.0 (43536 f) |
- Ket luan: VTK fill khong nhanh hon numpy => backend "auto" = numpy; VTK chi khi chon tuong minh. Offset chu yeu SDF, FlyingEdges chi nhanh hon marching_tets ~1-2 s o spacing nay.
- Chua giai quyet: chi=-7 (mandible)/1 (maxilla) do topo luoi goc; chua lam "clean and smooth boundary"; tham so preset (30 mm, day 8 mm, ti le <=4.0) la tham so mo cho bac si xac nhan; chua kiem tu cat toan cuc ngoai cong offset.
