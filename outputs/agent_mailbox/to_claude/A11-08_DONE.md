# A11-08 DONE - backend SDF VTK C++ (nhanh 3.5-11x, chinh xac khong doi), nhanh team/A11-08, chua push
Commit: xem `git log -1 team/A11-08`. RESEARCH ONLY / SYNTHETIC + 2 scan that chi doc (khong luu ten/duong dan). Doc: docs/research/A11-08_sdf_backends.md; bench: scripts/bench_a11_08_sdf.py (Slicer 5.8.1, VTK 9.2, TBB 10 luong; may dung chung, load 7-40: ghi wall + cpu).
| diem nong | truoc (numpy / vtk_full) | sau (auto) | he so |
|---|---|---|---|
| H1 |d| than mang, ham that s=0.3, 4.95M nut (scan1) | vtk_full 82.0 s (numpy: vuot ngan sach cap, FAIL) | vtk_band 18.2 s | 4.5x |
| H1 scan2, 5.74M nut | 78.4 s | 22.7 s | 3.5x |
| H2 offset_mesh IOS dong, s=1.5 (scan1 / scan2) | 23.7 s / 28.6 s (numpy) | 3.6 s / 2.5 s (vtk_full) | 6.6x / 11x |
| H3 SDF mao 299k mat, s=0.1 | 22.9 s (numpy) | 5.0 s (vtk_band) | 4.6x |
| H3 build_crown_on_tibase (cung ca) | 30.0 s | 7.5 s (kin, V=447.102 giong het) | 4.0x |
Chinh xac: max |dphi| vs numpy = 2.4e-7 (H2), 3.0e-8 (H3), 0 / 9e-13 vtk_band vs vtk_full (H1); sai dau = 0; hop giai tich hop <= 1e-6 mm.
Chon (do): `backend="auto"` = VTK co -> vtk_full neu luoi <= 400k nut (VTK_FULL_MAX_NODES) else vtk_band; khong VTK -> numpy + WARNING. Nhan o SignedDistanceGrid.backend, MeshOffsetResult.sdf_backend, checks["sdf_backend"] (guide_body/guide_window), verification["sdf_backend"] (crown_tibase). Dau van la so quay 3 truc nen fail-closed giong het. vtk_band = chia nho tam giac dai (mieng va IOS toi 26 mm) + mat na dai EDT chung minh duoc + vtkSampleFunction da luong tren khoi 8^3.
Noi: mesh_offset (signed_distance_grid/offset_mesh/unsigned_distance_grid mới, sdf_backend=), crown_tibase (params.sdf_backend, soup distance cung backend), guide_body, crown_bottom (mac dinh auto). Moi: ivn/sdf_vtk.py.
BSR/OSS: BSR xDistanceMap ke thua vtkImplicitModeller (K17 §2): do PerVoxel 3.4 s/1M nut nhung SAI toi 1.87 mm, PerCell chinh xac nhung 67 s/1M nut -> khong dung. OSS: DenCT guideBuilder.ts = manifold Boolean (khong SDF); CrownBench utils.py:116 pysdf luoi 256^3 xap xi; implant-planner EDT voxel (dung y tuong EDT lam mat na); DentCraft contacts.rs:62-104 BVH+rayon (huong tiep theo, Rust). Khong tai dung ma: THIRD_PARTY.md khong doi.
Test: tests/test_sdf_backends.py (12: hop/cau/torus/tuong mong giai tich, dau=quay, mesh ho bi tu choi, mat na la sieu tap; phan VTK skip o .venv, chay 11 test do trong Slicer = pass). Full `pytest -q -n auto --dist loadfile tests slicer/ImplantVN/tests`: 3110 passed, 36 skipped; check_portability 0 vi pham.
Con mo: (1) mesh IOS dong scan1 tai s=0.3 bi tu choi boi so quay (min -1, max 2: manh va chong lan) -> A10-06/A11-07 can lam sach vá truoc khi dung SDF co dau tren ham that; (2) IPD ~25-100 us CPU/nut la nut that con lai; BVH native se nhanh hon nua; (3) vtk_full lam tron luoi nho theo nguong 400k do bang 2 ca (co the tinh chinh).
