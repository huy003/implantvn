# A11-10 DONE (vong 2) - mandible guide-ready qua crop_roi (A); maxilla OK; khong crop = fail-closed nhanh (nhanh team/A11-10, chua push)
Commit: `git log -1 team/A11-10`. ESTIMATED / RESEARCH ONLY. 2 scan that chi doc (khong luu ten/duong dan).
Code: `ivn/mesh_selfint.py` (phat hien tu cat numpy: luoi bam + Moller, query=mat moi), `ivn/ios_close.py` (nap cat tai `triangulate_polygon`, lam tron 2D day `_smooth_polygon`, `_build_base`, kiem tu cat fail closed; bao cao `n_self_intersections_added`, `base_smooth_iterations`; tham so `check_self_intersections` mac dinh True).
Chan doan mandible (mat vá nhỏ 49 f: 0 cat; tuong day: 186-190 cat voi scan; nap quat cu: 736/2013 tam giac dao chieu vi vanh hinh mong ngua lom): vanh day 2013 dinh, do nhan 16 mm theo truc, chieu len mat phang tu cat 5 cho, 30 cot dung (0,1-1,7 mm tren vanh) bi chinh scan che (vanh chay sat/duoi nep gap). Scan goc da co 12 cap cat (tam giac 0,001-0,05 mm2, xa vanh) - khong do viec dong.
| scan | truoc (A11-08/A11-07) | sau (A11-10) |
|---|---|---|
| maxilla (582k f, 5 loop, vá 6245 mm2 = 1,60 dien tich) | dong duoc | dong duoc, cat them 0, smooth 0; guide SDF s=0,3 OK (5,74M nut, vtk_band) |
| mandible (467k f, 6 loop, 1 vanh 2013 dinh) | SDF bi tu choi (quan min -1, max 2) | dong FAIL CLOSED: "khong dung duoc day khong tu cat" (cap con 0; tuong con ~190-230 cat) |
Giay (may tai 7-40, wall): maxilla close ~14-24 s (phan lon = kiem tu cat ~10 s), SDF 25,8 s; mandible fail-closed sau ~70 s (5 lan thu x kiem tu cat).
Da thu va KHONG dat 0 cho mandible: lam tron vanh 3-1000 lan; loe tuong 5-45 do; ha day duoi cho che (cap xuyen than: 118 cat); cat bo mat o vanh (khong hoi tu, 30 lan); tilt truc 0-75 do (con >=13 cot che); vanh phu ben ngoai doc be mat (hits 527->43 nhung khong ve 0). Ket luan: day phang + tuong chay doc truc khong dong duoc hinh nay; can day khong phang / dong theo bien dang (tuong theo be mat + mui tron) hoac Boolean VTK.
Tests: tests/test_ios_close.py them 6 (nap cat tai chu C, bao nap quat cu tu cat, thể tich giai tich, vanh nhan winding OK cho SDF, tuong bi che -> IOSCloseError, detector giai tich). Full suite + check_portability: xem ket qua cuoi tra loi.
OSS/BSR: BSR chi nhan "Holes Closing Tool"/"Clean and smooth boundary" (L1-L2, khong cong thuc). OSS: DentCraft/crates dentcraft-mesh/decimate.rs, dentcraft-anatomy/shape.rs co khai niem tu cat nhung khong co dong lo lon IOS; mouthtwin/SlicerAutomatedDentalTools/Dental-CBCT-Viewer khong co dong be mat; khong tai dung ma.
Con mo: (1) mandible can thuat toan dong khac (de xuat: Boolean/dai bien VTK hoac skirt theo be mat tu be mat + dai khong phang); (2) 12 cap cat nho cua scan goc nen duoc don (xoa mat nhỏ) truoc SDF; (3) toi uu kiem tu cat (~10 s) bang BVH native.

## Vong 2 (crop_roi, phuong an A) - commit xem `git log -1 team/A11-10`
`ios_close.CropROI(up_lps, depth_mm, points_lps?, buffer_mm=12)` + `close_open_scan(..., crop_roi=)` + `run_guide_pipeline(..., ios_crop=)` (mac dinh None = khong crop). Cat PHANG chinh xac (`clip_below_plane`) o `depth_mm` duoi diem cao nhat trong cua so ROI, bo phan chan (nep gap vanh), vong cat phang duoc dong bang NAP PHANG cat tai co lo (`_cap_planar_loops`, cau noi lo), nhan ESTIMATED, 0 cat them (kiem tu cat). Chua cat theo canh ben cua hop (chi chieu cao). Chan doan som: cot dung bi che => fail ngay (1,9 s thay ~70 s), thong bao goi y crop_roi; `_column_obstruction` giu va co test giai tich.
| mandible, up=-trục vanh (do tu hinh hoc vanh), SDF 0,3 mm, auto=vtk_band | cat 8,3 mm | cat 6,3 mm |
|---|---|---|
| mat con lai / loop cat dong | 144.620 f (cat 69,6% mat), 2 loop | 88.032 f (cat 81,6%), 3 loop |
| cat them / SDF (winding {0,1}, ham raise neu sai) | 0 / OK | 0 / OK |
| giay close / SDF (may tai 38-44) | 42 / 39 | 3,0-3,6 / 19,8 |
Maxilla khong doi (khong crop): close ok, cat them 0. Phuong an B (winding tong quat) khong can. Test moi 4 (nap phang co lo: ong rong thể tich giai tich, chom cau, cat bo day bi che, chan doan som). Full suite: ban chay truoc cua vong 1 het sach (khong F); vong 2 chi chay file lien quan (29 pass, 1 skip) vi Lead tu chay full.
Con mo: up_lps/depth_mm cho ca that phai lay tu guide_body/footprint (hien do tu hinh hoc vanh trong dung thu); cat canh ben hop; kiem tra tren guide day du (cua so/sleeve) tren mandible.
