# A11-18 DONE (PARTIAL) - tang toc VTK xong va do that; guide.stl that CHUA xuat (cong an toan chan, fail-closed)
ESTIMATED / RESEARCH ONLY, du lieu that chi doc (Slicer, Mac, 12/12/2026). Chi tiet: docs/knowledge/K26.md.
| Ca/luoi | kiem huong lap numpy->VTK | tu cat (query) numpy->VTK |
|---|---|---|
| ham duoi crop 157k | 3,72->0,50 s | 2,78->0,75 s |
| ham tren crop 128k | 12,87->0,62 s | 2,06->0,55 s |
| ham tren khong crop 350k | 35,62->1,27 s | 5,44->1,19 s |
Ket qua trung numpy (ti le undercut 1e-9, so cat 1022/16/52). Tu cat toan luoi: numpy nhanh hon VTK -> auto chi dung VTK khi query <=25%. Metadata co insertion.backend.
Moi: guide_pipeline (occlusal_axis, find_arch_site, research_crop, footprint_with_levels, research_sleeve_input), bench scripts/bench_a11_18_real_guide.py, tests/test_guide_pipeline_real.py.
Ham tren: qua cong huong lap, vuong cong "than mong" (0,015 mm, guide_body) o tuong lang tru. Ham duoi: ios_close crop-cap tu cat 1000+ cap (moi do sau). Ca hai ngoai pham vi file.
Coverage BSR: 0x140b107d0 va CAD!0x18027fca0 -> "da phan tich" (A11-18); 14 ham dossier R-02-03 -> "da khao sat".
Con mo: sua nap crop ios_close + cach do do day; chua dung bsr_vns; footprint do bac si ve.
