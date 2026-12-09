# K13R independent audit - VERDICT: PASS
Pham vi: ivn/reg_stability.py (459 dong doc het), tests, docs/knowledge/K13.md. reg.py/planner/adapter/sinus/tests/contracts KHONG doi (diff sach).
Probe (scratchpad k13_audit/probe.py, probe2.py; dap an biet truoc):
- Bat doi xung: stable, phan tan ~1e-15 mm/0 do. Cau: rotation+poi dispersion (xoay dư 9.5 do). Tron xoay (lathe): rot 7.5 do -> khong stable. Mat phang: trượt 0.94 mm + xoay 4.6 do -> khong stable.
- T* sai 3mm/10do tren mat bat doi xung: ngưỡng chat -> 4 ly do; ngưỡng long (5mm/15do) van bi 'competing_pose' (ICP keo ve tu the that, fitness cao hon) -> khong fail open. Sai 0.3mm/1do + ngưỡng 5/15: stable=True (dung ngưỡng caller; so lieu 0.307mm/1.0do van trong bao cao).
- Hai ban sao: IOS 1 ban/dich 30mm: nhieu 8->icp_run_failed; 15/25 -> translation/rotation/poi + competing. Hai ban sao cung IOS (12mm) nhieu<=6mm: stable (khong co run nao roi vao ban kia; da nen ghi o K13.md muc 7: phu thuoc bien nhieu & K).
- Xac dinh: cung seed -> run bit-wise bang nhau. K=1 chay duoc. Nhieu cuc lon (50mm/90do): icp_run_failed + no_successful_run -> khong stable.
Doc code: nhieu quanh tam IOS@T*, p_mat@T* dung thu tu; goc xoay trace da kep [-1,1]; NaN: _orthonormalize_se3 raise (fail-closed), fit/rms khong sinh NaN; POI rong -> raise; baseline_not_computable -> stable=False; moi run fail -> unstable.
Phat hien (khong chan):
 L1 (Low): run non-converged nhung n_in>=6 khong bi coi la fail/ly do; n_converged chi de bao cao. Fail-open hep neu ICP dung giua duong gan T*. De xuat: them ly do 'icp_not_converged' hoac ghi ro.
 L2 (Info): so sanh phan tan dung '>' (bang ngưỡng thi qua); competing dung '>=' (dung chieu an toan). Nen ghi vao docstring.
 L3 (Info): ngưỡng qua lon (1e9) -> stable tren cau: do caller dat, khong co mac dinh (dung thiet ke).
 L4 (Info): tu the canh tranh phu thuoc lay mau (da nêu o muc 7).
Trich dan (crossref): Besl&McKay 1992 10.1109/34.121791 OK; Rusinkiewicz&Levoy 2001 10.1109/IM.2001.924423 OK ("Efficient variants of the ICP algorithm"); Fischler&Bolles 1981 10.1145/358669.358692 OK; Chen&Medioni 1992 10.1016/0262-8856(92)90066-C OK. BSR chi mo ta bang loi, khong sao chep ma.
Test: test_reg_stability 15 pass; reg_extra+bite_extra+hardening 344 pass; check_portability 0 vi pham.
