# A11-20 DONE - "Xuat mang" tu pose bac si keo xuat guide.stl tren CA HAI ca that (ESTIMATED / RESEARCH ONLY, khong ngu y duyet)
Chi tiet + A/B: docs/knowledge/K28.md. Du lieu that chi doc, khong dua ten/duong dan vao repo. Cong an toan khong noi long.
| Ca | STL | kin/1 manh | tu cat | do day (cong >= 2,6) | giay |
|---|---|---|---|---|---|
| ham duoi | co | co | 0 | 2,603 mm | chuan bi 400, dung than 178, tong click ~760 |
| ham tren | co | co | 0 | 2,604 mm | chuan bi 89, dung than 216, tong click ~320 |
Goc ham duoi: truc nhai PCA lech 16,4 do so voi truc vanh ho cua luoi quet nen mat cat cham vanh -> nap tu cat. Dung chung 1 duong crop (ios_crop, quet do sau 4-10 mm x phap tuyen nhai/vanh ho, strict_cut + kiem vong don gian), huong lap = -up mat cat thang.
Goc ham tren: tuong lang tru cat xien -> nem dao. Mo hinh thai (EDT chinh xac, r = T/2-0,6*s = 1,36 mm) tren vo, mo lan hai tren truong cuoi (giu vung ong), bo bot/cum roi; cong do day KHONG doi (0,015 -> 2,604).
Loi phu da sua: footprint quanh hinh chieu platform (truc nghieng) thay vi diem truc o muc mo; nap crop cao hon mo quanh khe; STL float32 lam cap tam giac gan dong phang thanh "cat" gia (mesh_selfint); SI VTK 184 s -> NumPy 1,8 s khi nap la tam giac day.
UI: GuideExportPanel tu dung pose editor xem thu Buoc 7 (ca that, khong IOS thu cong). Test: tests/test_a1120_opening_crop.py (16), full suite xanh, check_portability sach.
Con mo: thoi gian ham duoi ~12 phut/lan (kiem tu cat NumPy tren ~70k mat nap; nen chay nen/giam mat nap); do day 2,60 la san cong (T-2*can) chu khong phai 3,0; footprint/pose chi mo phong keo tren khe tu tim; chua co bsr_vns; BSR chi ten toan tu (CHollowOpeningRMOperator, L1).
Anh: scratchpad a1120_shots (guide_on_arch_*, export_*) - khong nam trong repo.
