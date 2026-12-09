# K4R2 - re-audit (Sonnet) - VERDICT: PASS (2 ghi chu LOW)
Kiem: HEAD 832f591. pytest tests/test_multi_implant.py = 28 passed; check_portability OK. Probe rieng: .../scratchpad/k4_audit/probe1..12.py (khong sua code).
F1 DONG: quet bisection bien cham 400 cap (probe6): 0 raise (truoc: 18). Ca repro F1 het raise. GJK khong hoi tu -> can duoi, khong raise.
F2 DONG: khe 0.93 um nay tra 0.000934188 exact (oracle 0.000934196); bien overlap/khong overlap tai CONTACT_TOL_MM=1e-6 dung thiet ke.
F3 DONG: tru giong het depth 4.0, truc chong 0.5 ok, shift .3 -> 3.7, 0.0005 s; ngau nhien 37 cap chong: 0 None; max 0.55 s (EPA co gioi han).
F4 DONG: 1e308/1e-320 length|dia, toa do 1e200, axis 1e200 (nay chuan hoa dung (1,1,1)/sqrt3), bool/'1' trong vec3: tat ca raise; khong con fail-open.
Can duoi <= khoang cach that (oracle SLSQP rieng; probe11 ep _GJK_MAX_ITER=3/5/8/256 tren 120 cap/moi muc, 82-103 ca dung can): 0 lan can duoi > oracle; exact luon trong 1e-6. Probe1: 241 cap tach roi, max lech 7.5e-8, 0 sai. Doi a/b + bat bien xoay/tinh tien OK (probe2).
Ghi chu LOW: (a) khi dung can duoi ma chua chung minh tach roi, ket qua overlap=True/distance 0.0 du khoang that 0.15-1.2 mm (chi xay ra khi ep lap ~3 vong, mac dinh 256 khong gap); bao thu va co exactness='conservative_lower_bound', nhung co overlap=True hoi gay hieu lam - nen doc exactness truoc khi dien giai. (b) khe <1e-6 mm (vd 1e-7, 1e-8 trong probe2) bi bao distance 0 / overlap theo CONTACT_TOL: dung thiet ke da ghi.
