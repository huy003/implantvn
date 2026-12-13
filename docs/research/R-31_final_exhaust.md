# R-31 · Đối chiếu phần cuối manifest Blue

Nghiên cứu tĩnh ngày 13/12/2026 trên nhánh `team/R-31`. Dòng tính từ 1 trong `x/kb/exhaust/shards/R-31_final_exhaust.jsonl`. Địa chỉ là VA, offset trường viết hex. BP là BlueSkyPlan.exe, CAD là BSP_CAD.dll. Số mục đã ghi, SHA-256 và vị trí tiếp tục ở [bảng kiểm](R-31_new_gaps.json). Mức đọc của manifest không phải mức parity của sản phẩm.

## Những mục chưa có nhãn L (1–17)

- CAD 1–3. `1800fd710` kiểm đối tượng +8, chuyển float từ `180187ca0` thành double, gọi CutInsideSplineLoop `1801a4f90` với tham số bổ sung **0,5f** (PE `180e23030`). Hai lượt `1801e11b0` cập nhật +20 rồi +18. Chưa xác định đơn vị của tham số từ wrapper. GetNightGuards `18003d7b0` và SetNightGuards `18003e3a0` trả 0 khi thiếu singleton `181283fe0`. Nếu có thì chuyển tới `180173740` và `1801787c0`. Không suy ra thuật toán dựng máng từ hai export này.
- BP 4–7. CReportModel `1405536d0/1405537b0` có hàng 96 byte với bốn chuỗi Name, Value, Norm, Extent. CSGReportTableBase `1407b3350` dựng HTML từ model, thêm nowrap và căn ô. CSGReportTableModelBase `1407beb90` dọn +18 trước hủy bảng Qt. CSurgicalGuideReport `1400631e0` chuyển phần gọi riêng sang `1407d1420`, slot 11 `1407d13c0` thêm QString rỗng cho `1407d0ce0`. Tách lớp định dạng với header khoan ở dòng 21.
- BP 8. Slot 2 của ImplantPositionObjectiveFunction `14144ece0` chuyển cờ cuối 0 cho `14144e590`. Slot 3 `14144e280` trả mẫu bit của double **0,001** tại `14279f208`. Chưa xác định vai trò của số này ở caller. Không đưa vào ngưỡng A01–A13.
- BP 9–13. Slot duy nhất của detector dây cung `140e5d850` là destructor. Hai ước lượng dung lượng khác nhau. `140c5e690` nhân số phần tử 16 byte với 416, `1409f7c70` cộng số lượng ở mỗi nút cây nhân 408. Bộ nạp mắc cài `14090b390` đọc cả quadrant và tooth_number. Bộ nạp nút `14099c940` dùng buttons/button. Cả hai xử lý envelope_file và bộ trùng.
- BP 14–17. `1409a3620` sao +50 sang snapshot +38, chưa thấy chiều ngược trong `1409a36d0`. `1409c4950/1409c4ca0` chuyển hai khối 0x2a0 và chuỗi +668 sau khi kiểm kiểu khi khôi phục. `1409cbbb0` ước kích thước có phần cố định 0x5e6. Handler `1403f82c0` chỉ gọi widget khi byte xử lý còn 0, rồi đặt 1. Phạm vi chỉnh nha.

## Đọc lại 11 mục L0 (18–28)

### Đường thần kinh và điểm đầu mút

Dòng 20 `140838c50` chỉ hiện lỗi không dò được thần kinh khi +871 bật và +8e7 bằng 0. Dòng 26 `1408a6f00` cho bỏ bước qua mã trả 0x4000 sau khi các nhánh kiểm trước đó không đạt. Dòng 27 `1400c8150` là stub trả 1 ở cả slot 6 và 7 của CNerveData. Không dùng kết quả UI hay stub làm bằng chứng đường hợp lệ.

**Gap R31-01.** Dòng 24–25, slot 13 `140aa3550` và 12 `140aa34c0`. Kiểm lệnh so sánh AVX và chọn theo mask trong PE cùng ba double tại `14279f198/640/610`. Với t hữu hạn, t ≤ 0 đổi thành 0,0001 và t ≥ 1 thành 0,9999. Toàn bộ khoảng mở (0,1) được giữ nguyên, kể cả 0,00005. Slot 13 tính đạo hàm bằng `140aa4300` rồi `1404dcf50` chỉ chuẩn hóa khi độ dài dương. Slot 12 gọi `140730e80` lấy điểm. Một đường khác, `140aa2fc0`, gọi thẳng `140730e80` từ 0 và cộng dồn 1/(N−1). Hàm trong chặn ở 0 và 1. Vì vậy mô tả kẹp chung trong `x/kb/findings/R_C_seg_bone_L3.md:61` cần phân biệt theo caller.

`ivn/canal.py:238–258` dùng np.clip cho tất cả mẫu ở chế độ đối chiếu. Với m đoạn và 64 bước mỗi đoạn, mẫu nội đầu tiên lọt dưới 0,0001 từ **m = 157**. Probe dùng điểm (i,0,0) mm, bán kính 1, ghost phản xạ theo chỉ số, u = m·t ở đoạn đầu. Đáp án x = 2u²−u³, đoạn cuối đối xứng, giữa tuyến tính. So sánh với kết quả gọi trực tiếp CanalPath.bsr_reproduction(...).bsr_sampled_points(). Cột cuối mô phỏng slot 12 bằng công thức, không thực thi PE.

| m | Sai số lớn nhất so với đa thức dùng clip (mm) | Chênh lớn nhất so với slot 12 (mm) |
|---:|---:|---:|
| 3 | 4,45e−16 | 4,45e−16 |
| 156 | 4,27e−14 | 4,27e−14 |
| 157 | 5,69e−14 | 4,644e−6 |
| 200 | 5,69e−14 | 3,07534e−4 |

`Dental-CBCT-Viewer/src/core/archCurve.ts:23–40` lặp điểm điều khiển biên và thêm đúng điểm cuối, mặc định 50 bước. Đây là đường cung răng 2D. Đề nghị tách phép đối chiếu từng slot và lấy mẫu hàng loạt trước khi thay mô tả hoặc mã đối chiếu. Giữ nguyên đường chính và G1–G3.

### Dữ liệu, mô hình và báo cáo

- 18 `140852850` phân loại mã +24 vào ba vector răng, implant, implant trong scene theo +20 bằng 0, 1, 2. Không thấy phép tính khoảng cách ở bước này. 19 `140214cc0` sau khi dựng mặt, các mask 2, 4, 8 khi **không bật** cho phép giảm vùng nhỏ, làm mượt, giảm lưới theo thứ tự đó. Nhánh thứ nhất truyền (chênh hai địa chỉ dịch phải 2 bit) × **0,0005** vào `140aa1210` (PE `14279f1e8`). Có kiểm hủy sau lời gọi. Không suy ra mm³ từ hệ số này.
- 21 `1407c4190` có tám cột cho role 0 và hướng 1. Số implant/răng, mã implant, đường kính, chiều cao, loại khoan, mã ống kim loại, độ sâu và chiều dài mũi dài nhất. `ivn/report_data.py:311–334` có sáu cột gồm cả độ dư. Giữ việc bổ sung cột ở BSR-REPORT-DRILL, không tạo gap trùng. 23 `14075e430` phân biệt lỗi nâng ống do va chạm và lỗi chung, cả hai yêu cầu chỉnh tay. 96 `1407d4410` đọc guide_uid và guide_drill_kit, có cảnh báo dùng kit hiện tại khi thiếu. Chưa khẳng định kit nào được xuất. `Dental-CBCT-Viewer/src/core/guideBuilder.ts:181–204` tính bậc từ kích thước sleeve của từng implant. Không dùng cảnh báo hay bậc để thay định danh kit. Giữ kiểm ref của `ivn/catalog_select.py` và chặn drill_stop tại `ivn/guide_window.py:317`.
- 22 `1410a4680` đọc AnonymizePatientData mặc định false. Dòng 119 `140f99df0` có năm khóa ProjectInfo liên quan đến danh tính và điều trị. Chỉ đọc mã, không mở dữ liệu ca. 28 mang kind function nhưng ident là BlueSkyPlanApplication. Đã kiểm bằng class-dump và PE Launcher, vtable `1412584b8` bắt đầu ở `140085a80`, slot 11 gọi QApplication::notify. Giữ khóa gốc.

## 36 lớp L1 có tên (29–64) và các hàm FUN

- 29 IxNightGuardsEvent chỉ có destructor và purecall. 30–38 là adapter Qt, mô hình ba cột mắc cài, IPR tổng hay tích lũy theo +10 và lọc focus. 39 `140ebb9f0` xóa danh sách con trỏ của Clipper. 40–43 gồm đồng bộ chiều cao, nạp snapshot curve theo bước 16 byte và dọn hai loại curve. 44 `1403665e0` yêu cầu cả hai mask giao nhóm đối tác khác 0.
- 45–52 là hiển thị OSG. `140e38c70` cho ba min +FLT_MAX và ba max −FLT_MAX, tức hộp rỗng. 53–57 quản lý ma trận kéo và cờ giao diện. 58–63 làm mới cảnh và chọn màu đơn hoặc cặp theo +2e8..+2ea. Không áp dụng logic chọn mắc cài cho implant.
- 64 `140305bc0/1403056c0` lặp số vòng +d8, mỗi vòng hai lượt với hệ số +e4 trước +e0. `DentCraft/crates/dentcraft-mesh/src/smooth.rs:32–65` và `ivn/mesh_ops.py:565–610` đều truyền lambda rồi mu. Vẫn cần truy constructor trước khi gán tên và dấu cho trường BP. 66–73 và 75–83 là biến thể chuyển kiểu VTK HDF5, trong đó long double đích rộng 8 byte trên PE đã đọc.
- 84 `140b400c0` yêu cầu so sánh nghiêm ngặt với min và `1417b6c90` trước khi đổi cạnh. 86 `140944e40` dùng bậc mục tiêu 4 khi `1401568c0` báo halfedge thiếu hoặc không có mặt, còn lại 6. Gọi a,b,c,d là sai lệch bậc. Thử (a−1,b−1,c+1,d+1) và chỉ đổi nếu tổng bình phương giảm, tức a+b > c+d+2, đồng thời `1417b6c90` cho phép. Kiểm độc lập hai biểu thức trên [−4,4]⁴ có 2.100 giảm, 456 hòa và 4.005 tăng, khớp cả 6.561 bộ. Đếm 100 có log flip break. Tiêu chí cục bộ này chưa chứng minh cải thiện chất lượng lưới của ImplantVN.

### Gap R31-02 · Lọc điểm ứng viên trên đường quét

Dòng 158 BP `140d4e2d0`, lần ngược `140d4c110 ← 140d491f0 ← 1406ff110`. Hàm ngoài dùng CDentalCurve. Hàm trong lấy mẫu int16 theo trục có chênh chỉ số lớn hơn, số lượt bằng max(|Δx|,|Δy|), nội suy tọa độ phụ với phép ép int. Chỉ nhận điểm trong ảnh. Nếu |Δx| > |Δy|, cần giá trị **> 527** (0x20f). Nếu |Δx| ≤ |Δy|, kể cả hòa, cần **> 749** (0x2ed). Hai nhánh về cùng khối `140d4e95c`.

Với n mẫu qua lọc, n=0 thất bại. Tính m bằng trung bình cắt qua int rồi short, σ bằng căn trung bình bình phương lệch quanh m, ép float trước khi lấy căn. Loại nếu σ < 30, sau đó giữ v ≥ m + 0,1σ. PE `14279f918` là 30, `14279f388` là 0,1. Nếu còn mẫu thì lấy trung vị x và y riêng qua `140d50420`, số lượng chẵn dùng nửa tổng hai giá trị giữa (`14279f4e0`). Ghi qua `1402d9120` và trả 1. Chưa biết phép hiệu chuẩn trước khi quét, nên giữ các số này ở miền int16 của bộ đệm.

Probe trên dãy ứng viên sau khi đọc ảnh, tính lại theo công thức với float32. Hai mẫu 528 và 588 theo x cho m=558, σ=30, giữ mẫu thứ hai. Cùng dãy khi hai trục hòa không còn mẫu. Theo y, cặp 750 và 808 có σ=29 nên bị loại, thay 808 bằng 810 thì σ=30 và giữ 810. Dãy 750,750,810,810 cho trung vị chỉ số 2,5 tính từ 0. Các kết quả này chưa kiểm chứng độc lập bằng PE.

`Dental-CBCT-Viewer/src/core/archDetect.ts:47–97` lấy MIP trên slab nửa bề dày mặc định 6 mm, lấy tâm trung bình các pixel vượt 400 và trả null nếu ít hơn max(50,0,002 nx ny). `slicer/ImplantVN/ImplantVNLib/logic/pano_step.py:531–543` chuyển điểm điều khiển có sẵn sang LPS, `ivn/pano.py:1122–1149` kiểm FOV và khớp spline. Chưa có bước lọc này tại hai vị trí trên. Cần kiểm nguồn cường độ, hướng đường và ảnh xoay trước khi cân nhắc gợi ý điểm.

### Đối chiếu khác ở các hàm lớn

- 100 CAD `1807a7dc0` chặn kênh sau dịch và nhân trong [0,255] (PE `180e29ce0`). 177 CAD `1800edd10` dùng 360/N với giá trị ban đầu trong PE là N=16 (`180e2e318/1811612e8`). Chưa gán bước 22,5 cho cấu hình máng.
- 147 BP `140285aa0` kiểm description, image, hai số long/short, so default đúng bốn byte true trước sao tên. PE `141e195f0/14271b7ec` và `x/tools/output/BlueSkyPlan_Anatomy/snippets/texts/BlueSkyPlan4_handpieces.xml` xác nhận long và true. Saeshin ACL là mục mặc định trên XML, khác Custom. Đã ghi ở R-11, không tạo thêm preset.
- 152 BP `1409442c0` có chặn vòng collapse ở 100, kiểm hai chiều và cờ 0x10. 169 BP `140204b00` phân biệt rendering tắt và sai chế độ khi xuất mặt CT. 171 BP `1402bd060` có nhánh báo global fitting trả identity và gợi ý ghép bằng điểm khi p4 bật. `Slicer-FSP/Modules/RegisterModule/RegisterModule.py:516–541` dùng vtkLandmarkTransform rigid. `ivn/reg.py:2267–2284` không coi identity dự phòng là phép khớp mốc hợp lệ. Giữ kiểm chứng trên cặp mốc độc lập.

### Dòng 335 · Bước rút gọn cùng chuỗi R31-02

BP `1406ff110` gọi `140d4dcd0`. Khi 4 ≤ p3 ≤ N, xét đoạn [0,N−1]. Tách đoạn có điểm cao nhất, tối đa p3−2 lần. Dừng khi điểm tốt nhất ≤ DBL_MIN. Trả các điểm đầu đoạn và điểm cuối nguồn. `140d4e0a0` cho −1 nếu không có điểm trong. Với dây (dx,dy) có bình phương độ dài ≥ 0,1, điểm i có giá trị

    wᵢ |dx (yᵢ − ycuối) − dy (xᵢ − xcuối)| / sqrtf(float(dx² + dy²))

Chỉ thay cực đại khi tăng nghiêm ngặt. Ví dụ dây (0,0) đến (4,0), điểm (1,2) trọng số 1 và (2,1) trọng số 2 cùng đạt 2, nên giữ điểm thứ nhất trong lượt này. Tăng trọng số thứ hai lên 3 sẽ đổi điểm tách. Chưa gán quy tắc cho dây có bình phương độ dài dưới 0,1. Cần xác định nguồn trọng số và kiểm thứ tự các bước trước khi so với spline nhận sẵn điểm trong `ivn/pano.py`.

### Catalog, lưới và dữ liệu ảnh

- 278 BP `140df81a0` quét record bước 0x140 từ +4d0. Vòng ở +518 kiểm double +128 > DBL_MIN trước gọi `14027f2a0`. Chưa có căn cứ gán trường này cho chiều cao drill-stop. 373 `14008d4e0` đọc ShowHiddenImplants trong AddImplantDialog dưới dạng chuỗi rỗng mặc định, tách bằng dấu chấm phẩy. 403 `14097dfa0` so đúng độ dài GRS và Versah (PE `14276ed14`). Các phép lọc này không xác nhận kit tương thích.
- 334 BP `14096c550` bổ sung [hồ sơ R-02/R-03 §3.3](R-02_R-03_bsr_dossier.md#33-ống-sw-software-guide-tube-theo-implant-bsp0x1405e2b80). Khi +2b0 bật, trừ Δ = [+368] − [+1c0] khỏi +548. Cũng trừ khỏi +4d4 nếu +6d0 bật và +478 rỗng. **Nhánh khớp kit ở cây +290 ghi đè +548 bằng kit[+c0]**. Ghi +54c từ sleeve[+7c], +550 = +54c + 2 × record[+580], +554 = sleeve[+78] − sleeve[+84], xóa +558. Không áp dụng công thức cộng bù lip của caller khác cho nhánh này. `ivn/guide_pipeline.py:761,807` cộng hai lần wall vào đường kính seat. Chưa chứng minh seat có cùng nghĩa với +7c hay kit luôn được nạp lại. Giữ theo dõi trong đối chiếu catalog hiện có cùng guideBuilder.ts.
- 294 và 397 BP `140b0f690 → 140dfb8e0` truyền 1,01f × [+b0]. Dòng 356 `140df68b0` in Scale từ +b0. Trong nhánh scale đủ nhỏ, lấy n phần tử của `140dfaa30`, quét min/max giá trị đầu mỗi cặp float. Fork `141a3a250` dùng kích thước 2(max−min+2n)+4 và dịch 2−min+n. PE `14279f290/708/a98`. Giữ ở đơn vị bộ đệm. Dòng 301 `141456f60` quét ngược, hai kiểm tra độ dài sau nhân p3 dùng <15 và >4, có bước giảm 0,05 và mốc 0,1. Chưa gán ngữ nghĩa lâm sàng.
- 396 BP `1403e5c80` chỉ đăng ký ModEdgeLengthT khi p4 dương. Lưu cả float(p4) và bình phương của nó. 428 `14011a8f0` so đúng tên Quadric dài 7. 438 `140eb30f0` chia vectơ tổng theo chuẩn float mà đoạn chia chưa thấy chặn 0. Trước khi chuyển thuật toán phải kiểm đầu vào suy biến.
- 371 BP `14148da10` dùng từng tỉ số spacing nguồn/đích r, cần min(r) ≥ 0,001. Kích thước int64(nr), spacing đích, fork `14148d6a0` nhận 1/r. 410 `14148e070` dùng một hệ số chung với m là spacing lớn nhất. Khi d ≥ 0,001 và m ≤ d−0,01 (PE `14279f2a0`) lấy r=m/d, kiểm r ≥ 0,001, chia từng spacing cho r. Khi m>d−0,01 và d hợp lệ thì sao volume. Ví dụ m=0,5 và d=1 cho r=0,5, 101 mẫu thành 50, trục spacing 0,25 trở thành 0,5. Giữ nguyên chính sách nhập trong `ivn/geom/dicom_io.py:729–730` và phân biệt với bước đổi spacing cho mô hình của ALI_CBCT.
- 372 BP `140c7c750` bỏ −1500, histogram 65.536 ô đánh chỉ số s+32.768. Nhánh có dải quét từ 0x7a24 và 0xffff tới int(0,02n), bằng 0 nếu n<50. Ngoài biên tô đen hoặc trắng, bên trong lấy int(255(s−lo)/(hi−lo+0,001)). PE `14279f2d0/fa50/f208`. Đây là phép hiển thị. 414 `1410f7420` dùng cặp (0,min(0,đích−size)) theo trục 4,3,2 trong PadFuncOptions, chỉ cắt phần dư cuối tensor. 419 `141226d40` thử (5200,9229) trước (5200,9230) cho một nhóm mã, không suy rộng sang mọi DICOM.

### Dòng 439–516 · Hằng số đã đối chiếu trong PE

- 439 BP `1404c0d50` dựng hai kernel Gaussian từ σ dương. Độ dài cơ sở int(5σ)+1 nâng lên lẻ, điều chỉnh theo tỉ số spacing lớn nhất trên spacing trục rồi chỉnh lẻ. Trước chuẩn hóa từng dãy float, hệ số là exp(−i²/(2σ²s²))/(2πσ²), s từ +58 hoặc +60. PE `14279f3e8/fe30/fec0`. 488 `140c89070` bỏ cập nhật khi 16 double lệch tuyệt đối ≤ 1e−7. Đây là so thay đổi nội bộ, không thay kiểm rigid.
- 446 `140969c10` lấy sleeve[+7c] nếu tra thành công. Nếu +710 tắt và tra hụt thì max(+36c,+370)+1 hoặc max(+1c4,+1c8)+1 theo +2b0. Khi +710 bật, nhánh thiếu dùng +5f0+1. 516 `14096a090` trả kit[+c0] hoặc 9f khi +710 tắt, trả +688 hoặc −1f khi bật (PE `14279fb58/fdb0`). Không thay −1 bằng preset hợp lệ. Đây là hai getter khác nhau.
- 461 `14030b540` bổ sung [R-09](R-09_bsr_exhaustion_part2.md). Vòng đầu lấy thành phần cuối khối tích lũy qua `140313a20` nhân 0,06f. Mỗi lượt truyền h/1,5f vào `14030f3f0`, cập nhật và đo lại h. Dừng khi h < 1,2 × trung bình tập đối chứng lúc đầu hoặc đủ 5 lượt. PE `14279f080/f3c0/f688`. 470 `140ed0e20` lấy góc bằng atan2 của chuẩn tích có hướng và tích vô hướng, sau bước chuẩn hóa khi chuẩn dương.

### Gap R31-03 · Xác nhận hàm trên hoặc dưới khi hướng không khớp

Dòng 524 BP `140275540 → 14024b7d0 → 140269860`. Hàm đầu hỏi lại nếu chọn Maxilla với điểm <0,3 hoặc Mandible với điểm >0,7. Mặc định hủy (0x400000), chọn Yes giữ nguyên, No đổi nút rồi trả thành công. Chính sách này khác việc xác nhận tính hợp lệ của đường lắp.

1. `14095bf80` xét 32 record từ 0x4b1, cần +c khác −1 và +710 tắt. Lượt đầu yêu cầu thêm +6d8 khác 0 hoặc +6d3 bật, nếu không có mẫu mới bỏ điều kiện này. `140283440` biến đổi +Z theo ma trận +10, trừ tịnh tiến rồi chuẩn hóa. Điểm ban đầu bằng tỉ phần có z > 0,1. Chưa đồng nhất trục nội bộ này với CBCT_LPS.
2. Nếu có mẫu và (id = −1 hoặc điểm ngoài [0,3f,0,7f]) dùng ngay. Nếu không, id = −1 cho 0,5f. Với id khác −1, mã từ `140a8c0f0` bằng 2 cho 1, bằng 1 cho 0. Còn lại `1409eb110` chia mặt theo dấu tích vô hướng của vectơ thuộc tính +1d8 với trục từ ma trận +58. Trọng số `1409d03e0` là nửa chuẩn tích có hướng hai cạnh tam giác. Điểm là phần diện tích thuộc nhóm tích ≤ 0, tổng không dương cho 0,5.
3. PE `14279f0f8/f1d8/f160` là float 0,3/0,7/0,5, còn `14279f450/f578` là double 0,3/0,7. Với id −1, tỉ lệ 2/10 và 8/10 lần lượt gây hỏi lại cho Maxilla và Mandible. 3/10 thành 0,3000000119 và 7/10 thành 0,6999999881, đều không hỏi. Khi có id, hai giá trị biên này chuyển sang nhánh xét model.

`Dental-CBCT-Viewer/src/core/implantGeometry.ts:98–111` cho z hướng chóp = −cos(BL) cos(MD). `ivn/guide_pipeline.py:440–455` lấy pháp tuyến PCA và định dấu theo hàm đã khai báo. Dòng 313–321 kiểm undercut và dấu hướng lắp. Hai đoạn trên chưa đối chiếu độc lập hàm khai báo với phân bố trục implant. Cần thử ma trận đổi trục, ca hai hàm và trường hợp thiếu implant trước khi cân nhắc cảnh báo. Không tự đổi hàm hay hạ cổng kiểm.

**Có hai nhánh khác dùng dấu z.** Dòng 694 BP `14095f8e0` đếm 32 record có +c ≠ −1, tách theo z < 0 và z ≥ 0, đếm thêm nhóm có +6d8 hoặc +6d3. Không áp dụng mốc 0,1 của `14095bf80` cho phép đếm này. Dòng 872 `140956ba0` còn ghi +c = −1 và báo mask 0x7ff8 nếu z < 0. Hàm cùng cặp `140956d60` làm vậy nếu z ≥ 0. Caller `1408c21e0` lấy id qua `1408c4900`. Nếu id = −1 thì gọi cả hai, nếu mã `140a8c0f0` là 1 gọi hàm thứ nhất, 2 gọi hàm thứ hai. Chưa chứng minh đường này chạy sau hộp thoại. Không suy ra thao tác xóa dữ liệu trong dự án đã lưu.

### Ghi nhận từ dòng 527 đến 892

- 527–569 có nhiều hàm chỉ kiểm RTTI, lấy holder rồi báo lỗi nếu sai kiểu. 563 `14021fb20` xác nhận CSurfaceData cho caller dòng 19. 540 `1403c86c0` chuyển slider thành float chia 100 và chặn tín hiệu khi đồng bộ. 546 `1401fbfd0` đặt các spinbox +b8,+a8,+90,+20,+c8 lần lượt 28,08 / 20,08 / 0,7 / 1 / 150 (PE `14279f910/f8c0/f578/f640/fa10`). Chưa gán đơn vị. 637 `140e45520` hiển thị round(100x)/100. 645 `1403ce4f0` lấy DentalNotation mặc định US khi country = 0xf8, còn lại EU. BracketToothSpacerSize mặc định 0,2.
- 631 `140a90dc0` dựng CNerveData với 13 Matrixd và 13 Plane, gọi hàm cộng chiều dài đoạn `140a944f0` ở dòng 501. Không suy ra giới hạn số điểm. 683 `140dbf3a0` cho góc π/4 + i·2π/N với N từ +254 (PE `14279f588/f818`). 700 `140a28a70` dựng pháp tuyến theo (B−A)×(C−B) chia chuẩn. `14027f2f0` chỉ sao mẫu bit, chưa thấy chặn chuẩn 0. 839 `140408610` kiểm giao mặt phẳng n·x=d với hộp tâm c và nửa cạnh h bằng |n·c−d| ≤ Σ|nᵢ|hᵢ, gồm tiếp xúc. Với c=0, h=(1,2,3), n=(0,0,2), d=6 vừa chạm, d=6,001 tách. Không suy từ cổng hộp sang va chạm chính xác.
- 778 `140dfa620` sao khối 0x1b0 byte, riêng +100 đặt vtable SDrillStopInfo. Trường +128 chỉ được sao. 889 `140975e50` ghi đường kính +54c, nếu +558 tắt thì lấy lại từ `140976000(p1,0)`. So với `140976000(p1,1)` trước xét callback. Getter có nhánh đọc khóa -innerDiameter, sau đó có đường dùng sleeve[+7c] hoặc 4,95f. Tách khỏi getter dòng 446. Tiếp tục giữ chặn drill-stop.
- 798 `140e02240` đệm phản xạ không lặp biên, cột −i lấy i, cột W−1+i lấy W−1−i. Áp tương tự cho hàng. Với bề dày 2 và hàng [0,1,2,3], kết quả [2,1,0,1,2,3,2,1]. Chưa xác nhận cho đệm lớn hơn hoặc bằng chiều ảnh. 815 `140d5dd60` lấy nửa kích thước nhân spacing theo hai trục, tọa độ còn lại là 32 theo mode (PE `14279f928`). 822 `141227080` đọc mục 1 của (0020,9113), lấy (0020,0032) thành ba phần tử. Đây là nhánh DICOM của dòng 419.
- 881 `140df1a80` lưu +b0 = float(1/float(p3)), +b4=p4, +b8=−1. Cần +58 và ba kích thước dương. Khi +bc bật gọi `140df5a30` trong stage_repair với (2f,5f). 864 `1402e1e10` gọi `1402de760` với (5f,1f), nhánh CMaskedHollowOpeningRMOperator `140bc4f90` dùng min + (*p1)/scale. PE `14279f708/fae4/f278`. Khi dải trống vẫn có đường trả 1. Chưa đủ để dùng làm bằng chứng thành công hình học. Khác bước trừ khối theo bore và seat trong guideBuilder.ts và dựng SleeveInput trong guide_pipeline.py, chưa mở gap riêng.

## Đối chiếu bổ sung và tái kiểm

Nguồn OSS dưới `~/Desktop/implant/opensource`. Ba kho đã dẫn ở trên và mười kho dưới đây được đọc ở phạm vi các bước liên quan.

| Mã nguồn | Phạm vi kết luận |
|---|---|
| `Slicer-FSP/Modules/RegisterModule/RegisterModule.py:710–736`, `mouthtwin/scripts/build_reference_anatomy.py:42–60` | Slicer-FSP đo cạnh trung bình rồi tạo VTK. mouthtwin đệm hai voxel, marching cubes 0,5, giản lược rồi Taubin. Khác thứ tự của dòng 19. |
| `SlicerDentalSegmentator/DentalSegmentator/DentalSegmentatorLib/SegmentationWidget.py:495–501`, `SlicerAutomatedDentalTools/ALI_CBCT/ALI_CBCT.py:193–210` | Một bên làm tròn lên mm³ chia thể tích voxel, bên kia chỉnh histogram 0,01/0,99 trước xử lý đa độ phân giải. Không thay hệ số BP bằng ngưỡng của hai bước này. |
| `ToothSeg/toothseg/baselines/baselines/data/transforms.py:714–726`, `Dental-Segment/code/nnUNetTrainer_noMirror.py:20–29` | Chuẩn hóa biên nhãn đã lọc Gaussian và tắt mirror là bước chuẩn bị dữ liệu, không quyết định ngữ nghĩa mã ở dòng 18. |
| `dentistry-implant-planner/dentistry/plan_safety.py:45–70` | Có prior riêng cho canal. Không suy từ việc bỏ bước UI ra độ tin cậy hình học. |
| `CrownBench/evaluators.py:75–86`, `CrownFusion/create_omages_dataset.py:64–80` | Thiếu margin cho None, tham số hóa harmonic dùng lưới đã chuẩn hóa. Không lấy sai số bằng 0 hay giả định đơn vị mm ở dòng 1. |
| `DENTEX/HierarchialDet-InitialPhase-Docker/detectron2/structures/boxes.py:235–258`, `HierarchicalDet/detectron2/structures/boxes.py:235–258` | Hộp ảnh có biên phải và dưới nghiêm ngặt, tâm bằng trung bình hai góc. Phải loại hộp rỗng như dòng 47 trước khi diễn giải tâm. |

Nguồn BSR dưới `~/Desktop/blue`. Dùng cmd_fn_dump và cmd_class_dump của `x/kb/exhaust/inspect_db.py` với `x/tech/functions.sqlite?immutable=1`, tra chỉ mục theo module, tên tệp và địa chỉ chuẩn hóa. Đọc nhánh, biểu thức, hàm con và các slot liên quan. L2 ở hàm lớn mô tả phần đã truy. L3 giới hạn ở hành vi đã xác định, chưa phải kiểm chéo. Xem thêm `x/tools/output/BlueSkyPlan_Anatomy/snippets/texts/BlueSkyPlan4_wizard.xml` về liên kết implant/răng. Kiểm PE từ `01_Original_Archive-004.7z` với tiền tố SHA-256 BP 7427c8405226, CAD 0a36e0cd3bac, Launcher c61c98da57d6. Không chạy PE.

Để kiểm lại từ gốc worktree, dùng cùng thứ tự trường, UTF-8 và LF như R-28. Chỉ lấy phần đã ghi. next_line_index là chỉ số từ 0.

```python
from collections import Counter
from pathlib import Path
import hashlib, json, re

blue = Path.home() / "Desktop" / "blue"
stats = json.loads(Path("docs/research/R-31_new_gaps.json").read_text(encoding="utf-8"))["coverage"]
raw = (blue / stats["shard"]).read_bytes()
assert hashlib.sha256(raw).hexdigest() == stats["shard_sha256"]
manifest = json.loads((blue / "x/kb/coverage_manifest.json").read_text(encoding="utf-8"))
entries = {**manifest["classes"], **manifest["functions"]}
keys = [json.loads(line)["key"] for line in raw.splitlines()]
assert len(set(keys)) == len(keys) == 1756
n = stats["marked"]
assert n == stats["next_line_index"] == stats["read"]
assert {k for k, v in entries.items() if v.get("wp") == "R-31"} == set(keys[:n])
digest, levels = hashlib.sha256(), Counter()
for key in keys[:n]:
    e = entries[key]
    level = e["note"][:4]
    assert e["status"] == {"[L2]": "đã khảo sát", "[L3]": "đã phân tích"}[level]
    levels[level] += 1
    row = dict(key=key, wp=e["wp"], status=e["status"], note=e["note"])
    digest.update((json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n").encode())
assert (levels["[L2]"], levels["[L3]"]) == (stats["l2"], stats["l3"])
assert digest.hexdigest() == stats["notes_sha256"]
print(n, digest.hexdigest(), sum(bool(re.search(r"\[L[234]", e.get("note", ""))) for e in entries.values()))
```
