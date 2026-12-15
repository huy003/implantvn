VERDICT: FAIL

# AUDIT-V246 · Nhập, xuất và QC STL/PLY/OBJ trong Slicer

**Chưa nên merge V2-46.** Cả 287 kiểm thử liên quan và hai lượt chạy script của WP đều đạt. Tuy nhiên, phép kiểm khứ hồi chấp nhận STL có 11 cặp tự giao mới và một lần xuất bị chặn đã ghi đè tệp đích. Panel chưa có đường mở trong shell và có thể giữ nguồn của ca trước. Cần xử lý các lỗi P1 và kiểm lại độc lập.

## Phát hiện

### P0

Chưa ghi nhận thay đổi cổng G1–G3, tự duyệt hay truyền dữ liệu ra ngoài. Các lỗi đổi ca dưới đây được kiểm trên panel khởi tạo độc lập. Chúng chặn tích hợp UI.

### P1 · Cần sửa trước khi tích hợp

1. **Thiếu đường mở từ ImplantVN.** Trong cả HEAD và cây kết hợp, `git grep` dưới `slicer/` chỉ thấy `MeshIOPanel` và `MeshIOStep` trong hai tệp định nghĩa. [Script kiểm](../../scripts/slicer_mesh_io_formats_check.py#L228) tự tạo panel trên `shell.root_widget`, rồi hủy trước khi đổi ca. [Shell](../../slicer/ImplantVN/ImplantVNLib/ui/main_shell.py#L545) chưa quản lý panel trong `_before_case_change`, `scene_closing` hay `dispose_panels`. Không có bước bắt buộc mới cho chairside, nhưng người dùng cũng chưa vào được chức năng mới qua UI. Cần gắn vào công cụ tùy chọn và kiểm bằng thao tác mở từ shell.

2. **Ghi tệp của ca trước sau khi đổi hoặc đóng ca.** [Panel dòng 241–254](../../slicer/ImplantVN/ImplantVNLib/ui/mesh_io_panel.py#L241) ưu tiên node đã chọn, sau đó đến bundle và cuối cùng lấy `last_import`. `refresh()` chỉ thay danh sách bundle. Khi nhập lỗi, các dòng QC và nguồn cũ vẫn tồn tại. Probe không Qt nhập `A.obj`, nhập `B.obj` hỏng, gọi `session.close_case()`, `refresh()`, rồi xuất. Kết quả nguyên văn `headless A ok= True B blocked= True closed= True written= True source= A.obj`. Cần gắn nguồn với đúng ca, xóa lựa chọn, cache, bảng và đường dẫn khi đóng/đổi ca, khóa xuất khi nguồn đã mất hiệu lực.

3. **STL báo tương đương dù xuất hiện tự giao mới.** [So sánh dòng 235–332](../../slicer/ImplantVN/ImplantVNLib/logic/mesh_io_step.py#L235) bỏ qua số cặp tự giao và chuyển trạng thái `strict_cad_ok`. Dựng hai lập phương cạnh 20 mm, góc cực tiểu (50,0,0) và (70.000002,3,4). Làm tròn về float32 đưa mặt x=70.000002 về x=70, tạo phần chồng 17×16 mm². `export_mesh(strict=True)` trả `si=0->11 strict_cad_ok=True->False chi=4->4 eq=True diff=1.99999999495e-06 warn=1`. Cảnh báo có thật, song UI vẫn in “ĐẠT”. Ngoài ra, tịnh tiến giả cả khối ở x=100 thêm 1/1024 mm qua `compare_roundtrip` cho `wrong shift 0.0009765625 ULP 7.6293945e-06 eq True`. So trực tiếp các góc tam giác đọc lại với ảnh float32 của nguồn, tách bảo toàn mã hóa khỏi QC hình học và chặn khi chất lượng xấu đi. Với IOS thô, cần nêu rõ mức thay đổi.

4. **Xuất thất bại vẫn làm mất tệp cũ, có thể ghi ra ngoài thư mục đích.** [Dòng 613–665](../../slicer/ImplantVN/ImplantVNLib/logic/mesh_io_step.py#L613) ghi thẳng vào đích trước khi kiểm. Đổi góc khối thứ hai thành (70.000002,0,0), ghi vào tệp tạm chứa `previous`. Sau khi 4 cạnh trở thành non-manifold, hàm báo chặn nhưng `old_intact= False bytes= 1284`. [Kiểm đường dẫn](../../ivn/mesh_io.py#L132) đi theo symlink. Trong thư mục tạm cô lập, `alias.obj` trỏ tới tệp đánh dấu riêng cho kết quả `symlink target changed=True eq=True`. [compare_formats](../../slicer/ImplantVN/ImplantVNLib/logic/mesh_io_step.py#L752) nhận `stem="../outside"` cho `stem outside=3 eq=True`. Đây là hành vi cục bộ qua API, chưa chứng minh có đầu vào từ xa. Cần giới hạn stem thành tên đơn, kiểm đích, ghi và kiểm trong vùng tạm trước khi công bố như [guide_pipeline](../../ivn/guide_pipeline.py#L414).

5. **QC chặt chưa nhất quán với thông tin đã đo.** [inspect_mesh](../../slicer/ImplantVN/ImplantVNLib/logic/mesh_io_step.py#L498) chặn mặt suy biến và cạnh có trên hai mặt. Hai tứ diện chỉ chung một đỉnh cho `pinch si=0 nmV=1 nmE=0 chi=3 vol=2666.6666666666665 basic=True cad=False eq=True warn=0/0`. Panel hứa chặn non-manifold nhưng không hiển thị đỉnh thắt. Với hai tứ diện cắt nhau, PLY cho `cross si=3 nmV=0 nmE=0 chi=4 vol=2666.6666666666665 basic=True cad=False eq=True warn=1/0`. [Dòng 657–659](../../slicer/ImplantVN/ImplantVNLib/logic/mesh_io_step.py#L657) chép lại số tự giao nhưng làm mất cảnh báo trong kết quả hiển thị. Bảng vẫn hiện số cặp. Nên hiển thị riêng kết luận CAD, tình trạng chưa kiểm và lỗi đỉnh, giữ cảnh báo ở đầu ra, cho phép lưu thô có nhãn.

6. **Đa giác lõm bị cộng diện tích sai khi nhập OBJ và PLY.** Đường bao đơn theo thứ tự (0,0), (40,0), (40,40), (30,40), (30,10), (10,10), (10,40), (0,40) trên z=0. Diện tích 40²−20×30 = 1000 mm². Cả hai định dạng qua kiểm mặc định với `faces=6 expected=1000 area=1900.0 si=6 basic=True`. [Chia quạt từ đỉnh đầu](../../ivn/mesh_io.py#L198) có từ gốc `112f7aa`. WP mới đưa kết quả này lên UI. Cần chia tam giác đúng cho mặt lõm hoặc từ chối minh bạch khi chưa hỗ trợ.

### P2 · Cần làm rõ hành vi và cảnh báo

1. **Đơn vị, hướng và nhãn CAD.** [Tổng hợp QC](../../ivn/mesh_qc.py#L193) giữ số gốc, có cảnh báo khi sai miền đo. Với khối 20 mm biểu diễn theo mét hoặc nhân 1000, kết quả vẫn là `unit 0.001 0.02 WARNING_OUT_OF_ARCH_RANGE True 1 True` và `unit 1000.0 20000.0 WARNING_OUT_OF_ARCH_RANGE True 1 True` (hệ số, độ rộng, trạng thái, `strict_cad_ok`, số cảnh báo, tương đương). Đảo toàn bộ mặt vẫn cho `strict_cad_ok=True`. Chỉ số này phản ánh một phần hình học. Phải phân biệt đơn vị chưa xác nhận, hướng mặt và khả năng dùng CAD. Không tự nhân hệ số hoặc áp ngưỡng cung răng cho mọi mesh nhỏ.
2. **Tên tệp và đường dẫn có thể mang định danh.** [Dòng 568–574,729](../../slicer/ImplantVN/ImplantVNLib/logic/mesh_io_step.py#L568) và [panel dòng 297–308](../../slicer/ImplantVN/ImplantVNLib/ui/mesh_io_panel.py#L297) dùng tên tệp làm nguồn và tên node. Dấu thử tổng hợp cho `synthetic marker summary=True export=False` và `missing path echoed=True priorQC=True`. Tên xuất hiện trong `summary_dict()` và lỗi cục bộ, không tìm thấy trong nội dung PLY đã xuất. Chưa có bằng chứng gửi ra ngoài. Nên dùng tên sinh nội bộ và ẩn đường dẫn trong lỗi có thể sao chép.
3. **Hợp đồng nhập OBJ và đường dẫn.** [Dòng 642–665](../../ivn/mesh_io.py#L642) chặn chỉ số vị trí sai nhưng bỏ qua phạm vi texture/normal. `f 1/999/99 2/0/0 3/42/34 4/-99/0` vẫn cho 2 tam giác đúng vị trí. Cần nêu rõ chỉ hỗ trợ hình học. Trên macOS, chuỗi `str(PureWindowsPath(dest))` đưa vào `write_mesh` tạo tên có dấu gạch chéo ngược ngay trong thư mục hiện hành cho đủ ba đuôi (`target False literal_backslashes True`). Đường dẫn Unicode bản địa hoạt động. Chưa suy ra lỗi trên Windows thật.

## Phạm vi và tương thích

Kiểm chéo OpenAI Codex đối với V2-46 của Gemini 4 Neon Extra, ngày 16/12/2026 trên `team/AUDIT-V246`. Đối tượng kiểm là `4ce30890e850bb7e3f7e6a666e47aef4f4e048a6`, trước commit báo cáo.

- `git diff 112f7aa..HEAD` có 7 tệp, +2410/−45. Sửa `ivn/mesh_io.py` và `ivn/mesh_qc.py`. Thêm `logic/mesh_io_step.py`, `ui/mesh_io_panel.py` trong `slicer/ImplantVN/ImplantVNLib/`, `scripts/slicer_mesh_io_formats_check.py`, `tests/test_v2_46_mesh_io_formats_ui.py` và `outputs/agent_mailbox/to_claude/V2-46_DONE.md`. Không sửa G1–G3, `ivn/geom/`, `ivn/frames.py`, `ivn/review.py`, `config/` hay `tests/contracts/`. `git diff --check` sạch.
- `git merge-base main HEAD` là `112f7aa`. `git merge-tree --write-tree main HEAD` với `main=74129d47ceb3b11bd77d985e4eeda0695dc98d32` trả mã 0, cây `1806667d67b340e782f760f3cf7a18014b7da35c`. Hai diff từ gốc đến HEAD và từ main đến cây kết hợp có cùng `git patch-id --stable` là `789820c8678d088e1650aab7daacfe4e421ffd26`. Đã kiểm đường gọi `write_stl_binary` trong `guide_pipeline.py` của main. Các phép chạy dưới đây dùng HEAD của WP. Chưa chạy toàn bộ repo trên cây kết hợp.

## Bằng chứng chạy

`ivn.__file__` trong môi trường chung, PythonSlicer và Slicer trỏ tới `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V246/ivn/__init__.py`. Dùng `resource_guard.py --kind python --wait` cho pytest và `--kind slicer --wait` cho từng lượt PythonSlicer/Slicer, khóa tuần tự, `PYTHONPATH="$PWD"`, giới hạn một luồng theo yêu cầu. Hai runtime Slicer dùng `LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1` và `IMPLANTVN_DEMO_BUNDLE_DIR=/Users/dinhphuhuy/Desktop/implant/implantvn/outputs/demo_bundles`. Lượt pytest đầu dừng trước khi chạy do sandbox chặn `top` của guard. Đã chạy lại qua cùng guard có quyền đọc tải máy.

Lệnh kiểm hồi quy và đầu ra nguyên văn

```text
python3 /Users/dinhphuhuy/Desktop/implant/orchestrator-poc/ivn_team/resource_guard.py --kind python --wait -- env PYTHONPATH="$PWD" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 VTK_SMP_MAX_THREADS=1 ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=1 /Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/pytest -q -n 1 tests/test_v2_46_mesh_io_formats_ui.py tests/test_mesh_io.py tests/contracts/test_wp01b_mesh_qc.py tests/test_mesh_qc_extra.py tests/test_a1134_crown.py tests/test_mesh_ops.py tests/test_v2_01_mesh_distance_topology.py tests/test_audit_v201.py slicer/ImplantVN/tests/test_real_sample.py slicer/ImplantVN/tests/test_u1_u4_lifecycle.py slicer/ImplantVN/tests/test_v2_15_clinic_import.py slicer/ImplantVN/tests/test_v2_31_session_roundtrip.py slicer/ImplantVN/tests/test_v2_ux_chairside.py
187 passed in 9.28s
python3 /Users/dinhphuhuy/Desktop/implant/orchestrator-poc/ivn_team/resource_guard.py --kind python --wait -- env PYTHONPATH="$PWD" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 VTK_SMP_MAX_THREADS=1 ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=1 /Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/pytest -q -n 1 tests/test_guide_pipeline.py tests/test_guide.py tests/test_audit_v215.py tests/test_audit_a1134.py tests/test_a1131_dicom_crown.py tests/test_audit_a1131.py
100 passed in 13.66s
python scripts/check_portability.py ivn slicer scripts
OK: 0 portability violations found.
python scripts/check_windows_readiness.py "$PWD/ivn" "$PWD/slicer" "$PWD/scripts"
Windows readiness: 258 files, 0 findings (advisory)
python scripts/check_wp_gate.py --repo "$PWD" --wp V2-46 --base 112f7aa
OK: WP V2-46 passed anti-shortcut & anti-overfit gate.
```

### Hai ca mẫu tại chỗ

Chạy `scripts/slicer_mesh_io_formats_check.py` bằng PythonSlicer và Slicer 5.8.1 với `--no-splash --no-main-window --disable-settings --exit-after-startup --additional-module-paths "$PWD/slicer/ImplantVN"`. Các đoạn đầu ra sau bỏ tên tệp gốc. Đơn vị diện tích là mm².

```text
PythonSlicer real_lower
raw_deg=4 si=26 STL(V=234445,F=466789,chi=-5,area=3114.185,si=22) PLY(V=234459,F=466789,chi=-5,exact=True) OBJ(V=234459,F=466789,chi=-5,exact=True) closed(chi=2,vol=24000.000,si=0) ReviewGraph=UNCHANGED
PythonSlicer real_upper
raw_deg=0 si=118 STL(V=174239,F=347801,chi=-23,area=4337.382,si=118) PLY(V=174239,F=347801,chi=-23,exact=True) OBJ(V=174239,F=347801,chi=-23,exact=True) closed(chi=2,vol=24000.000,si=0) ReviewGraph=UNCHANGED
Slicer5.8 real_lower
raw_deg=4 si=26 STL(V=234445,F=466789,chi=-5,area=3114.185,si=22) PLY(V=234459,F=466789,chi=-5,float64_exact=True) OBJ(V=234459,F=466789,chi=-5,float64_exact=True) closed_tf(chi=2,vol=24000.000,si=0) ReviewGraph=UNCHANGED
Slicer5.8 real_upper
raw_deg=0 si=118 STL(V=174239,F=347801,chi=-23,area=4337.382,si=118) PLY(V=174239,F=347801,chi=-23,float64_exact=True) OBJ(V=174239,F=347801,chi=-23,float64_exact=True) closed_tf(chi=2,vol=24000.000,si=0) ReviewGraph=UNCHANGED
```

`real_lower` bị chặn khi xuất ở chế độ mặc định, sau đó chạy ở chế độ lưu IOS thô. `real_upper` qua chế độ mặc định dù còn 118 cặp tự giao. `si` là số cặp do thuật toán báo. Script chỉ bật quét tự giao cho lần kiểm nguồn và xuất STL của IOS, tắt khi xuất PLY/OBJ và khi nhập lại cả ba (`scripts/slicer_mesh_io_formats_check.py:139–147,258–268`). Các giá trị `exact=True` và `float64_exact=True` kiểm mảng tọa độ và mặt. Chữ `vol=24000.000` được in cố định cho hộp giải tích 40×30×20 mm đặt tại tâm IOS, với kiểm tra sai số tuyệt đối dưới 0,25 mm³. Đây không phải thể tích đo của hai hàm.

### Kiểm vòng đời Qt/MRML độc lập

Đang chờ lượt kiểm giữ một panel qua hai ca.

### GENERALIZATION · Probe độc lập ngoài pytest

Dùng tệp tạm, thuật toán hiện có và mốc giải tích. Mỗi trường hợp lỗi qua `MeshIOStep` mặc định. Không sửa test của WP.

| Trường hợp | Kỳ vọng | Quan sát |
|---|---|---|
| Tam giác vuông cạnh 20 mm | A=200 mm² | Đủ 6 bản đúng gồm STL ASCII, binary có đầu `solid`, PLY ASCII, little-endian, big-endian và OBJ. `files valid=6 rejected=49` |
| Tệp âm tính | Phải chặn | 6 rỗng/rác, 24 biến thể NaN/+Inf/−Inf/đỉnh trùng, 6 cắt cụt, 12 chỉ số mặt vượt biên OBJ/PLY và 1 STL thừa byte đều bị chặn |
| OBJ tứ giác dùng `-4/1/1 … -1/4/1` | 2 mặt, 400 mm² | `OBJ valid faces [[0, 1, 2], [0, 2, 3]] area 400.0` |
| Lập phương 20 mm, 12 pose SE(3), seed 246, tịnh tiến từng trục trong [−90,90] mm, tên đường dẫn tiếng Việt | χ=2, A=2400 mm², V=8000 mm³. PLY/OBJ giữ float64, STL bằng góc tam giác ép float32 | `poses n=36 SE3=0 STL=3.75549127796e-06 PLY=0 OBJ=0 dA=0.000296919107768 dV=0.00159520615398` |
| Mặt vuông hở, hai tam giác | χ=1, không có V | `open si=0 nmV=0 nmE=0 chi=1 vol=None basic=True cad=False eq=True warn=0/0` |
| Tắt tự giao trên khối kín | Không được báo 0 | `noSI si=None nmV=0 nmE=0 chi=2 vol=8000.0 basic=True cad=False eq=True warn=0/0` |
| Đảo riêng một mặt, cạnh trên hai mặt | Sai hướng hoặc bị chặn | Đảo một mặt cho `vol=None` và `cad=False`. Thêm tam giác (0,1,6) bị chặn với 2 cạnh non-manifold |
| Đảo toàn bộ hướng mặt | V có dấu = −8000 mm³ | `invert si=0 nmV=0 nmE=0 chi=2 vol=-8000.0 basic=True cad=True eq=True warn=0/0` |

SE3 là sai khác lớn nhất giữa biến đổi trực tiếp LPS và đi qua RAS bằng `ivn.frames`. Ba cột định dạng là sai khác tọa độ lớn nhất theo từng trục so với nguồn (mm). dA, dV là sai số tuyệt đối lớn nhất so với đáp án giải tích (mm², mm³). Không có sai khác khi đối chiếu STL với góc tam giác đã ép float32 trong 12 pose.

## Đối chiếu trực tiếp

- **BSR_READ** — Trong `/Users/dinhphuhuy/Desktop/blue`, `x/kb/K9_prosthetic_mesh_dossier.md` §E6 và ma trận `/Users/dinhphuhuy/Desktop/implant/parity_audit/ALGORITHM_TRANSFER_MATRIX.csv` D08 mô tả kiểm cạnh. Truy vấn chỉ đọc `x/tech/functions.sqlite` xác nhận `BSP_CAD.dll_0A36E0CD3BAC` ImportSTL `0x18003dbd0` gọi `0x180174510`, ExportSTL `0x18003b490` gọi `0x180171850` và QC `0x1805283f0`. `BlueSkyPlan.exe_7427C8405226` có cả ba đuôi tại `0x1403266e0`, OBJ/PLY tại `0x140328990`, tín hiệu CThreadedModelLoad tại `0x140327d90`, lọc STL trong CExportDataDialog tại `0x14020a5e0`. Các dấu vết đó chưa chứng minh BSR xuất cả ba định dạng hay kiểm lại hình học sau ghi.
- Đã đọc `x/tools/output/inventory/binaries.csv`, `x/tools/output/BlueSkyPlan_Anatomy/snippets/texts/BlueSkyPlan4_ChangeLog.txt:860` về lỗi ghi STL với ký tự không hỗ trợ, `BlueSkyPlan4_wizard.xml:185,209,215` cùng thư mục và đọc trực tiếp `01_Original_Archive-004.7z → BlueSkyPlan/BlueSkyPlan4/wizard.xml`. Wizard có bước mở STL. Các tệp này không đặt dung sai xác minh tọa độ hay cho phép bỏ qua tự giao.
- **OSS_READ** — Quét 13 repo dưới `/Users/dinhphuhuy/Desktop/implant/opensource/`. Đọc `DentCraft/crates/dentcraft-io/src/{stl,ply,obj}.rs` và `dentcraft-mesh/src/topology.rs` về STL nhị phân/ASCII, PLY hai endian, chỉ số âm, chia hình quạt và cạnh chung. Đối chiếu `SlicerAutomatedDentalTools/ADT/ADTLib/io/surface.py` về tệp rỗng, `Slicer-FSP/Modules/RegisterModule/RegisterModule.py:414` về chọn tệp và frame, `SlicerDentalSegmentator/DentalSegmentator/DentalSegmentatorLib/SegmentationWidget.py:560–605` về lựa chọn định dạng và hủy. Đọc thêm `dentistry-implant-planner/worker/meshes.py::write_stl` và `Dental-CBCT-Viewer/src/core/viewerExports.ts` về float32 và tọa độ thế giới.
- **BSR_VS_OSS** — Giữ chuyển đổi qua `ivn.frames`, QC tại đích và kiểm roundtrip. Phép chia quạt của DentCraft có cùng giới hạn đối với đa giác lõm. Bộ lọc theo đuôi của BSR và cách kiểm cạnh không chứng minh bảo toàn bề mặt. Không dùng ngưỡng lâm sàng mới hoặc tự đổi đơn vị.

Mức kiểm chứng kỹ thuật nội bộ trên macOS. Không có PHI thật, ảnh hay tài sản gốc trong báo cáo. Chưa kiểm trên Windows hoặc máy trạm phòng khám, chưa nghiệm thu lâm sàng.
