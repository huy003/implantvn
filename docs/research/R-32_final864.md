# R-32 · 864 hàm cuối của EXHAUST-BLUE

Ngày 13/12/2026, nhánh `team/R-32`, nền `d7220d6`. **20.994/20.994 khóa đạt ít nhất L2 (100,00%)**, tăng từ 20.130. Còn 0 khóa dưới L2. Toàn manifest gồm 5.347 lớp và 15.647 hàm, trong đó 18.940 khóa L2 và 2.054 khóa L3 trở lên. Đây là mức đọc mã tĩnh. Hai khác biệt cần kiểm chéo ở dưới chưa được đưa vào sản phẩm.

| Binary | L2 mới | L3 mới | Tổng |
|---|---:|---:|---:|
| BlueSkyPlan.exe (BP) | 367 | 19 | 386 |
| BSP_CAD.dll (CAD) | 261 | 10 | 271 |
| Splint.exe | 60 | 0 | 60 |
| BSPWorker.exe | 56 | 0 | 56 |
| XNavExport.exe | 39 | 0 | 39 |
| NavidentExport.exe | 27 | 0 | 27 |
| MininavidentExport.exe | 25 | 0 | 25 |
| **R-32** | **835** | **29** | **864** |

## Cách đọc và phạm vi

Dòng tính từ 1 trong `x/kb/exhaust/shards/R-32_final864.jsonl` dưới `~/Desktop/blue`. Trước khi ghi, tập 864 khóa duy nhất bằng đúng tập L1. Đọc từng thân hàm qua `cmd_fn_dump` của `x/kb/exhaust/inspect_db.py` (lệnh `fn-dump`, 100.000 dòng tối đa), kết nối `x/tech/functions.sqlite?immutable=1`. Đối chiếu luồng điều khiển, lời gọi, kiểu và offset, dùng bản rút gọn biểu thức để so các thân tương đồng. Ghi chú viết riêng theo số dòng, đóng gói theo khóa gốc rồi ghi bằng `python3 -I coverage.py mark-batch` trong 18 lô 48 khóa. L2 ghi nhánh và hành vi quan sát được, kể cả các hàm chuyển tiếp hoặc trả ngay. L3 giới hạn ở công thức hoặc cấu trúc đã xác định.

Địa chỉ là VA, offset dạng hex. Kiểm PE trong `01_Original_Archive-004.7z` bằng cách ánh xạ VA qua ImageBase và bảng section. Tiền tố SHA-256 của BP, CAD và Worker lần lượt là `7427c8405226`, `0a36e0cd3bac`, `c0cf729c7b3a`. Không chạy PE. Đã đối chiếu thêm `x/tools/output/BlueSkyPlan_Anatomy/snippets/texts/BlueSkyPlan4_wizard.xml` về thao tác liên kết răng và các cửa sổ máng. Các thao tác đó chưa đủ để gán mọi đường vẽ tương tác cho một loại máng.

## Hai khác biệt cần kiểm chéo

### R32-01 · Biên cửa sổ mật độ

Dòng 11, BP `1409e05b0`, hàm khởi tạo CDensityWindow. Với đầu vào nguyên, đặt C bằng tâm kẹp vào [−1500, 7000]. Độ rộng lưu tại +3c là **min(max(W, 0), 2C + 3000, 14000 − 2C)**. Hàm `1409e0a60` dùng tâm ± phần nguyên của nửa độ rộng. Hệ quả là ở hai biên độ rộng có thể bằng 0. Dòng 160, `140ea0060`, thuộc đường khác, chuẩn hóa điểm ảnh short theo (clip(v,L,H)−L)/(H−L). Thân hàm này không kiểm H=L. Chưa có bằng chứng nối hai hàm trực tiếp.

| Tâm, rộng đầu vào | Tâm, rộng tính lại |
|---|---|
| −2000, 500 | −1500, 0 |
| 0, 4096 | 0, 3000 |
| 6999, 100 | 6999, 2 |
| 200, −5 | 200, 0 |

`Dental-CBCT-Viewer/src/core/planIO.ts:253` kẹp độc lập tâm và rộng khi nạp kế hoạch, rộng tối thiểu 1. Chưa thấy công thức kẹp liên kết trong mã ImplantVN. Đề nghị so sánh thao tác cửa sổ trong Slicer, gồm độ rộng lẻ và bằng 0. Giữ nguyên dữ liệu đo.

### R32-02 · Khép đường tương tác bằng khoảng cách bình phương

Dòng 223, BP `140a80150`. Chỉ xét đường chưa đóng với hơn hai bản ghi 36 byte. Hai caller `140aea040` và `140b18340` truyền double **2,25** tại PE `14279f728`. Với XYZ hữu hạn, tổng bình phương chênh lệch hai đầu tính bằng float phải **nhỏ hơn** 2,25. Khi đạt, đặt cờ +28, gọi `140a849f0` lùi cuối vùng lưu 36 byte, thay XYZ đầu bằng trung điểm (float 0,5 tại `14279f160`) rồi đánh dấu +8. Không suy ra đơn vị mm hay ngưỡng lâm sàng từ nhánh này.

Probe dùng đường (0,0), (0,2), (2,2), (x,0), z=0. Lấy hai số float32 sát 1,5 bằng nextafter. Cột BP là tính lại công thức. Cột ImplantVN gọi trực tiếp `ivn/guide_body.py:114–164` với trục (0,0,1) và khoảng w từ −1 đến 1.

| x | d² float32 | BP | FootprintSpec |
|---:|---:|---|---|
| 1,499999881 | 2,249999762 | gộp thành 3 điểm | giữ 4 điểm |
| 1,5 | 2,25 | giữ 4 điểm | giữ 4 điểm |
| 1,500000119 | 2,250000477 | giữ 4 điểm | giữ 4 điểm |

FootprintSpec nhận đa giác UV đã xác định, kiểm diện tích và tự cắt. `DentCraft/crates/dentcraft-design/src/margin.rs:176–216,271–288` chiếu lên mặt gần nhất và dựng vòng trên thành phần liên thông. Cần định danh công cụ của hai caller và kiểm thao tác kéo điểm cuối trước khi áp dụng cho đường biên máng. Không thêm dung sai cho kiểm đa giác.

## Các kết quả khác ảnh hưởng đến quyết định chuyển giao

**Đặt implant.** Dòng 436, BP `14144cba0`, PE xác nhận hai số nguyên tại +48/+4c là 600/1000. Mười hai double tại +50..a8 lần lượt là 30, 0, 85, 150, 85, 20, 20, 25, 1.3, 0.2, 1.5, 2.0, trùng `x/kb/findings/R_A_autoplacement_L3.md`. Phân biệt hai giai đoạn sau.

- `1414344c0` khởi tạo operator với 500/1200 tại +348/+34c. Trong `1414368c0`, sau khi tạo objective, `14144ee10` sao 12 trường từ khối bắt đầu +2e8 của operator, rồi `14144eef0` ghi cặp số nguyên hiện tại của operator vào +48/+4c.
- `14144e590` chuyển hai số nguyên qua `1414884f0` tới +90/+94 của đối tượng trong. Không coi 600/1000 là ngưỡng cuối hay suy ra mọi trọng số đều được sử dụng. `ivn/plan_refine.py:645–715` kiểm lại ứng viên theo độ dư. Giữ `config/presets/planning_vns_bsr_observed.json` và G1–G3. Dòng 171 BP `1400db610` đọc đồng thời hai cờ approved_plan và approved_guide mặc định false. Không chuyển quyền phê duyệt cho agent.

**Pixel DICOM.** Dòng 280, BP `140f028e0`, chỉ xét sửa khi `14121ff90` thất bại. Hàm kiểm này cho phép BitsStored bằng 0 nếu các điều kiện khác đạt. Khi vào nhánh sửa và BitsStored bằng 0, các giá trị BitsAllocated 0xff, 0xfff, 0xffff cho BitsStored 8, 12, 16. Nhánh 24/24/23 với một mẫu có thể chuyển thành ba mẫu 8/8/7. Không khẳng định mọi bộ tag này tự động được sửa. Probe dataset tổng hợp MONOCHROME2, một mẫu unsigned gọi `ivn/geom/dicom_io.py:493–515`. Bộ 16/12/11 đạt. Các bộ 16/0/0, 255/0/0, 4095/0/0, 65535/0/0, 24/24/23 đều bị từ chối. Giữ kiểm tra nghiêm ngặt của ImplantVN.

**Điểm gần nhất.** Dòng 425 CAD `1800d3040` cập nhật khi d² ≤ min nên lấy điểm cuối khi hòa. Tập rỗng trả −1 và căn của 1e299. Caller `1800d6290` bỏ chọn khi d lớn hơn `1812843c0` hoặc cờ +160 bật. Xref ghi tại `180001831` dẫn về `180001820` → `180187c50` đọc +20 của singleton `180187d10`. Giá trị khởi tạo từ PE `180e36270` là 0,1. Đây là thao tác chọn và đổi màu. Không chuyển số này thành biên an toàn. Với các đỉnh (−1,0,0), (1,0,0), (0,2,0) và truy vấn gốc, `ivn/margin_line.py:542–568` trả (đỉnh 0, khoảng cách mặt 0) rồi (đỉnh 1, 0) khi đổi hai chỉ số đầu của mặt. So với BP/CAD cần tách khoảng cách mặt và khoảng cách đỉnh. `Dental-CBCT-Viewer/src/core/registration.ts:241–270` dùng dấu < giữ điểm gặp trước khi hòa.

**Hình học và tọa độ.** Dòng 351–352 CAD `180cb1ea0` và BP `141447d00` dùng atan2(‖u×v‖,u·v) khi hai bình phương độ dài đều ≥ 2⁻⁵², nếu thiếu thì trả 0. Đã đọc helper `1800d0220`, `1401254a0` và PE `180e23f88`, `14279f010`. Không diễn giải vector suy biến là góc an toàn. Dòng 387/735 BP `14093e680`, `1408c7ab0` đọc ma trận theo cột. Đổi LPS/RAS vẫn qua `ivn.frames`. Dòng 121 BP `140a6d6d0` cộng độ dài 64 dây cung trên toàn miền [0,1], khác cách lấy 64 bước mỗi đoạn trong `ivn/canal.py:238–252`. Dòng 123 CAD `1801d9e50` cộng khoảng cách cặp liên tiếp và có cờ nối cuối với đầu.

| Probe tổng hợp | Đáp án | Đo trong Python của worktree |
|---|---|---|
| Tam giác vuông cạnh 3 và 4, xoay z 0 / 0,4 / 1,7 rad rồi tịnh tiến (3,5,7) | 6 mm² theo CAD `1801a5bc0`, PE `180e23030` | 6 / 6 / 5,999999999999999 mm² theo nửa chuẩn tích có hướng, `ivn.mesh_qc.check_mesh` báo 0 mặt suy biến cả ba |
| Ba ma trận trên, kiểm rigid rồi đổi LPS → RAS → LPS | Sai số 0 | max tuyệt đối 0 cả ba |
| STL nhị phân một mặt | 84 + 50 = 134 byte | 134 byte, trả 1. Đích là thư mục bị chặn bằng MeshIOError |

**Xuất STL.** Dòng 663 → 340 CAD `18003b490` → `180171850`. Không có singleton, ID ngoài khoảng hoặc cast xMeshLabel thất bại đều trả false. Sau `18017f260`, đường thành công gọi open, write và close rồi trả 1, không kiểm kết quả mở hay số byte ghi. `ivn/mesh_io.py:763–823` kiểm dữ liệu, ghi nhãn nghiên cứu và để lỗi I/O lan ra. `ivn/guide_pipeline.py:171–195` chỉ đổi tên thư mục sau khi ghi cả STL lẫn metadata. Giữ cách này. Dòng 235 và 365 là bộ đệm nội bộ kích thước 16+12n+32m và 8+12n byte. Không dùng chúng để tính kích thước STL.

**Phạm vi còn lại.** Các mục export trong shard gồm quản lý bộ nhớ, khởi động, nén và hàm hủy. Ví dụ XNav `1405b48e0` trộn CityHash64 với seed, Mini `140111640` hủy processor. Không suy ra quy ước trục navigation từ các mục đó. Dòng 378 BP `1410e59d0` ánh xạ chuỗi EU/US/FDI thành 0/1/2, chuỗi lạ trả 0. Dòng 658 CAD `180ca6060` chỉ hủy MarginLineDetectionOperator. Các giá trị 7 và 8 khi dọn vùng nhớ không chứng minh ngưỡng tìm margin.

## Đối chiếu mã nguồn trong 13 kho

Các đường dẫn dưới đây tính từ `~/Desktop/implant/opensource/`. Bảng phân biệt các bước có thể so trực tiếp với những bước dùng dữ liệu hoặc hệ tọa độ khác.

| Tệp và dòng | Kết quả đối chiếu |
|---|---|
| `Dental-CBCT-Viewer/src/core/planIO.ts:253`, `src/core/registration.ts:241–270` | Khoảng tâm [−10000, 40000], rộng [1, 70000] độc lập. Phép tìm gần nhất giữ kết quả đầu khi hòa. Cả hai quy tắc khác BSR. |
| `DentCraft/crates/dentcraft-design/src/margin.rs:176–216`, `crates/dentcraft-io/src/stl.rs:120–140`, `crates/dentcraft-anatomy/src/setup.rs:582–583` | Bám mặt gần nhất. Ghi STL little-endian dài 84+50n với pháp tuyến chuẩn hóa hoặc 0. Đường ghi tệp setup truyền lỗi ra ngoài, cùng nguyên tắc với ImplantVN. |
| `dentistry-implant-planner/dentistry/plan_safety.py:37,347–354` | Loại khi đường ống bị đứt quãng hơn 3 mm. Đây là kiểm tra tính liên tục của đầu vào trong kho này. Không dùng để diễn giải các số trong constructor đặt implant. |
| `Slicer-FSP/Modules/DentImplImaging/DentImplImaging.py:865–877` | SliceToRAS dùng w=1 cho gốc và w=0 cho trục. Cần kiểm riêng tịnh tiến khi đối chiếu cách đọc ma trận. |
| `SlicerAutomatedDentalTools/AREG_IOSCBCT/AREG_IOSCBCT.py:226–235,262,326–327` | MultiplyPoint dùng w=1, NumPy nhân hàng với ma trận chuyển vị, VTK sao bằng DeepCopy. Phân biệt cách lưu và cách nhân. |
| `SlicerDentalSegmentator/DentalSegmentator/DentalSegmentatorLib/SegmentationWidget.py:86–101` | STL được chọn sẵn, thanh giảm lưới đặt 0,9 với bước 0,01. Vẫn cần kiểm topology sau giảm lưới. |
| `CrownBench/evaluators.py:75–89` | Trả None khi thiếu hoặc không đọc được tệp margin. Giữ trạng thái thiếu dữ liệu tách biệt với khoảng cách 0. |
| `CrownFusion/create_omages_dataset.py:65–82` | Căn giữa Y, chia cho GLOBAL_AVERAGE_VERTEX_NORM rồi ánh xạ biên lên đường tròn đơn vị. Không suy ra dung sai mm cho R32-02. |
| `ToothSeg/toothseg/toothseg/test_set_prediction_and_eval/resize_test_set.py:29–46` | Đảo thứ tự spacing trước khi tính shape mới, lấy mẫu ảnh với is_seg=False. Kiểm thứ tự trục riêng với kiểm tag DICOM. |
| `Dental-Segment/code/nnUNetTrainer_noMirror.py:21–29` | Tắt các trục lật ở huấn luyện và suy luận. Thao tác này độc lập với phép chuyển vị ma trận khi nạp dữ liệu. |
| `mouthtwin/src/features/pipeline/model/restorations.ts:85,112,166` | Bỏ qua khi thiếu dữ liệu, dùng tỷ lệ ≥0,25 cho nhận diện implant. Không dùng tỷ lệ đó để kiểm ID khi xuất CAD. |
| `DENTEX/HierarchialDet-FinalPhase-Docker/hierarchialdet/head.py:346–367` | Hộp 2D dùng rộng x₂−x₁, tâm x₁+0,5 rộng. Kẹp biến đổi kích thước trước hàm mũ. |
| `HierarchicalDet/hierarchialdet/head.py:346–367` | Cùng cách giải mã hộp 2D. Không suy ra quy tắc chạm biên hộp 3D của dòng 61 từ hai bộ giải mã này. |

## Tái kiểm manifest và ghi chú

Chạy đoạn Python 3 sau từ gốc worktree, bật kiểm tra assert mặc định. SHA của shard tính trên byte gốc. SHA ghi chú theo thứ tự shard, mỗi bản ghi gồm bốn trường theo thứ tự key, wp, status, note, mã UTF-8, kết thúc bằng LF kể cả dòng cuối. Tệp `R-32_new_gaps.json` lưu cả 18 mã lô để khoanh vùng sai khác. Với các WP cũ, nhãn độ sâu có thể kèm phiên bản trước dấu ngoặc đóng.

```python
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re

blue = Path.home() / "Desktop" / "blue"
c = json.loads(Path("docs/research/R-32_new_gaps.json").read_bytes())["coverage"]
raw = (blue / c["shard"]).read_bytes()
assert sha256(raw).hexdigest() == c["shard_sha256"]
keys = [json.loads(line)["key"] for line in raw.splitlines()]
m = json.loads((blue / "x/kb/coverage_manifest.json").read_bytes())
assert m["classes"].keys().isdisjoint(m["functions"])
entries = {**m["classes"], **m["functions"]}
assert len(entries) == c["manifest_total"] == 20994
depth = Counter()
for key, entry in entries.items():
    match = re.match(r"^\[L([0-4])(?=[\] v-])", entry["note"])
    assert match, key
    depth[int(match[1])] += 1
below = depth[0] + depth[1]
assert below == c["manifest_below_l2"] == 0
assert depth[2] == c["manifest_l2"] == 18940
assert depth[3] + depth[4] == c["manifest_l3_plus"] == 2054
assert len(entries) - below == c["manifest_l2_plus"]
assert len(keys) == len(set(keys)) == c["marked"] == 864
assert set(keys) == {k for k, e in entries.items() if e.get("wp") == "R-32"}
assert len({entries[k]["note"] for k in keys}) == 864
statuses = {"[L2]": "đã khảo sát", "[L3]": "đã phân tích"}
rows, counts = [], {}
for key in keys:
    e = m["functions"][key]
    tag = e["note"][:4]
    assert e["status"] == statuses[tag], key
    module = key.split("!")[0].rsplit("_", 1)[0]
    group = counts.setdefault(module, dict(total=0, l2=0, l3=0))
    group["total"] += 1
    group[tag[1:3].lower()] += 1
    row = dict(key=key, wp=e["wp"], status=e["status"], note=e["note"])
    rows.append((json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n").encode())
assert counts == c["by_module"]
assert [sum(v[t] for v in counts.values()) for t in ("l2", "l3")] == [c["l2"], c["l3"]]
assert c["batches"] == [48] * 18
assert [sha256(b"".join(rows[i:i+48])).hexdigest()
        for i in range(0, len(rows), 48)] == c["batch_notes_sha256"]
assert sha256(b"".join(rows)).hexdigest() == c["notes_sha256"]
print(f"L2+ {len(entries)-below}/{len(entries)} ({100*(1-below/len(entries)):.2f}%), <L2 {below}")
print(f"R-32 {len(rows)} (L2 {c['l2']}, L3 {c['l3']}), 18/18 SHA-256 OK")
print("shard_sha256", c["shard_sha256"])
print("notes_sha256", c["notes_sha256"])
```

Kết quả chạy ngày 13/12/2026, không có sai khác khi so 864 bản ghi với dữ liệu đã gửi cho mark-batch.

```text
L2+ 20994/20994 (100.00%), <L2 0
R-32 864 (L2 835, L3 29), 18/18 SHA-256 OK
shard_sha256 d1c5e4bdf2fb3374afd58c69affb4b1d356999e42460913beb107e61804a97e5
notes_sha256 e995b837be582283378f5a328858f5f870529a09e14cea52b643b4bcec22278d
```

**Giới hạn kiểm chứng.** SHA-256 xác nhận tính toàn vẹn của bản ghi. Độ chính xác của diễn giải cần người khác kiểm chéo. Các thử nghiệm trên dùng dữ liệu tổng hợp trong Python, đối chiếu với công thức suy ra từ mã tĩnh. WP chỉ bổ sung hồ sơ nghiên cứu và tracker, giữ nguyên G1–G3. Chưa thử trên Windows, Slicer hay hai ca mẫu trong WP này. Chưa nghiệm thu lâm sàng.
