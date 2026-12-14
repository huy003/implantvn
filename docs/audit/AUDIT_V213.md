# AUDIT-V213: Thanh tra độc lập `team/V2-13` (`7ea7c2e`, gốc `3cc42b5`)

VERDICT: PASS

Đủ điều kiện merge `team/V2-13` lên `main`. Không phát hiện lỗi P0/P1/P2; ghi nhận 3 quan sát P3 không chặn merge.

## 1. Phạm vi và kiểm tra môi trường

- Worktree thanh tra: `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V213` (nhánh `team/AUDIT-V213`). Không sửa code sản phẩm (`ivn/`, `slicer/`, `config/`); chỉ thêm bộ probe [test_audit_v213.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V213/tests/test_audit_v213.py), báo cáo này và phiếu `outputs/agent_mailbox/to_claude/AUDIT-V213_DONE.md`.
- Kiểm `import ivn` (`ivn.__file__`) trỏ đúng worktree ở cả hai môi trường:
  - `.venv` (Python 3.14.6): `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V213/ivn/__init__.py`
  - `PythonSlicer` (3.9.10, UTF-8): `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V213/ivn/__init__.py`
- `git diff --stat main..team/V2-13` (5 file): `docs/research/BSR_OSS_EXHAUSTION_TRACKER.json`, `ivn/frames.py`, `ivn/nav_export.py`, `outputs/agent_mailbox/to_claude/V2-13_DONE.md`, `tests/test_v2_13_nav_export_proto.py`.
- `git merge-tree --write-tree main team/V2-13`: sạch (`3361a7ba64659e3821a13eaa56b1f76be9527676`, 0 xung đột).

## 2. Đối chiếu 3 tầng BSR và mã nguồn OSS

- **BSR (`/Users/dinhphuhuy/Desktop/blue`):**
  - Tầng KB/shard: `x/kb/exhaust/shards/R-11_hidden_FUN.jsonl`, `x/kb/exhaust/shards/R-13_Splint_Exports.jsonl`, `x/kb/findings/R_H_insertion_nav_L3.md`.
  - Tầng SQLite (`x/tech/functions.sqlite?immutable=1`):
    - `BlueSkyPlan.exe!1404d3ec0` (`FUN_1404d3ec0`, `CoordExportDialog`): đối chiếu `[FIDUCIALS]` / `[IMPLANTS]` / `Couldn't identify fiducials from given points.` / `osg::Matrixd::inverse` & `isNaN`.
    - `XNavExport.exe!140146790`, `140146db0` (`ImplantPB`): xác nhận tag `1` (`*param_2 = 8`, ZigZag `sint32`), tag `2` (`RowMajorMatrixPB`), tags `3–5` (`0x19`, `0x21`, `0x29` -> 8-byte `double` cho `length`, `apicalDiam`, `occlusalDiam`).
    - `XNavExport.exe!14015f760` (`PlanPB`): xác nhận repeated message tag `5` (`implants`) và tag `9` (`fiducialData`, có điều kiện `uVar6 & 0x10`).
    - `XNavExport.exe!140165340` (`RowMajorMatrixPB`): xác nhận `row`/`col` mã hóa `sint32` ZigZag (`*param_2 = 8`, `0x10`) và packed `double` (`0x1a`).
  - Tầng binary/archive: `x/tools/output/inventory/binaries.csv`, `x/tools/output/BlueSkyPlan_Anatomy/report.json`, `01_Original_Archive-004.7z`.
- **OSS (`/Users/dinhphuhuy/Desktop/implant/opensource/Dental-CBCT-Viewer/src/core/`):**
  - `fiducials.ts` (`matchConstellations`): khớp hoán vị khoảng cách cặp với ngưỡng trung bình `1.5 mm`. `ivn/nav_export.py` (`gpi_dumps`/`gpi_loads`) nghiêm ngặt hơn (yêu cầu khớp từng `id` tường minh và đối chiếu hai chiều thuận/nghịch trong `1e-9 mm`, không tự ghép hoán vị).
  - `planIO.ts` (`PLAN_VERSION`, `serializePlan`, `planFromObject`): đối chiếu kiểm version JSON và giới hạn tải file.

## 3. Kết quả probe phản ví dụ độc lập (`tests/test_audit_v213.py`)

| Nhóm kiểm | Nội dung phản ví dụ | Kết quả |
|---|---|---|
| `R11-COORD-EXPORT` (`nav_export.py`, `frames.py`) | Phản xạ `det=-1` (`diag(-1,1,1)`, hoán trục, Householder); scale `1±1e-7` & shear `1e-7`; hàng cuối `[0,0,0,1]` sai (`1e-12`, `1+1e-12`, `2`, `0`); `NaN`/`±Inf`/`bool`/JSON `1e999`; thẳng hàng xoay+tịnh tiến ở `1`, `1e8`, `1e12` (3 & 4 điểm) vs 3+1 không đồng tuyến; ranh giới lệch marker `1e-9 mm` (`nextafter` xuống `0` đạt vs `3.0+1e-9` & `nextafter` lên `+inf` chặn); tráo `gpi_mm` theo ID; thiếu marker (`0,1,2`), thiếu/rỗng/khoảng trắng/trùng ID; đa pose `SO(3)` 2 implant + nghịch đảo `np.linalg.solve` + khứ hồi `gpi_loads -> gpi_dumps` + tịnh tiến `1e16` làm mất chính xác bị chặn; tampering `implants`/`volume_sha256`; schema `ESTIMATED / RESEARCH ONLY / not_approved / calibration=None` & giữ chặn xuất thương mại (`XNavUndecodedError`, `TypeError` khi thiếu `image_position`) | 8/8 PASS |
| `R-13-02` (Protobuf descriptor & wire reader) | Đối chiếu oracle wire stdlib độc lập cho `ImplantPB` (23 trường `1..23`) & `PlanPB` (47 trường `1..49 \ {21,27}`); cắt ngẫu nhiên + biên 50 vị trí trên mỗi descriptor và toàn bộ các điểm cắt giữa trường trên payload; varint `10`/`11` byte tràn `uint64`, `sint32 >= 2^32`, `bool=2`, `tag=0`/`>=2^29`, `>1 MiB`; wire type giả `3,4,5,6,7` và sai wire type từng kiểu; trường lặp vắng mặt vs phát nhiều lần, thiếu `required` `12`, trùng trường không lặp, `default_value` tag `7` không tự điền; giữ chặn mặc định `RowMajorMatrixPB` (`R-13-01`) và kiểm ngược nhánh ép `uint 4` (`08 04 10 04` giải ZigZag thành `2 != 4`) | 5/5 PASS |
| An toàn & bất biến (`assert_rigid`, `ReviewGraph`, `G1–G3`) | `assert_rigid` chặn `det=-1`, scale, `NaN`, hàng cuối; `ReviewGraph` chặn `ai`/`agent-*` duyệt và lan truyền `superseded`; `safety_link` fail-closed khi thiếu `Constraint` hoặc `PairSafetyConfig` âm/rỗng | 2/2 PASS |

Lưu ý: `google.protobuf` không có sẵn trong `.venv` hay `PythonSlicer` tại máy này; `tests/test_audit_v213.py` kiểm chứng bằng bộ mã hóa/giải mã wire Protobuf viết độc lập theo chuẩn dây (và tự chạy thêm `google.protobuf.descriptor_pb2` nếu môi trường có cài). Toàn bộ dữ liệu kiểm thử là dữ liệu tổng hợp theo đúng phạm vi `V2-13`.

## 4. Quan sát P3 (không chặn merge)

- **P3-1 (`ivn/frames.py:inverse_rigid`):** `assert_rigid` mặc định dùng `tol=1e-6` (`atol = 1e-4`), nên gọi riêng `frames.inverse_rigid` không bắt sai lệch scale `1+1e-7`; trong `gpi_dumps`/`gpi_loads`, `_gpi_frame` kiểm tiếp bằng `_m33_check(..., NavTolerances().ortho)` (`1e-9`) nên vẫn chặn đúng.
- **P3-2 (`ivn/nav_export.py:inspect_xnav_payload`):** `doubles` giữ giá trị cuối cùng theo `tag` và chỉ nhận wire `1` (unpacked); đủ cho các trường `double` vô hướng của `ImplantPB`/`PlanPB`, nhưng nếu mở rộng sang `repeated double` sau này cần đổi sang danh sách / wire `2` packed.
- **P3-3 (`ivn/nav_export.py:_gpi_markers`):** Tráo cặp `(lps_mm, gpi_mm)` giữa hai ID bị chặn ngay; trường hợp đổi nhãn `id` đồng thời trên cả `lps_mm` và `gpi_mm` của hai bản ghi hoàn chỉnh không phân biệt được khi không có bảng chuẩn marker bên ngoài (đúng phạm vi hàm).

## 5. Tổng hợp thực thi

- `.venv` `pytest -q -n 1` (6 file: `test_nav_export`, `test_core`, `test_k24_crown_axis`, `test_audit_v205`, `test_v2_13_nav_export_proto`, `test_audit_v213`): **205 passed in 2.70s** (0 skipped, 0 failed).
- `PythonSlicer` 3.9.10 (`LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1`, shim pytest tạm ngoài repo) trên 3 file (`test_nav_export`, `test_v2_13_nav_export_proto`, `test_audit_v213`): **129 passed, 0 failed** (khớp 129/129 case của 3 file trên `.venv`).
- `scripts/check_portability.py` (mặc định và `tests/test_audit_v213.py`): **0 portability violations**.
- `scripts/check_wp_gate.py --wp AUDIT-V213 --base team/V2-13`: **OK**.
