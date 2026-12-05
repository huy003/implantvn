# I009 — Ghi chú nghiên cứu: 3D Slicer ≥5.8 Python API & DentalSegmentator

> **Work Package:** A2-01 (I009) · **Vai trò:** Nghiên cứu kỹ thuật chuẩn bị cho A2-02 (`ivn/seg_runner.py`), A9-01/A9-04 (vỏ extension `slicer/ImplantVN`).
> **Mức kiểm chứng:** `research/source-audit` (đọc trực tiếp mã nguồn `gaudot/SlicerDentalSegmentator@90e1ecc7af273710da290148c9c5ebb75e4b1e7d`, `KitwareMedical/SlicerNNUnet@45557d4a6688e9802ea3ba8abba46dce91a9e430`, và `Slicer/Slicer` tags `v5.8.0`, `v5.8.1`, `v5.10.0`).
> **Thời gian chạy trên máy trạm phòng khám:** **CHƯA XÁC MINH trên máy trạm** (chờ `workstation_report.json` / A10-04). Không có dữ liệu bệnh nhân trong tài liệu này.

---

## Mục lục

1. [Mẫu `ScriptedLoadableModule` tối thiểu (Slicer ≥5.8) & kiến trúc workflow nhiều bước](#1-mẫu-scriptedloadablemodule-tối-thiểu-slicer-58--kiến-trúc-workflow-nhiều-bước)
2. [Gọi `SlicerDentalSegmentator` bằng Python không qua GUI & chạy headless](#2-gọi-slicerdentalsegmentator-bằng-python-không-qua-gui--chạy-headless)
3. [Segment Editor qua Python API: tạo/sửa segment, logical operators, xuất labelmap/numpy](#3-segment-editor-qua-python-api-tạosửa-segment-logical-operators-xuất-labelmapnumpy)
4. [Đổi hệ tọa độ RAS ↔ LPS khi đọc/ghi MRML node (bắt buộc qua `ivn.frames`)](#4-đổi-hệ-tọa-độ-ras--lps-khi-đọcghi-mrml-node-bắt-buộc-qua-ivnframes)
5. [Khác biệt Windows x64 vs macOS ARM64 (Python/NumPy, CUDA/MPS, đường dẫn, subprocess)](#5-khác-biệt-windows-x64-vs-macos-arm64-pythonnumpy-cudamps-đường-dẫn-subprocess)
6. [Tổng hợp quyết định kỹ thuật cho A2-02 và A9-01/A9-04](#6-tổng-hợp-quyết-định-kỹ-thuật-cho-a2-02-và-a9-01a9-04)
7. [Danh mục nguồn trích dẫn đã xác minh](#7-danh-mục-nguồn-trích-dẫn-đã-xác-minh)

---

## 1. Mẫu `ScriptedLoadableModule` tối thiểu (Slicer ≥5.8) & kiến trúc workflow nhiều bước

### 1.1. Cấu trúc 4 lớp chuẩn & tách biệt Widget / Logic

Theo template chính thức của 3D Slicer (`Slicer/Slicer@v5.10.0:Utilities/Templates/Modules/Scripted/TemplateKey.py:25-340` và `Slicer/Slicer@v5.10.0:Base/Python/slicer/ScriptedLoadableModule.py:14-120`), một module Python gồm 4 lớp:

| Lớp | Kế thừa | Trách nhiệm |
|---|---|---|
| `<Name>` | `ScriptedLoadableModule` | Khai báo metadata (`title`, `categories`, `dependencies`, `contributors`, `helpText`), đăng ký icon & self-test. |
| `<Name>ParameterNode` | `@parameterNodeWrapper` | Lớp bọc có kiểu (`Annotated`, `WithinRange`, `Choice`) cho `vtkMRMLScriptedModuleNode` lưu trạng thái vào scene `.mrb`. |
| `<Name>Widget` | `ScriptedLoadableModuleWidget`, `VTKObservationMixin` | Chỉ dựng giao diện Qt/CTK, gắn signal/slot & MRML observer; **không chứa thuật toán tính toán**. |
| `<Name>Logic` | `ScriptedLoadableModuleLogic` | Điều phối MRML và gọi `ivn.*` — phải import và chạy được trong batch/headless không cần Widget (`TemplateKey.py:261-266`). |
| `<Name>Test` | `ScriptedLoadableModuleTest` | Self-test nội bộ trong Slicer (`runTest()`). |

> **Ràng buộc ImplantVN (`docs/ARCHITECTURE.md`):** `slicer/ImplantVN` chỉ là lớp vỏ UI + chuyển đổi MRML ↔ cấu trúc dữ liệu `ivn.*`, **không chứa logic hình học, quyết định hay ngưỡng lâm sàng**.

### 1.2. Mẫu `ScriptedLoadableModule` tối thiểu (Slicer ≥5.8)

```python
from __future__ import annotations
import vtk
import qt
import slicer
from slicer.i18n import tr as _, translate
from slicer.ScriptedLoadableModule import (
    ScriptedLoadableModule,
    ScriptedLoadableModuleWidget,
    ScriptedLoadableModuleLogic,
    ScriptedLoadableModuleTest,
)
from slicer.util import VTKObservationMixin
from slicer.parameterNodeWrapper import parameterNodeWrapper


class ImplantVN(ScriptedLoadableModule):
    def __init__(self, parent):
        ScriptedLoadableModule.__init__(self, parent)
        self.parent.title = _("ImplantVN")
        self.parent.categories = [translate("qSlicerAbstractCoreModule", "Dental")]
        self.parent.dependencies = []
        self.parent.contributors = ["ImplantVN Team"]
        self.parent.helpText = _("AI Implant Treatment Decision Support System (prototype nội bộ).")
        self.parent.acknowledgementText = _("Internal research prototype — not for clinical use.")


@parameterNodeWrapper
class ImplantVNParameterNode:
    cbctVolume: slicer.vtkMRMLScalarVolumeNode
    segmentationNode: slicer.vtkMRMLSegmentationNode
    currentStepIndex: int = 0
    caseId: str = ""


class ImplantVNWidget(ScriptedLoadableModuleWidget, VTKObservationMixin):
    def __init__(self, parent=None) -> None:
        ScriptedLoadableModuleWidget.__init__(self, parent)
        VTKObservationMixin.__init__(self)
        self.logic: ImplantVNLogic | None = None
        self._parameterNode: ImplantVNParameterNode | None = None
        self._parameterNodeGuiTag = None

    def setup(self) -> None:
        ScriptedLoadableModuleWidget.setup(self)
        self.logic = ImplantVNLogic()

        # Quan sát sự kiện đóng scene để giải phóng và tạo lại parameter node an toàn
        self.addObserver(slicer.mrmlScene, slicer.mrmlScene.StartCloseEvent, self.onSceneStartClose)
        self.addObserver(slicer.mrmlScene, slicer.mrmlScene.EndCloseEvent, self.onSceneEndClose)
        self.initializeParameterNode()

    def cleanup(self) -> None:
        self.removeObservers()

    def enter(self) -> None:
        self.initializeParameterNode()

    def exit(self) -> None:
        if self._parameterNode:
            self._parameterNode.disconnectGui(self._parameterNodeGuiTag)
            self._parameterNodeGuiTag = None
            self.removeObserver(self._parameterNode, vtk.vtkCommand.ModifiedEvent, self._onParamChanged)

    def onSceneStartClose(self, caller, event) -> None:
        self.setParameterNode(None)

    def onSceneEndClose(self, caller, event) -> None:
        if self.parent.isEntered:
            self.initializeParameterNode()

    def initializeParameterNode(self) -> None:
        self.setParameterNode(self.logic.getParameterNode())

    def setParameterNode(self, paramNode: ImplantVNParameterNode | None) -> None:
        if self._parameterNode:
            self._parameterNode.disconnectGui(self._parameterNodeGuiTag)
            self.removeObserver(self._parameterNode, vtk.vtkCommand.ModifiedEvent, self._onParamChanged)
        self._parameterNode = paramNode
        if self._parameterNode:
            self.addObserver(self._parameterNode, vtk.vtkCommand.ModifiedEvent, self._onParamChanged)
            self._onParamChanged()

    def _onParamChanged(self, caller=None, event=None) -> None:
        pass  # Cập nhật enable/disable theo từng bước workflow


class ImplantVNLogic(ScriptedLoadableModuleLogic):
    def getParameterNode(self) -> ImplantVNParameterNode:
        return ImplantVNParameterNode(super().getParameterNode())
```

Trích nguồn mẫu chính thức: `Slicer/Slicer@v5.10.0:Utilities/Templates/Modules/Scripted/TemplateKey.py:108-277`, `Slicer/Slicer@v5.10.0:Base/Python/slicer/util.py:2873-2900` (`VTKObservationMixin`).

### 1.3. Kiến trúc workflow nhiều bước & các lưu ý quan trọng từ thực tế

1. **Tổ chức UI nhiều bước (F01–F14):**
   - Dùng `qt.QTabWidget` hoặc `ctk.ctkCollapsibleButton` (xếp theo trình tự bước: Ingest → Segmentation → Registration → Crown/Implant → Decision/Options → Report) kết hợp `QStackedWidget` nếu cần wizard tuyến tính. Ví dụ cách dùng `ctk.ctkCollapsibleButton` trong `gaudot/SlicerDentalSegmentator@90e1ecc:DentalSegmentator/DentalSegmentatorLib/Utils.py:27-41`.
   - **Tách widget thành các lớp con (composition):** Giống `DentalSegmentator.py:32-43` chỉ tạo `SegmentationWidget()` và nhét vào `self.layout`, mỗi bước của ImplantVN nên là một `qt.QWidget` con độc lập, giao tiếp với `ImplantVNLogic` và `ImplantVNParameterNode` thay vì dồn toàn bộ vào một file hàng nghìn dòng.
   - **Lưu trạng thái bền vững:** Lưu tham chiếu node bằng `vtkMRMLScriptedModuleNode` (node references, không giữ string `GetName()` vì tên có thể trùng — `Slicer/Slicer@v5.10.0:Docs/developer_guide/script_repository/gui.md:110`), kết hợp ghi trạng thái hiệu chỉnh của bác sĩ (AI vs clinician-edited) để hiển thị rõ trên tab/header từng bước (`PROJECT_CONTEXT.md` §2).
2. **MRML Scene Observers:**
   - Luôn kế thừa `VTKObservationMixin` và gỡ sạch observer trong `cleanup()` (`TemplateKey.py:167-191`) để tránh crash/rò rỉ khi đóng scene hoặc reload module ở Developer Mode.
   - Bắt `slicer.mrmlScene.EndCloseEvent` để hủy tiến trình inference đang chạy nếu người dùng đóng scene giữa chừng — giống `gaudot/SlicerDentalSegmentator@90e1ecc:DentalSegmentator/DentalSegmentatorLib/SegmentationWidget.py:185-199` (và test `Testing/SegmentationWidgetTestCase.py:183-189`).
   - Khi quan sát `NodeAddedEvent`, dùng decorator `@vtk.calldata_type(vtk.VTK_OBJECT)` (`Slicer/Slicer@v5.10.0:Docs/developer_guide/script_repository/volumes.md:136-138`).
3. **Custom Signal trong PythonQt của Slicer:**
   - **Cảnh báo:** `qt.Signal` của PythonQt trong Slicer có thể gây crash ứng dụng; cả `SlicerDentalSegmentator` và `SlicerNNUnet` đều dùng lớp Python thuần `Signal` (`gaudot/SlicerDentalSegmentator@90e1ecc:DentalSegmentator/DentalSegmentatorLib/Signal.py:5-44`, tham chiếu `https://discourse.slicer.org/t/custom-signal-slots-with-pythonqt/3278/5`).
4. **Tiến trình dài, Progress & Cancellation:**
   - **Tác vụ đồng bộ ngắn (đo hình học / xuất file):** Dùng `with slicer.util.tryWithErrorDisplay("...", waitCursor=True):` (`Slicer/Slicer@v5.10.0:Base/Python/slicer/util.py:3368-3395`) và `slicer.util.createProgressDialog(...)` (`util.py:3202-3229`), kiểm tra `progressWindow.wasCanceled` cùng `slicer.app.processEvents()` (`Slicer/Slicer@v5.10.0:Docs/developer_guide/script_repository/volumes.md:102-128`).
   - **Tác vụ dài (AI segmentation / registration):** Chạy bất đồng bộ qua `qt.QProcess` (như `KitwareMedical/SlicerNNUnet@45557d4:SlicerNNUnet/SlicerNNUNetLib/SegmentationLogic.py:284-325`), đọc stdout/stderr qua tín hiệu `readyRead` (không khóa UI thread), vô hiệu hóa nút `Apply` + hiện nút `Stop` gọi `process.kill()` + `waitForFinished()` (`SegmentationWidget.py:241-253, 277-285`).

---

## 2. Gọi `SlicerDentalSegmentator` bằng Python không qua GUI & chạy headless

### 2.1. Phát hiện kiến trúc cốt lõi từ mã nguồn (`90e1ecc`)

Kiểm tra toàn bộ mã nguồn `gaudot/SlicerDentalSegmentator@90e1ecc7af273710da290148c9c5ebb75e4b1e7d` cho thấy:
- `SlicerDentalSegmentator` **KHÔNG** định nghĩa một lớp `DentalSegmentatorLogic` riêng.
- Extension khai báo phụ thuộc trực tiếp vào extension `NNUNet`: `set(EXTENSION_DEPENDS "NNUNet")` (`CMakeLists.txt:13`, tức repo `KitwareMedical/SlicerNNUnet`, license BSD 3-Clause).
- `DentalSegmentatorWidget.setup()` chỉ khởi tạo `SegmentationWidget()` và gán `self.logic = widget.logic` (`DentalSegmentator/DentalSegmentator.py:37-42`).
- `SegmentationWidget._createSlicerSegmentationLogic()` trả về trực tiếp `SlicerNNUNetLib.SegmentationLogic()` (`DentalSegmentator/DentalSegmentatorLib/SegmentationWidget.py:676-681`).
- Lớp `SegmentationWidget` bổ sung 3 việc đặc thù nha khoa quanh `SlicerNNUNetLib`:
  1. Tải/tìm weights vào `DentalSegmentator/Resources/ML` qua `PythonDependencyChecker` (`SegmentationWidget.py:691-694`, `PythonDependencyChecker.py:22-188`).
  2. Cấu hình `Parameter(folds="0", modelPath=self.nnUnetFolder(), device=...)` (`SegmentationWidget.py:293`).
  3. Gán tên/màu/opacity 5 cấu trúc và hậu xử lý xóa island nhỏ `< 60 mm³` trên 4 segment đầu (`SegmentationWidget.py:430-500`).

### 2.2. Chữ ký lớp Logic & Parameter chính xác (`SlicerNNUNetLib`)

Nguồn: `KitwareMedical/SlicerNNUnet@45557d4a6688e9802ea3ba8abba46dce91a9e430`.

- **`SlicerNNUNetLib.Parameter`** (`SlicerNNUnet/SlicerNNUNetLib/Parameter.py:44-125`):
  ```python
  @parameterPack
  @dataclass
  class Parameter:
      folds: str = ""                             # DentalSegmentator truyền folds="0" (SegmentationWidget.py:293)
      device: str = availableDevices()[0]         # "cuda" | "cpu" | "mps"
      stepSize: float = 0.5                       # -step_size
      disableTta: bool = True                     # thêm cờ --disable_tta
      nProcessPreprocessing: int = 1              # -npp (bị ép về 0 trên macOS/darwin: Parameter.py:84-88)
      nProcessSegmentationExport: int = 1         # -nps (bị ép về 0 trên macOS/darwin: Parameter.py:84-88)
      checkPointName: str = ""                    # mặc định "checkpoint_final.pth" (Parameter.py:161-162)
      modelPath: Path = Path()                    # chứa Dataset*/<trainer>__<plans>__<config>/dataset.json & fold_0/
  ```
  - Phương thức chính: `isValid() -> tuple[bool, str]`, `isSelectedDeviceAvailable() -> bool`, `asArgList(inDir: Path, outDir: Path) -> list`, `readSegmentIdsAndLabelsFromDatasetFile()`, `readFileEndingFromDatasetFile()`.
- **`SlicerNNUNetLib.SegmentationLogic`** (`SlicerNNUnet/SlicerNNUNetLib/SegmentationLogic.py:62-282`):
  - Signals: `inferenceFinished: Signal`, `errorOccurred: Signal("str")`, `progressInfo: Signal("str")`.
  - Phương thức:
    - `setParameter(nnUnetConf: Parameter) -> None` (`L119`)
    - `startSegmentation(volumeNodes: vtkMRMLScalarVolumeNode | list[vtkMRMLScalarVolumeNode]) -> None` (`L122-145`): xuất node đầu vào thành `<tmpDir>/input/volume_0000.nii.gz` bằng `slicer.util.exportNode` (`L265-267`), rồi gọi `nnUNetv2_predict` qua `qt.QProcess` (`L244`).
    - `stopSegmentation() -> None` (`L147`) — gọi `QProcess.kill()`.
    - `waitForSegmentationFinished() -> None` (`L150`) — gọi `QProcess.waitForFinished(-1)`.
    - `loadSegmentation() -> vtkMRMLSegmentationNode` (`L153-163`) — gọi `slicer.util.loadSegmentation(self._outFile)` rồi `_renameSegments()` theo `dataset.json`; ném `RuntimeError` nếu file output không tồn tại.
- **`SlicerNNUNetLib.InstallLogic`** (`SlicerNNUnet/SlicerNNUNetLib/InstallLogic.py:33-103`):
  - `InstallLogic(doAskConfirmation=False).setupPythonRequirements(nnUNetRequirements="nnunetv2") -> bool` (phải đặt `doAskConfirmation=False` khi chạy không GUI để tránh bật `qt.QMessageBox.question` tại `L259, L280`!).

### 2.3. Input / Output MRML nodes, nhãn đầu ra & hậu xử lý (đã xác minh từ source & dữ liệu test)

- **Input node:** `vtkMRMLScalarVolumeNode` (CT/CBCT đơn kênh; `SegmentationWidget.py:36`).
- **Output node:** `vtkMRMLSegmentationNode` (nạp từ file `.nii.gz` do `nnUNetv2_predict` sinh ra; `SegmentationLogic.py:155`).
- **Trọng số pretrained (model weights):**
  - GitHub Release `v1.0.0-alpha` (`PythonDependencyChecker.py:65-77`, `README.md:317`): `Dataset111_453CT_v100.zip` (**219.06 MB**).
  - Zenodo CLI release (`README.md:327`, DOI `https://zenodo.org/doi/10.5281/zenodo.10829674`, record `10829675`): `Dataset112_DentalSegmentator_v100.zip` (**219.1 MB**, license **CC BY 4.0**).
- **Bảng nhãn đầu ra chính xác** — xác minh đồng thời từ `gaudot/SlicerDentalSegmentator@90e1ecc:DentalSegmentator/DentalSegmentatorLib/SegmentationWidget.py:441-469`, `Testing/SegmentationWidgetTestCase.py:98,111` và kiểm tra trực tiếp voxel trong `Testing/Data/PostDentalSurgery_Segmentation.nii.gz` (`int16`, unique values `{0, 1, 2, 3, 4, 5}`):

| Label ID (NIfTI) | Slicer `segmentId` | Tên chuẩn trong `SegmentationWidget` | Màu hex | Opacity 3D | Hậu xử lý trong GUI (`_postProcessSegments`) |
|---|---|---|---|---|---|
| `0` | *(background)* | Background | — | — | — |
| `1` | `Segment_1` | `Maxilla & Upper Skull` | `#E3DD90` | `0.45` | `REMOVE_SMALL_ISLANDS` (`< 60 mm³`) |
| `2` | `Segment_2` | `Mandible` | `#D4A1E6` | `0.45` | `REMOVE_SMALL_ISLANDS` (`< 60 mm³`) |
| `3` | `Segment_3` | `Upper Teeth` | `#DC9565` | `1.0` | `REMOVE_SMALL_ISLANDS` (`< 60 mm³`) |
| `4` | `Segment_4` | `Lower Teeth` | `#EBDFB4` | `1.0` | `REMOVE_SMALL_ISLANDS` (`< 60 mm³`) |
| `5` | `Segment_5` | `Mandibular canal` | `#D8654F` | `1.0` | **KHÔNG lọc island** (bỏ qua chủ đích để không xóa mất đoạn ống thần kinh mảnh; `L461-468`) |

> **Hai hệ quả trực tiếp cho A2-02 (`ivn/seg_runner.py`):**
> 1. **Xoang hàm trên (maxillary sinus) KHÔNG có trong 5 nhãn của DentalSegmentator** — khẳng định sự cần thiết của module riêng `ivn/sinus.py` (A2-03/A2-04).
> 2. **Hậu xử lý xóa island `< 60 mm³`** (`ceil(60 / (sx*sy*sz))` voxel, `SegmentationWidget.py:33, 485-500`) nằm trong `SegmentationWidget` chứ **không** nằm trong `nnUNetv2_predict` hay `SlicerNNUNetLib.SegmentationLogic`. Nếu `ivn/seg_runner.py` gọi trực tiếp `nnUNetv2_predict` hoặc `SegmentationLogic`, cần quyết định rõ (và ghi provenance) có áp dụng lọc island 60 mm³ trên nhãn 1–4 (bằng `scipy.ndimage.label`) và giữ nguyên nhãn 5 hay không.

### 2.4. Chọn thiết bị (`cuda` / `cpu` / `mps`) & bẫy modal GUI

- **`SlicerNNUNetLib/Parameter.py:12-42, 110-124`:**
  - Phát hiện driver NVIDIA không cần import torch: tải động `nvcuda.dll` (Windows) hoặc `libcuda.so.1` / `libcuda.so` (Linux).
  - `availableDevices()`: trên `darwin` trả `["mps", "cpu"]` nếu `platform.machine() == "arm64"`, ngược lại `["cpu"]`; trên Windows/Linux trả `["cuda", "cpu"]` nếu có driver NVIDIA.
  - `isSelectedDeviceAvailable()` kiểm tra `torch.cuda.is_available()` / `torch.backends.mps.is_available()`; nếu `False`, `_getDevice()` tự fallback về `"cpu"` (`L118-124`).
  - Khi `device == "mps"`, `SegmentationLogic._startInferenceProcess()` tự set `PYTORCH_ENABLE_MPS_FALLBACK=1` (`SegmentationLogic.py:232-234`).
  - **Cảnh báo:** `SegmentationWidget.py:296`, `PythonDependencyChecker.py:54`, và `InstallLogic.py:259, 280` gọi `qt.QMessageBox.question(...)` chặn luồng — **tuyệt đối không gọi qua `SegmentationWidget.onApplyClicked()` trong script headless**.

### 2.5. Thời gian suy luận & RAM (có nguồn trích dẫn)

| Nguồn | Cấu hình phần cứng | Thời gian / yêu cầu bộ nhớ | Ghi chú kiểm chứng |
|---|---|---|---|
| Dot et al., *Journal of Dentistry* 2024 (`https://doi.org/10.1016/j.jdent.2024.105130`) | Laptop Intel Core i7-13850HX, 32 GB RAM, NVIDIA RTX 2000 (8 GB VRAM) | Trung bình **`178 ± 100 s`** (~3 phút) trên 10 ca CT/CBCT ngẫu nhiên từ tập test qua Slicer extension | Đã trích dẫn từ bài báo gốc |
| `gaudot/SlicerDentalSegmentator@90e1ecc:DentalSegmentator/DentalSegmentatorLib/SegmentationWidget.py:299-301` | Hệ thống không có CUDA (chạy CPU) | Cảnh báo trong mã nguồn: *"Running the segmentation may take up to 1 hour."* | Giới hạn trên do tác giả ghi trong hộp thoại |
| `gaudot/SlicerDentalSegmentator@90e1ecc:README.md:268-277` | Linux / WSL | Khuyến nghị tối thiểu **32 GB RAM** (hoặc tạo 16 GB swap SSD) để tránh treo OOM ở bước `"done with volume"` | Cần lưu ý cho máy trạm 16 GB RAM (`ENVIRONMENT.md` §2.8) |
| **Máy trạm Windows phòng khám ImplantVN** | Chưa xác nhận GPU/VRAM/RAM (`ENVIRONMENT.md` §1) | **CHƯA XÁC MINH trên máy trạm** | Chờ A10-04 (`workstation_report.json`) |

### 2.6. Hai phương án chạy headless & khuyến nghị cho `ivn/seg_runner.py` (A2-02)

#### Phương án A — Chạy `SlicerNNUNetLib.SegmentationLogic` trong Slicer headless
Khởi chạy Slicer không cửa sổ (`Slicer/Slicer@v5.10.0:Docs/developer_guide/script_repository/gui.md:50-62`):
```bash
# Windows
"C:\path\to\Slicer.exe" --no-splash --no-main-window --python-script "C:\path\to\run_ds.py"
# macOS
/Applications/Slicer.app/Contents/MacOS/Slicer --no-splash --no-main-window --python-script "/path/to/run_ds.py"
```
Bên trong `run_ds.py` (bỏ qua `SegmentationWidget`, gọi thẳng `SlicerNNUNetLib`):
```python
import sys
from pathlib import Path
import slicer
from SlicerNNUNetLib import SegmentationLogic, Parameter

volumeNode = slicer.util.loadVolume("/path/to/cbct.nii.gz")
logic = SegmentationLogic()
errors = []
logic.progressInfo.connect(print)
logic.errorOccurred.connect(errors.append)

param = Parameter(
    folds="0",
    modelPath=Path("/path/to/DentalSegmentator/Resources/ML"),
    device="cuda",  # hoặc "cpu" / "mps" từ config
)
logic.setParameter(param)
logic.startSegmentation(volumeNode)
logic.waitForSegmentationFinished()
slicer.app.processEvents()

if errors:
    sys.exit(1)
segNode = logic.loadSegmentation()  # nạp vtkMRMLSegmentationNode + đổi tên theo dataset.json
slicer.util.saveNode(segNode, "/path/to/out.seg.nrrd")
sys.exit(0)
```
*Ưu/nhược:* Tái sử dụng sẵn cài đặt Slicer + chạy được Segment Editor effects; nhưng khởi động cả tiến trình Slicer/Qt (nặng, cần Qt event loop, `waitForSegmentationFinished()` phụ thuộc `QProcess`).

#### Phương án B — Gọi thẳng `nnUNetv2_predict` qua subprocess Python thuần ngoài Slicer (**KHUYẾN NGHỊ cho `ivn/seg_runner.py`**)
Bản thân `SlicerNNUNetLib.SegmentationLogic` thực chất chỉ làm 3 bước (`SegmentationLogic.py:198-269`, `Parameter.py:72-108`):
1. Lưu volume thành `<in_dir>/volume_0000.nii.gz`.
2. Thiết lập biến môi trường:
   - `nnUNet_raw`, `nnUNet_preprocessed`, `nnUNet_results` = `<modelFolder>` (thư mục cha chứa `Dataset111_453CT` / `Dataset112_DentalSegmentator`).
   - `nnUNet_n_proc_DA = str(min(12, os.cpu_count() or 1))`, `nnUNet_def_n_proc = str(min(8, os.cpu_count() or 1))` (tránh lỗi decode hostname trên non-Windows; `SegmentationLogic.py:223-227`).
   - `PYTORCH_ENABLE_MPS_FALLBACK = "1"` nếu `device == "mps"` (`L232-234`).
3. Gọi `nnUNetv2_predict` với danh sách tham số (không dùng `shell=True`):
   ```python
   cmd = [
       str(nnunet_predict_exe),
       "-i", str(in_dir),
       "-o", str(out_dir),
       "-d", dataset_name,             # vd: "Dataset111_453CT" hoặc "Dataset112_DentalSegmentator"
       "-tr", trainer,                 # từ tên thư mục <tr__p__c>, vd: "nnUNetTrainer"
       "-p", plans,                    # vd: "nnUNetPlans"
       "-c", config,                   # vd: "3d_fullres"
       "-f", "0",
       "-npp", "0" if sys.platform == "darwin" else "1",
       "-nps", "0" if sys.platform == "darwin" else "1",
       "-step_size", "0.5",
       "-device", resolved_device,     # "cuda" | "cpu" | "mps"
       "-chk", "checkpoint_final.pth",
       "--disable_tta",
   ]
   ```
*Lý do khuyến nghị Phương án B cho `ivn/seg_runner.py`:* Chạy được cả độc lập ngoài Slicer (unit test mock, CLI batch, Colab) lẫn khi được gọi từ bên trong Slicer (`PythonSlicer` / extension); kiểm soát trực tiếp `subprocess.run(..., check=True)` không bị bẫy modal `QMessageBox`, dễ cache theo `(sha256(volume), model_id, device, fold)` và dễ đối chiếu nguyên vẹn affine/shape của `Volume` đầu vào (fail closed theo `AGENTS.md` §2.5).

---

## 3. Segment Editor qua Python API: tạo/sửa segment, logical operators, xuất labelmap/numpy

### 3.1. Tạo, sao chép, xóa segment & khởi tạo Segment Editor không cần mở UI

Nguồn: `Slicer/Slicer@v5.10.0:Docs/developer_guide/script_repository/segmentations.md:537-664` và `gaudot/SlicerDentalSegmentator@90e1ecc:DentalSegmentator/DentalSegmentatorLib/SegmentationWidget.py:63-68, 471-500`.

```python
# 1. Tạo node segmentation & gắn reference geometry từ CBCT (BẮT BUỘC để giữ đúng lưới)
segmentationNode = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLSegmentationNode")
segmentationNode.CreateDefaultDisplayNodes()
segmentationNode.SetReferenceImageGeometryParameterFromVolumeNode(cbctVolumeNode)

# 2. Tạo / sao chép / tra cứu segment
seg = segmentationNode.GetSegmentation()
boneId = seg.AddEmptySegment("bone_edit", "Bone Edit", (0.9, 0.85, 0.5))
teethId = seg.GetSegmentIdBySegmentName("Lower Teeth")
clonedId = seg.CopySegmentFromSegmentation(seg, boneId)

# 3. Khởi tạo qMRMLSegmentEditorWidget ẩn để chạy effect qua script
segmentEditorWidget = slicer.qMRMLSegmentEditorWidget()
segmentEditorWidget.setMRMLScene(slicer.mrmlScene)
segmentEditorNode = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLSegmentEditorNode")
segmentEditorNode.SetOverwriteMode(slicer.vtkMRMLSegmentEditorNode.OverwriteNone)
segmentEditorWidget.setMRMLSegmentEditorNode(segmentEditorNode)
segmentEditorWidget.setSegmentationNode(segmentationNode)
segmentEditorWidget.setSourceVolumeNode(cbctVolumeNode)
```
> **Dọn dẹp bắt buộc sau khi chạy xong script:** Gọi `segmentEditorWidget.setActiveEffect(None)`, `del segmentEditorWidget`, và `slicer.mrmlScene.RemoveNode(segmentEditorNode)` để không làm rác scene và không để lại effect hook đang lắng nghe sự kiện chuột.

### 3.2. Logical Operators & Islands qua code

Nguồn: `Slicer/Slicer@v5.10.0:Modules/Loadable/Segmentations/EditorEffects/Python/SegmentEditorEffects/SegmentEditorLogicalEffect.py:16-210` và `Docs/developer_guide/modules/segmenteditor.md:32-45`.

- **Logical operators** (tên effect cố định không dịch: `"Logical operators"`, `SegmentEditorLogicalEffect.py:17`):
  - Các phép toán (`SegmentEditorEffects` constants / enum string): `LOGICAL_COPY` (`"COPY"`), `LOGICAL_UNION` (`"UNION"`), `LOGICAL_SUBTRACT` (`"SUBTRACT"`), `LOGICAL_INTERSECT` (`"INTERSECT"`), `LOGICAL_INVERT` (`"INVERT"`), `LOGICAL_CLEAR` (`"CLEAR"`), `LOGICAL_FILL` (`"FILL"`).
  - Tham số: `Operation`, `ModifierSegmentID` (chuỗi ID segment, bắt buộc với `COPY`/`UNION`/`SUBTRACT`/`INTERSECT`), `BypassMasking` (`0` hoặc `1` — **lưu ý:** `setMRMLDefaults()` trong code đặt mặc định `1` tại `SegmentEditorLogicalEffect.py:100`, còn bảng docs `segmenteditor.md:45` ghi mặc định `0`; vì vậy **luôn set tường minh `BypassMasking`** trong script!).
  ```python
  import SegmentEditorEffects
  segmentEditorWidget.setCurrentSegmentID(targetSegmentId)
  segmentEditorWidget.setActiveEffectByName("Logical operators")
  effect = segmentEditorWidget.activeEffect()
  effect.setParameter("Operation", SegmentEditorEffects.LOGICAL_SUBTRACT)
  effect.setParameter("ModifierSegmentID", modifierSegmentId)
  effect.setParameter("BypassMasking", 1)
  effect.self().onApply()
  ```
- **Islands** (dùng bởi `DentalSegmentator` tại `SegmentationWidget.py:480-500`):
  - Effect name: `"Islands"`; `Operation`: `KEEP_LARGEST_ISLAND`, `REMOVE_SMALL_ISLANDS`, `SPLIT_ISLANDS_TO_SEGMENTS`, …; `MinimumSize`: số nguyên voxel (`> 0`, `segmenteditor.md:32-37`).
- **Lưu ý headless cho `onApply()`:** `SegmentEditorLogicalEffect.onApply()` gọi `self.scriptedEffect.confirmCurrentSegmentVisible()` (`L187`) — nếu segment đang bị ẩn (`SetSegmentVisibility(False)`), hàm có thể mở hộp thoại hỏi xác nhận; do đó **phải đảm bảo segment đang visible** trước khi gọi `onApply()` trong script tự động.

### 3.3. Xuất sang `vtkMRMLLabelMapVolumeNode` và NumPy array (chú ý thứ tự trục `[k, j, i]`!)

Nguồn: `Slicer/Slicer@v5.10.0:Docs/developer_guide/script_repository/segmentations.md:46-152`, `Docs/developer_guide/script_repository/volumes.md:430-440`, `Base/Python/slicer/util.py:1764-1801, 2154-2241, 2359-2469`.

1. **Xuất đa nhãn giữ nguyên lưới CBCT và ánh xạ ID xác định (bắt buộc cho contract lưới A4-01):**
   - **Cảnh báo:** `ExportAllSegmentsToLabelmapNode(segNode, labelNode)` không có `EXTENT_REFERENCE_GEOMETRY` sẽ **cắt khít theo bounding box** của mask (lệch kích thước/origin so với CBCT!). Luôn truyền `referenceVolumeNode` và `slicer.vtkSegmentation.EXTENT_REFERENCE_GEOMETRY`.
   - Nếu cần gán số nguyên cố định (vd: `1=Maxilla`, `2=Mandible`, …, `5=Mandibular canal`) độc lập thứ tự segment, truyền thêm `vtkMRMLColorTableNode` (`segmentations.md:104-141`):
   ```python
   labelmapNode = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLLabelMapVolumeNode")
   segmentIds = segmentationNode.GetSegmentation().GetSegmentIDs()
   slicer.modules.segmentations.logic().ExportSegmentsToLabelmapNode(
       segmentationNode,
       segmentIds,
       labelmapNode,
       cbctVolumeNode,
       slicer.vtkSegmentation.EXTENT_REFERENCE_GEOMETRY,
       colorTableNode,  # tùy chọn: khóa ánh xạ tên segment -> label value nguyên
   )
   ```
2. **Đọc/ghi một segment nhị phân trực tiếp với NumPy:**
   - `mask_kji = slicer.util.arrayFromSegmentBinaryLabelmap(segmentationNode, segmentId, cbctVolumeNode)` (`util.py:2154-2193`): trả về bản sao sâu (deep copy) mảng NumPy cùng lưới với `cbctVolumeNode`, giá trị `0`/`1`.
   - `slicer.util.updateSegmentBinaryLabelmapFromArray(mask_kji, segmentationNode, segmentId, cbctVolumeNode)` (`util.py:2196-2240`): deep copy ngược vào segment (chuẩn hóa `>0` thành `1` nếu cần).
3. **Thứ tự trục `[k, j, i]` & quản lý bộ nhớ VTK:**
   - `slicer.util.arrayFromVolume(volumeNode)` tính `nshape = tuple(reversed(volumeNode.GetImageData().GetDimensions()))` (`util.py:1786`), do đó mảng NumPy có thứ tự trục **`[k, j, i]` = `[slice, row, col]`** — **trùng khớp 100%** với `ivn.geom.dicom_io.Volume.data` (`ivn/geom/dicom_io.py:23`)!
   - `arrayFromVolume()` trả về **zero-copy view vào bộ nhớ VTK** (`util.py:1767-1780`):
     - **Tuyệt đối không** thay đổi kích thước hay reallocate mảng view trực tiếp (dễ segfault).
     - Luôn gọi `arr = np.array(slicer.util.arrayFromVolume(volumeNode), copy=True)` trước khi truyền vào `ivn.*` (nhất là nếu xóa node sau đó).
     - Nếu sửa tại chỗ trên view: phải gọi `slicer.util.arrayFromVolumeModified(volumeNode)`.
     - Khi ghi mảng mới vào volume node: dùng `slicer.util.updateVolumeFromArray(volumeNode, arr_kji)` (deep copy, tự đảo shape `tuple(reversed(narray.shape))`, `util.py:2359-2370`) hoặc tạo mới bằng `slicer.util.addVolumeFromArray(arr_kji, ijkToRAS=..., nodeClassName="vtkMRMLLabelMapVolumeNode")` (`util.py:2432-2469`).

---

## 4. Đổi hệ tọa độ RAS ↔ LPS khi đọc/ghi MRML node (bắt buộc qua `ivn.frames`)

### 4.1. Quy ước của 3D Slicer vs ImplantVN

Nguồn: `Slicer/Slicer@v5.10.0:Docs/user_guide/coordinate_systems.md:54-76, 223-249` và `Docs/user_guide/data_loading_and_saving.md:63-70, 150-196`.

- **ImplantVN (`AGENTS.md` §2.2, `ivn/frames.py`):** Mọi tọa độ vật lý chạy trong một hệ duy nhất **`CBCT_LPS` (mm)**. **Cấm nhân `-1` lên tọa độ ở bất kỳ đâu ngoài `ivn/frames.py`.**
- **3D Slicer bên trong bộ nhớ (MRML):** Mọi node (`vtkMRMLVolumeNode`, `vtkMRMLModelNode`, `vtkMRMLMarkupsNode`, `vtkMRMLTransformNode`) đều lưu bằng hệ **RAS (mm)**, khác LPS ở dấu hai trục đầu tiên: $D = \mathrm{diag}(-1, -1, 1, 1)$.
- **3D Slicer khi đọc/ghi file trên đĩa:**
  - **Mặc định LPS trên đĩa** (Slicer tự đổi dấu khi load/save): DICOM, NRRD/NHDR, STL, OBJ, PLY, VTK/VTP, ITK transform (`.h5`, `.tfm`, `.txt`), Markups JSON (`.mkp.json`).
  - **Lưu RAS trên đĩa:** NIfTI (`.nii`, `.nii.gz` theo chuẩn `qform`/`sform`), file scene `.mrml` / `.mrb`.
  - **Cảnh báo mesh IOS (STL/PLY/OBJ):** Khi Slicer nạp file `.stl` của máy scan trong miệng (thường lưu tọa độ cục bộ máy scan), Slicer mặc định giả định file ở hệ **LPS** và lật dấu $(x, y) \to (-x, -y)$ sang RAS nội bộ (`data_loading_and_saving.md:152-154`). Nếu `ivn.mesh_io` đọc trực tiếp file STL từ đĩa (không lật dấu) còn Slicer đọc cùng file STL vào MRML (đã lật dấu), **bắt buộc phải nhất quán qua `ivn.frames` khi trao đổi vertex hoặc ma trận registration giữa Slicer và `ivn.reg`**.

### 4.2. Phân biệt CỰC KỲ QUAN TRỌNG: World Transform ($D M D$) vs Voxel-to-World Affine ($D M$)

Gọi $D = \mathrm{diag}(-1, -1, 1, 1)$ (định thức $\det(D) = +1$, bảo toàn hệ thuận tay phải):

| Đối tượng MRML (Slicer RAS) | API lấy từ Slicer | Công thức đổi sang `CBCT_LPS` | Cách đi qua `ivn.frames` |
|---|---|---|---|
| Điểm / Markup / Đỉnh mesh ($N \times 3$) | `arrayFromMarkupsControlPoints(node, world=True)` hoặc `arrayFromModelPoints(node)` (`util.py:1816, 2243`) | $p_{\text{LPS}} = D_{3\times3}\,p_{\text{RAS}}$ | `ivn.frames.ras_to_lps_points(pts_ras)` (`ivn/frames.py:17-22`) |
| Transform rigid / tuyến tính $4\times4$ (RAS → RAS) | `arrayFromTransformMatrix(tfNode, toWorld=True)` (`util.py:2049-2070`) | $T_{\text{LPS}} = D\,T_{\text{RAS}}\,D$ | `T_lps = ivn.frames.ras_to_lps_matrix(T_ras)` rồi `ivn.frames.assert_rigid(T_lps)` (`ivn/frames.py:25-48`) |
| **Affine Voxel → World** $M_{\text{IJK}\to\text{RAS}}$ ($4\times4$) | `m = vtk.vtkMatrix4x4(); vol.GetIJKToRASMatrix(m); M_ras = arrayFromVTKMatrix(m)` (`util.py:1977`, `volumes.md:458-469`) | **$M_{\text{IJK}\to\text{LPS}} = D \cdot M_{\text{IJK}\to\text{RAS}}$ (CHỈ nhân trái!)** | **KHÔNG gọi `ras_to_lps_matrix()`!** Xem lưu ý bên dưới. |

> **BẪY NGHIÊM TRỌNG (đã chứng minh giải tích):**
> Chỉ số voxel $[i, j, k, 1]^T$ **không nằm trong hệ RAS hay LPS**. Do đó:
> $$[L, P, S, 1]^T = D \cdot [R, A, S, 1]^T = (D \cdot M_{\text{IJK}\to\text{RAS}})\,[i, j, k, 1]^T$$
> Nếu gọi nhầm `ivn.frames.ras_to_lps_matrix(M_ijk_to_ras)` (tính $D M D$), hai cột đầu $(i, j)$ bị lật dấu hai lần nên **ngược hướng trục L và P trong khi origin đã đổi sang LPS**, gây lệch toàn bộ tọa độ giải phẫu!

**Cách chuyển `IJKToRAS` ↔ `IJKToLPS` tuân thủ tuyệt đối luật cứng `AGENTS.md` §2.2 (không tự viết `* -1` ngoài `ivn/frames.py`):**
1. **Cách dùng ngay với API `ivn/frames.py` hiện có** (chỉ gọi `ivn.frames.ras_to_lps_points` lên 3 vector cột cơ sở và vector origin):
   ```python
   def _volume_ijk_to_lps(volumeNode) -> np.ndarray:
       # Nếu volume đang có parent transform, cần nhân thêm transform->world trước!
       m_vtk = vtk.vtkMatrix4x4()
       volumeNode.GetIJKToRASMatrix(m_vtk)
       m_ras = slicer.util.arrayFromVTKMatrix(m_vtk)
       if volumeNode.GetParentTransformNode() is not None:
           parent_vtk = vtk.vtkMatrix4x4()
           if not volumeNode.GetParentTransformNode().GetMatrixTransformToWorld(parent_vtk):
               raise FrameError("Parent transform không tuyến tính — cần harden/resample trước")
           m_ras = slicer.util.arrayFromVTKMatrix(parent_vtk) @ m_ras
       m_lps = np.eye(4, dtype=float)
       m_lps[:3, :3] = ivn.frames.ras_to_lps_points(m_ras[:3, :3].T).T
       m_lps[:3, 3] = ivn.frames.ras_to_lps_points(m_ras[:3, 3])[0]
       return m_lps
   ```
2. **Đề xuất cho Technical Lead (chủ sở hữu `ivn/frames.py`):** Bổ sung hai hàm chuẩn `ijk_to_ras_to_lps(m_ijk_to_ras)` và `ijk_to_lps_to_ras(m_ijk_to_lps)` (thực hiện `_LPS_RAS @ m`, kiểm tra shape `(4, 4)` và hàng cuối `[0, 0, 0, 1]`) vào `ivn/frames.py` trước khi viết `slicer/ImplantVN` (A9-04).

**Ghi chú về Parent Transform trong MRML:** `volumeNode.GetIJKToRASMatrix()` và `modelNode.GetPolyData()` trả về tọa độ **cục bộ của node**, chưa tính `GetParentTransformNode()` (`volumes.md:527-530`, `models.md:31-41`). Khi đọc node sang `ivn.*`, luôn kiểm tra `GetParentTransformNode()` — nếu có transform phi tuyến thì **fail closed** (`AGENTS.md` §2.5), còn nếu là linear rigid thì nhân vào world trước khi đổi sang `CBCT_LPS`.

---

## 5. Khác biệt Windows x64 vs macOS ARM64 (Python/NumPy, CUDA/MPS, đường dẫn, subprocess)

### 5.1. Phiên bản Python, NumPy và Qt đi kèm 3D Slicer 5.8 vs 5.10 (đã xác minh từ CMake SuperBuild)

| Phiên bản Slicer | Python đi kèm | NumPy đi kèm | Qt (Win/macOS) | Kiến trúc macOS chính thức | Nguồn xác minh trực tiếp |
|---|---|---|---|---|---|
| **5.8.0 / 5.8.1** | **3.9.10** | **1.26.4** | **5.15** | `x86_64` (chạy qua **Rosetta 2** trên M1/M2/M3) | `Slicer/Slicer@v5.8.1:CMakeLists.txt:206,216`, `SuperBuild/External_python.cmake:54`, `SuperBuild/External_python-numpy.cmake:41` |
| **5.10.0** | **3.12.10** | **2.0.2** | **5.15** | `x86_64` (chạy qua **Rosetta 2** trên M1/M2/M3; bản `arm64`+Qt6 chỉ mới có ở Preview sau 5.10) | `Slicer/Slicer@v5.10.0:CMakeLists.txt:200,210`, `SuperBuild/External_python.cmake:56`, `SuperBuild/External_python-numpy.cmake:43` |

> **CẢNH BÁO TƯƠNG THÍCH RẤT QUAN TRỌNG (liên quan trực tiếp `ENVIRONMENT.md` §2.5):**
> - Nếu máy trạm phòng khám cài **Slicer 5.8.x**, Python nội bộ là **3.9.10** (nhỏ hơn 3.10!) và NumPy là **1.26.4** (nhỏ hơn 2.0!). Khi đó:
>   - Mọi module `ivn.*` được import trong Slicer phải có `from __future__ import annotations`, **không** dùng cú pháp Python 3.10+ lúc runtime (`match/case`, `isinstance(x, A | B)`), **không** dùng API chỉ có ở NumPy 2.0, và **không** được `pip install --upgrade numpy` đè lên NumPy của Slicer (gây vỡ C-ABI với VTK/ITK).
>   - `SlicerNNUnet` cũng phải bật workaround riêng cho Python < 3.12 (`acvl_utils==0.2`, `dynamic_network_architectures==0.2.0`; `InstallLogic.py:92-95, 163-165`).
> - **Khuyến nghị triển khai máy trạm Windows:** Cài **3D Slicer 5.10.0+** (Python 3.12.10, NumPy 2.0.2) để khớp tự nhiên với yêu cầu Python 3.10+ và `numpy>=2.0` của ImplantVN và tránh toàn bộ workaround Python 3.9. Trạng thái phiên bản Slicer thực tế trên máy trạm hiện **CHƯA XÁC MINH** (chờ `workstation_report.json`).

### 5.2. Bảng đối chiếu Windows x64 (vận hành) vs macOS ARM64 (phát triển)

| Hạng mục | Windows x64 (máy trạm phòng khám) | macOS ARM64 (MacBook M1 dev) | Lưu ý code cross-platform (`ENVIRONMENT.md` §2) |
|---|---|---|---|
| **Thực thi `Slicer`** | `...\Slicer <ver>\Slicer.exe` (thường ở `AppData\Local\slicer.org\Slicer <ver>\` hoặc `C:\Program Files\...`; `gui.md:15,53`) | `/Applications/Slicer.app/Contents/MacOS/Slicer` (`gui.md:59`) | Đọc đường dẫn Slicer từ config/env, không hardcode. |
| **Thực thi `PythonSlicer`** | `...\Slicer <ver>\bin\PythonSlicer.exe` (`python_faq.md:12`) | `/Applications/Slicer.app/Contents/bin/PythonSlicer` (`python_faq.md:12`) | **Lưu ý:** `PythonSlicer` **không có** `slicer.app`, `slicer.mrmlScene`, `slicer.modules` (`python_faq.md:21-25`). |
| **Vị trí `nnUNetv2_predict`** | `...\lib\Python\Scripts\nnUNetv2_predict.exe` | `.../lib/Python/bin/nnUNetv2_predict` | Tra cứu qua `sysconfig.get_path("scripts")` trước rồi mới fallback `Scripts`/`bin` (`SegmentationLogic.py:184-195`). |
| **Tăng tốc GPU (PyTorch / nnU-Net)** | **CUDA** nếu có GPU NVIDIA + driver (`nvcuda.dll`), cài qua `PyTorch Utils` (yêu cầu `torch > 2.0.0`; `README.md:279-290`). Fallback `cpu`. | Bên trong Slicer 5.8/5.10 (Rosetta 2 `x86_64`): `platform.machine() == "x86_64"` → **CPU-only**. Ngay cả ngoài Slicer (ARM64 thuần), `DentalSegmentator` cảnh báo lỗi tương thích PyTorch/macOS (`README.md:264-266`); nếu thử MPS khi dev phải bật `PYTORCH_ENABLE_MPS_FALLBACK=1` (`SegmentationLogic.py:232-234`). | Tham số `device` (`"cuda"\|"cpu"\|"mps"`) nhận từ config, mặc định tự phát hiện (`ENVIRONMENT.md` §2.4). Không tối ưu sản phẩm cho Apple Silicon. |
| **Multiprocessing nnU-Net** | `-npp 1 -nps 1` hoạt động bình thường (`Parameter.py:58-59`). | **Bắt buộc `-npp 0 -nps 0`** trên `darwin`, nếu không `nnUNetv2_predict` bị **treo lúc lưu kết quả** (`Parameter.py:83-88`). | `ivn/seg_runner.py` phải tự động ép `-npp 0 -nps 0` khi `sys.platform == "darwin"`. |
| **Cài đặt gói trong Slicer** | Không cài đè `SimpleITK`, `torch`, `requests`, `numpy` (`InstallLogic.py:153-162`). | Rosetta 2 yêu cầu `nnunetv2>=2.7.0` (`InstallLogic.py:69-71`); `x86_64` macOS cần `imagecodecs<=2026.3.6` (`L232-234`). | Không chạy `pip install nnunetv2` trần trong Slicer; dùng `SlicerNNUnet` `InstallLogic` hoặc venv tách biệt ngoài Slicer. |
| **Đường dẫn & ký tự Unicode** | Slicer cài trên Windows **chỉ cho phép đường dẫn cài đặt chứa ký tự ASCII** (`getting_started.md:43`, issue `#5383`); dấu phân cách `\`; tên file không phân biệt hoa/thường; lock file chặt (xóa thư mục tạm lỗi nếu handle chưa đóng). | Đường dẫn `/`, phân biệt hoa/thường tùy volume; phải kéo `Slicer.app` ra khỏi `.dmg` read-only trước khi cài extension (`getting_started.md:49-51`). | Dùng `pathlib.Path`, `encoding="utf-8"`, tránh dấu tiếng Việt trong thư mục cài đặt Slicer & thư mục tạm; đóng hết handle/process trước khi xóa `TemporaryDirectory`. |
| **Subprocess quoting** | Đường dẫn thường có khoảng trắng (`Program Files`, `Slicer 5.10.0`); `cmd.exe` xử lý nháy kép khác POSIX shell. | POSIX `sh`/`zsh`. | Luôn truyền `argv` dạng `list[str]` cho `subprocess.run(cmd, shell=False)` hoặc `QProcess.start(prog, args)` — **cấm `shell=True`** và cấm nối chuỗi lệnh thủ công. |

---

## 6. Tổng hợp quyết định kỹ thuật cho A2-02 và A9-01/A9-04

1. **Cho A2-02 (`ivn/seg_runner.py`):**
   - Ưu tiên gọi `nnUNetv2_predict` qua `subprocess.run(argv, env=..., check=True)` (Phương án B) thay vì phụ thuộc GUI Slicer; hỗ trợ đọc đúng thư mục model nnU-Net (`Dataset*/<tr__p__c>/dataset.json` + `fold_0/checkpoint_final.pth`).
   - Ánh xạ tường minh 5 nhãn `{1: maxilla, 2: mandible, 3: upper_teeth, 4: lower_teeth, 5: mandibular_canal}`, ghi rõ `sinus` không có trong output này; tách biệt rõ cờ hậu xử lý lọc island `60 mm³` trên nhãn `1..4` (bỏ qua nhãn `5`).
   - Tự áp dụng `-npp 0 -nps 0` trên `darwin`, `nnUNet_n_proc_DA` / `nnUNet_def_n_proc`, và kiểm tra lưới/affine đầu ra khớp tuyệt đối lưới `Volume` đầu vào (fail closed).
2. **Cho A9-01 / A9-04 (`slicer/ImplantVN`):**
   - Dùng mẫu `ScriptedLoadableModule` + `@parameterNodeWrapper` + `VTKObservationMixin` + các widget con theo bước; dùng lớp Python `Signal` thay `qt.Signal`.
   - Mọi đọc/ghi tọa độ MRML đi qua lớp adapter gọi duy nhất `ivn.frames` (đặc biệt phân biệt $D M$ cho `IJKToRAS` và $D M D$ cho rigid transform).
   - Khi xuất segmentation sang `ivn.*`, luôn truyền `referenceVolumeNode` + `EXTENT_REFERENCE_GEOMETRY`, deep copy từ `arrayFromVolume()` (giữ đúng thứ tự `[k, j, i]`), và kiểm tra/chặn parent transform phi tuyến.
3. **Cho Lead / vận hành máy trạm (A10-04):**
   - Khi nhận `workstation_report.json`, kiểm tra phiên bản Slicer (khuyến nghị **5.10.0+** với Python 3.12.10 / NumPy 2.0.2), đường dẫn cài đặt ASCII-only, RAM (≥32 GB khuyến nghị nếu chạy CBCT lớn toàn FOV), và benchmark thực tế DentalSegmentator trên phần cứng phòng khám (hiện **CHƯA XÁC MINH trên máy trạm**).

---

## 7. Danh mục nguồn trích dẫn đã xác minh

1. **DentalSegmentator (`gaudot/SlicerDentalSegmentator`, commit `90e1ecc7af273710da290148c9c5ebb75e4b1e7d`, Apache-2.0):**
   - Repo: https://github.com/gaudot/SlicerDentalSegmentator/tree/90e1ecc7af273710da290148c9c5ebb75e4b1e7d
   - Các dòng đã kiểm toán: `CMakeLists.txt:13`, `DentalSegmentator/DentalSegmentator.py:7-44`, `DentalSegmentator/DentalSegmentatorLib/SegmentationWidget.py:28-694` (đặc biệt `L33, 45, 185-199, 241-310, 430-500, 663-694`), `DentalSegmentator/DentalSegmentatorLib/PythonDependencyChecker.py:22-188`, `DentalSegmentator/DentalSegmentatorLib/Signal.py:5-44`, `DentalSegmentator/DentalSegmentatorLib/Utils.py:27-41`, `DentalSegmentator/Testing/SegmentationWidgetTestCase.py:92-190`, `README.md:29-35, 84, 264-328`.
   - Weights release (Zenodo, CC BY 4.0): https://zenodo.org/doi/10.5281/zenodo.10829674
   - Bài báo chuẩn (benchmark `178 ± 100 s`): Dot G et al., *Journal of Dentistry* (2024), https://doi.org/10.1016/j.jdent.2024.105130
2. **SlicerNNUnet (`KitwareMedical/SlicerNNUnet`, commit `45557d4a6688e9802ea3ba8abba46dce91a9e430`, BSD 3-Clause):**
   - Repo: https://github.com/KitwareMedical/SlicerNNUnet/tree/45557d4a6688e9802ea3ba8abba46dce91a9e430
   - Các dòng đã kiểm toán: `SlicerNNUnet/SlicerNNUNetLib/SegmentationLogic.py:62-325`, `Parameter.py:11-311`, `InstallLogic.py:33-418`.
3. **3D Slicer mã nguồn chính thức (`Slicer/Slicer` tags `v5.8.1` & `v5.10.0`):**
   - Python/Qt version: https://github.com/Slicer/Slicer/blob/v5.8.1/CMakeLists.txt (`L206, 216`) và https://github.com/Slicer/Slicer/blob/v5.10.0/CMakeLists.txt (`L200, 210`).
   - NumPy version: https://github.com/Slicer/Slicer/blob/v5.8.1/SuperBuild/External_python-numpy.cmake (`L41`, `numpy==1.26.4`) và https://github.com/Slicer/Slicer/blob/v5.10.0/SuperBuild/External_python-numpy.cmake (`L43`, `numpy==2.0.2`).
   - API mã nguồn `v5.10.0`: `Utilities/Templates/Modules/Scripted/TemplateKey.py:25-340`, `Base/Python/slicer/ScriptedLoadableModule.py:14-120`, `Base/Python/slicer/util.py:1764-2469, 2873-2900, 3202-3229, 3368-3395`, `Modules/Loadable/Segmentations/EditorEffects/Python/SegmentEditorEffects/SegmentEditorLogicalEffect.py:16-210`.
4. **Tài liệu chính thức 3D Slicer (`slicer.readthedocs.io`, đã kiểm HTTP 200):**
   - Coordinate systems (RAS vs LPS): https://slicer.readthedocs.io/en/v5.10/user_guide/coordinate_systems.html (và bản `v5.8`: https://slicer.readthedocs.io/en/v5.8/user_guide/coordinate_systems.html)
   - Data loading & saving (chuẩn LPS/RAS theo định dạng file): https://slicer.readthedocs.io/en/latest/user_guide/data_loading_and_saving.html
   - Getting started (yêu cầu hệ thống, giới hạn ASCII Windows, macOS `.dmg`): https://slicer.readthedocs.io/en/latest/user_guide/getting_started.html
   - Python FAQ (`PythonSlicer` vs `--python-script --no-main-window`): https://slicer.readthedocs.io/en/latest/developer_guide/python_faq.html
   - Segment Editor effect parameters: https://slicer.readthedocs.io/en/latest/developer_guide/modules/segmenteditor.html
   - Script Repository — Segmentations: https://slicer.readthedocs.io/en/latest/developer_guide/script_repository/segmentations.html
   - Script Repository — Volumes: https://slicer.readthedocs.io/en/latest/developer_guide/script_repository/volumes.html
   - Script Repository — GUI / CLI launch: https://slicer.readthedocs.io/en/latest/developer_guide/script_repository/gui.html
5. **Mã nguồn nội bộ ImplantVN (trong worktree `wp/A2-01`):**
   - `ivn/frames.py:10-53`, `ivn/geom/dicom_io.py:21-38`, `ENVIRONMENT.md`, `AGENTS.md`, `docs/ARCHITECTURE.md`.
