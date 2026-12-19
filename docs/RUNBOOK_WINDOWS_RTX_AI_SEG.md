# Runbook Kiểm Chứng AI Phân Đoạn CBCT Trên Windows RTX (DoD #2)

> Tài liệu thao tác 1 lệnh cho Huy trên máy trạm Windows 10/11 x64 có GPU **NVIDIA RTX 3060 / RTX 4070** (8–12 GB VRAM).
> **Nguyên tắc an toàn & dữ liệu:**
> - **Không PHI / không rò đường dẫn:** File báo cáo JSON (`implantvn.win_rtx_ai_seg_report/1`) tự động kiểm tra chặn rò tên người dùng, đường dẫn máy và thẻ bệnh nhân DICOM trước khi ghi đĩa.
> - **Không dùng điều trị thật:** Mọi mask AI luôn ở trạng thái `draft_ai` (cần bác sĩ rà soát & duyệt); DentalSegmentator **không** phân đoạn xoang hàm (`sinus_segmented = false`).
> - **Không chạy để nghiệm thu trên macOS:** Chạy trên Mac sẽ gắn cờ `NON_WINDOWS_DEV` và luôn trả `FAIL` (không bao giờ khai khống đạt DoD #2).

---

## 1. Điều kiện tiên quyết (làm 1 lần trên máy Windows)

1. **Driver NVIDIA hoạt động:** Mở PowerShell và kiểm tra `nvidia-smi` thấy đúng GPU RTX (VRAM 8–12 GB).
2. **Môi trường `.venv` của repo ImplantVN đã cài** (xem `docs/RUNBOOK_WINDOWS.md`).
3. **Môi trường nnU-Net GPU tách rời (`ImplantVN_seg`) đã dựng bằng script chuẩn** (không dùng symlink/junction, có file `nnUNetv2_predict.exe` dạng native `.exe`, không dùng `.cmd`/`.bat`):

```powershell
powershell -ExecutionPolicy Bypass -File scripts\setup_windows_nnunet_gpu.ps1 -CheckOnly -SegHome "$env:USERPROFILE\ImplantVN_seg"
```

4. **Weights DentalSegmentator offline** (Zenodo `10829675`, license CC BY 4.0 — script **không** tự tải mạng) đã đặt đúng theo cấu trúc nnU-Net v2 (`R-AI1-1`, không symlink, `dataset_fingerprint.json` không bắt buộc/được bỏ qua):
   - Tại `%USERPROFILE%\ImplantVN_seg\nnUNet_results\Dataset112_DentalSegmentator_v100\nnUNetTrainer__nnUNetPlans__3d_fullres\`:
     - `plans.json`
     - `dataset.json`
   - Tại `%USERPROFILE%\ImplantVN_seg\nnUNet_results\Dataset112_DentalSegmentator_v100\nnUNetTrainer__nnUNetPlans__3d_fullres\fold_0\`:
     - `checkpoint_final.pth`

---

## 2. Lệnh 1 dòng kiểm chứng DoD #2 (PowerShell)

Mở **PowerShell** tại thư mục gốc repo (ví dụ `C:\implant\implantvn`).

### A. Kiểm chứng ca thật hàm dưới (`real_lower`) + kiểm hủy tiến trình (`--check-cancel`)

```powershell
.\.venv\Scripts\python.exe -X utf8 scripts\verify_win_rtx_ai_seg.py `
    --seg-home "$env:USERPROFILE\ImplantVN_seg" `
    --case real_lower `
    --device cuda `
    --require-gpu `
    --no-cache `
    --check-cancel `
    --out logs\rtx_ai_seg_report_lower.json
```

### B. Kiểm chứng ca thật hàm trên (`real_upper`)

```powershell
.\.venv\Scripts\python.exe -X utf8 scripts\verify_win_rtx_ai_seg.py `
    --seg-home "$env:USERPROFILE\ImplantVN_seg" `
    --case real_upper `
    --device cuda `
    --require-gpu `
    --no-cache `
    --out logs\rtx_ai_seg_report_upper.json
```

### C. Kiểm chứng nhanh không cần bundle ca mẫu (`synthetic_cbct`)

Dùng khi muốn thử toàn bộ đường ống CUDA + VRAM + hợp đồng `S2-4` trước khi chép `real_lower`/`real_upper`:

```powershell
.\.venv\Scripts\python.exe -X utf8 scripts\verify_win_rtx_ai_seg.py `
    --seg-home "$env:USERPROFILE\ImplantVN_seg" `
    --case synthetic_cbct `
    --device cuda `
    --require-gpu `
    --no-cache `
    --check-cancel `
    --out logs\rtx_ai_seg_report_synthetic.json
```

*(Thêm `--json` nếu muốn in thẳng JSON ra stdout.)*

---

## 3. Script kiểm tra 8 pha nào?

| Pha | Nội dung kiểm tra | Tiêu chí PASS |
|---|---|---|
| **1. Host & UTF-8** | `sys.platform == "win32"`, `-X utf8`, RAM/ổ đĩa trống, chuỗi thư mục `seg_home` không chứa symlink/junction | `windows_host = true`, `utf8_mode = true`, `seg_home_link_free = true` |
| **2. Venv CUDA Probe** | Chạy `<seg_home>\venv\Scripts\python.exe` với môi trường cô lập (xóa `PYTHONHOME`/`PYTHONPATH`/`PYTHONNOUSERSITE`), đo PyTorch/CUDA/cuDNN/VRAM/FP16 matmul, phiên bản `nnunetv2`, kiểm tra `nnUNetv2_predict.exe` | `cuda_ok = true`, `fp16_matmul_ok = true`, `native_predictor_exe_ok = true` |
| **3. Weights SHA-256** | Kiểm 3 file weights không symlink và đối chiếu SHA-256 với `config/models/dentalsegmentator_v100.json` | `weights_sha256_status = "PASS"` (nếu chưa có manifest sẽ báo trung thực `"UNPINNED"`, không đoán hash) |
| **4. Chuẩn bị đầu vào** | Nạp `real_lower`/`real_upper` qua `real_sample.load_real_bundle` (hoặc phantom `synthetic_cbct` hệ `CBCT_LPS`) | `input_prepared_ok = true` |
| **5. Chạy AI + đo VRAM** | Chạy `ivn.seg_runner.run_segmentation` (cache tạm sạch khi `--no-cache`) + lấy mẫu đỉnh VRAM qua `nvidia-smi` mỗi `0.5 s` | `device_used = "cuda"`, `cuda_oom_fallback = false`, `ladder_stage_reached` ∈ `{0, 1}` (stage `2`/CPU bị FAIL cứng với `--require-gpu`), ghi `nnunet_internal_results_on_cpu`, `peak_vram_mib` & `total_vram_mib` đo được với `peak_vram_mib < total_vram_mib`, `review_status = "draft_ai"`, `sinus_segmented = false`, nhãn 5 không bị lọc đảo, affine khớp (`1e-4`), có đủ nhãn xương + răng |
| **6. Hợp đồng `S2-4`** | Ghi tạm `seg.npz` + `seg_meta.json` đúng 15 khóa rồi nạp ngược qua `clinic_case_import.attach_precomputed_segmentation` | `s2_4_contract_ok = true`, `meta_key_count = 15`, `allow_pickle=False`, `dtype=bool`, khớp từng voxel & `mask_sha256` & giá trị 15 khóa |
| **7. Kiểm hủy (`--check-cancel`)** | Kích hoạt hủy giữa chừng sau `1 s`, đo thời gian dừng và số PID còn bám GPU (`nvidia-smi`) | Bắt đúng `SegmentationCancelled` trong `< 5 s`, đo được `orphan_pids_count = 0` (fail-closed nếu `nvidia-smi` không khả dụng) |
| **8. Kiểm sạch PHI/Path** | Chạy bộ lọc chống rò đường dẫn/tên máy/PHI trước khi ghi nguyên tử (atomic replace) ra `--out` | `zero_phi_and_path_leaks = true`, mã thoát `0` |

---

## 4. Đọc kết quả & xử lý lỗi thường gặp

- **Mã thoát `0` và `OVERALL: PASS`:** Đạt đầy đủ tiêu chí kỹ thuật DoD #2 cho ca vừa chạy. Hai file `logs\rtx_ai_seg_report_lower.json` và `logs\rtx_ai_seg_report_upper.json` hoàn toàn không chứa PHI hay đường dẫn cá nhân — có thể gửi lại để chốt nghiệm thu DoD #2.
- **Mã thoát `1` (`FAIL`) hoặc `2` (lỗi cổng scrub/đầu ra/tham số hoặc ngoại lệ ngoài dự kiến):** Xem dòng `Failed gates` trên màn hình hoặc khóa `checks` trong JSON:

| Cờ / Mã lỗi | Nguyên nhân | Cách khắc phục |
|---|---|---|
| `NON_WINDOWS_DEV` | Đang chạy trên macOS/Linux | Chuyển sang máy trạm Windows RTX để chạy lại |
| `UTF8_MODE_DISABLED` | Quên cờ `-X utf8` | Chạy đúng bằng `.\.venv\Scripts\python.exe -X utf8 ...` |
| `REJECTED_WINDOWS_BATCH_PREDICTOR` | Chỉ có `nnUNetv2_predict.cmd`/`.bat` (bị chặn theo CVE-2024-24576) | Cài lại `nnunetv2` trong `ImplantVN_seg\venv` bằng `setup_windows_nnunet_gpu.ps1` để tạo `nnUNetv2_predict.exe` |
| `WEIGHTS_UNPINNED` | Chưa có file ghim hash `config/models/dentalsegmentator_v100.json` | Kiểm tra nhánh có manifest SHA-256 đã ghim từ Zenodo `10829675` (hoặc truyền `--weights-manifest`); file JSON vẫn ghi rõ SHA-256 thật đã tính được của 3 file trên máy |
| `WEIGHTS_MISMATCH` | File weights bị lỗi tải hoặc sai phiên bản | Tải lại đúng bản Zenodo `10829675` và giải nén sạch vào `nnUNet_results` |
| `WEIGHTS_SYMLINK_REJECTED` / `SEG_HOME_SYMLINK_OR_REPARSE_REJECTED` | Đường dẫn chứa symlink/junction (ví dụ OneDrive) | Đặt `ImplantVN_seg` trực tiếp tại thư mục cục bộ thật như `C:\Users\<Ten>\ImplantVN_seg` hoặc `C:\ImplantVN_seg` |
| `REQUIRE_GPU_FAILED` | Chạy bằng CPU hoặc OOM rơi về CPU | Đóng ứng dụng chiếm VRAM khác, kiểm tra `nvidia-smi` và bản PyTorch CUDA (`cu124`/`cu121`) trong `ImplantVN_seg\venv` |
| `INPUT_PREP_RealSampleError` | Chưa dựng bundle `real_lower`/`real_upper` | Chạy `.\.venv\Scripts\python.exe -X utf8 scripts\build_real_sample_bundles.py` hoặc đặt `IMPLANTVN_DEMO_BUNDLE_DIR` |
