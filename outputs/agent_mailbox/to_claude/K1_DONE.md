# K1 DONE — DICOM ingestion (synthetic; chưa Windows, chưa ca thật)
Nhánh wp/K1. Sửa: ivn/geom/dicom_io.py, dicom_write.py (chỉ thêm write_multiframe_ct), pipeline.py; test mới tests/geom/test_dicom_ingest_k1.py (27); docs/knowledge/K1.md (7 câu).
- Mọi lỗi đọc -> IngestError (tag thiếu, pixel_array, codec: nêu Transfer Syntax + gói cần cài, không tự cài).
- Bỏ qua DICOMDIR/SR/PR/PDF/non-DICOM, ghi provenance["skipped_files"]; list_series() + load_series(series_uid=); >1 series không chọn -> IngestError liệt kê.
- Kiểm Image Pixel, MONOCHROME1 (bù miền lưu trữ), rescale từng lát, intensity_unit HU/unknown + căn cứ.
- Multi-frame (Functional Groups) khớp bản nhiều file 1e-6; gantry tilt từ chối kèm góc.
- run_case: StandinRefusedError nếu không có dấu phantom, trừ allow_threshold_standin=True; test/script cũ không cần sửa.
- Quét đệ quy thư mục (mới); SOP class chỉ CT/Enhanced CT/Legacy CT.
- Benchmark 400x256²: 0.167->0.253 s (py3.14/pydicom3), 0.223->0.348 s (py3.9/pydicom2.4.4).
- Pytest: test mới + tests/geom pass trên cả hai môi trường; xem K1.md §6-7 cho giới hạn.
- Cần Lead: xác nhận quét đệ quy và danh sách SOP class; tên file trong skipped_files là PHI tiềm năng.
