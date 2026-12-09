"""WP K1 — DICOM ingestion: tests trên dữ liệu SYNTHETIC với đáp án giải tích/đối chiếu hai đường đọc."""
import time
import uuid

import numpy as np
import pydicom
import pytest
from pydicom.dataset import Dataset, FileMetaDataset
from pydicom.uid import CTImageStorage, ExplicitVRLittleEndian, JPEG2000Lossless, generate_uid

from ivn.geom import phantom as P
from ivn.geom.dicom_io import IngestError, SeriesInfo, list_series, load_series
from ivn.geom.dicom_write import write_dicom, write_multiframe_ct
from ivn.geom.pipeline import StandinRefusedError, run_case

ROT = np.array([[0.8, 0.6, 0.0], [-0.6, 0.8, 0.0], [0.0, 0.0, 1.0]])
IOP = (0.8, 0.6, 0.0, 0.0, 0.0, -1.0)   # oblique + trục dọc đảo


def _stored(n=6, rows=7, cols=9, seed=0, lo=0, hi=3000):
    return np.random.default_rng(seed).integers(lo, hi, (n, rows, cols)).astype(np.int16)


def _positions(n, iop, origin=(10.0, -5.0, 3.0), dz=0.5):
    nrm = np.cross(iop[:3], iop[3:])
    return [np.array(origin) + k * dz * nrm for k in range(n)]


def _ds(stored2d, pos, iop, ps, *, uid, study, foru, slope=1.0, icpt=0.0, rtype="HU", photometric="MONOCHROME2",
        signed=True, bits_stored=16, modality="CT", desc="TEST", sop=CTImageStorage, inst=1, synthetic=False):
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = sop
    meta.MediaStorageSOPInstanceUID = generate_uid()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds = Dataset()
    ds.file_meta = meta
    ds.SOPClassUID, ds.SOPInstanceUID = sop, meta.MediaStorageSOPInstanceUID
    ds.Modality = modality
    ds.PatientName, ds.PatientID = "TEST^SYNTH", "IVN-SYNTH-001" if synthetic else "T-1"
    ds.StudyInstanceUID, ds.SeriesInstanceUID, ds.FrameOfReferenceUID = study, uid, foru
    ds.SeriesDescription = ("SYNTHETIC PHANTOM - NOT PATIENT DATA" if synthetic else desc)
    ds.InstanceNumber = inst
    ds.ImageOrientationPatient = [float(v) for v in iop]
    ds.ImagePositionPatient = [float(v) for v in pos]
    ds.PixelSpacing = [float(ps[0]), float(ps[1])]
    ds.SliceThickness = 0.5
    ds.Rows, ds.Columns = stored2d.shape
    ds.SamplesPerPixel, ds.PhotometricInterpretation = 1, photometric
    ds.BitsAllocated, ds.BitsStored, ds.HighBit = 16, bits_stored, bits_stored - 1
    ds.PixelRepresentation = 1 if signed else 0
    if slope is not None:
        ds.RescaleSlope, ds.RescaleIntercept = slope, icpt
        if rtype is not None:
            ds.RescaleType = rtype
    ds.PixelData = np.ascontiguousarray(stored2d).tobytes()
    return ds


def write_series(folder, stored, *, iop=(1, 0, 0, 0, 1, 0), ps=(0.3, 0.25), dz=0.5, slopes=None, icpts=None,
                 uid=None, name_tag="", **kw):
    from pathlib import Path
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    uid, study, foru = uid or generate_uid(), generate_uid(), generate_uid()
    n = len(stored)
    pos = _positions(n, iop, dz=dz)
    for k in range(n):
        ds = _ds(stored[k], pos[k], iop, ps, uid=uid, study=study, foru=foru,
                 slope=None if kw.get("no_rescale") else (slopes[k] if slopes is not None else 1.0),
                 icpt=icpts[k] if icpts is not None else 0.0, inst=n - k,
                 **{a: b for a, b in kw.items() if a != "no_rescale"})
        write_dicom(folder / f"{name_tag}{uuid.uuid4().hex}.dcm", ds)
    return uid, pos


# --- 2. bỏ qua file không phải ảnh ------------------------------------------
def _nonimage(path, sop, with_meta=True):
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = sop
    meta.MediaStorageSOPInstanceUID = generate_uid()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds = Dataset()
    ds.file_meta = meta
    ds.SOPClassUID, ds.SOPInstanceUID = sop, meta.MediaStorageSOPInstanceUID
    ds.PatientID = "X"
    write_dicom(path, ds)


def test_skips_dicomdir_sr_pr_pdf_dsstore_txt_and_records_reasons(tmp_path):
    st = _stored()
    write_series(tmp_path, st)
    _nonimage(tmp_path / "DICOMDIR", "1.2.840.10008.1.3.10")
    _nonimage(tmp_path / "sr", "1.2.840.10008.5.1.4.1.1.88.11")
    _nonimage(tmp_path / "pr", "1.2.840.10008.5.1.4.1.1.11.1")
    _nonimage(tmp_path / "doc", "1.2.840.10008.5.1.4.1.1.104.1")
    (tmp_path / ".DS_Store").write_bytes(b"\x00\x00\x00\x01Bud1" + bytes(200))
    (tmp_path / "ghi_chu.txt").write_text("hello", encoding="utf-8")
    (tmp_path / "rong").write_bytes(b"")
    vol = load_series(tmp_path)
    assert vol.data.shape == st.shape
    import hashlib
    sk = {s["path_sha256"]: s for s in vol.provenance["skipped_files"]}
    assert len(sk) == 7 and all(set(s) == {"index", "ext", "path_sha256", "reason"} for s in sk.values())
    h = lambda n: hashlib.sha256(n.encode()).hexdigest()  # noqa: E731
    assert "DICOMDIR" in sk[h("DICOMDIR")]["reason"] and "Structured Report" in sk[h("sr")]["reason"]
    assert "Presentation" in sk[h("pr")]["reason"]
    assert "tệp ẩn" in sk[h(".DS_Store")]["reason"] and sk[h("ghi_chu.txt")]["ext"] == ".txt"
    assert "không phải file DICOM" in sk[h("rong")]["reason"]
    assert "ghi_chu" not in str(vol.provenance) and "DS_Store" not in str(vol.provenance)
    salted = load_series(tmp_path, salt=b"case-salt").provenance["skipped_files"]
    assert {s["path_sha256"] for s in salted}.isdisjoint(sk)
    assert vol.provenance["n_files_scanned"] == len(st) + 7


def test_corrupt_file_with_dicom_extension_fails_closed(tmp_path):
    write_series(tmp_path, _stored())
    (tmp_path / "hong.dcm").write_bytes(b"not dicom at all" * 20)
    with pytest.raises(IngestError, match=r"file#\d+\(\.dcm\)"):
        load_series(tmp_path)


def test_folder_without_images_lists_skip_reasons(tmp_path):
    _nonimage(tmp_path / "DICOMDIR", "1.2.840.10008.1.3.10")
    with pytest.raises(IngestError, match="DICOMDIR"):
        load_series(tmp_path)


def test_nested_directories_scanned_and_subdir_recorded(tmp_path):
    import hashlib
    st = _stored()
    write_series(tmp_path / "DICOM" / "S1", st)
    v = load_series(tmp_path)
    assert v.data.shape == st.shape
    assert v.provenance["series_subdirs"] == [{"is_root": False, "path_sha256": hashlib.sha256(b"DICOM/S1").hexdigest()}]
    assert "S1" not in str(v.provenance)


def _strip_preamble_and_meta(path):
    raw = path.read_bytes()
    meta_len = int.from_bytes(raw[140:144], "little")
    path.write_bytes(raw[144 + meta_len:])


def test_headerless_ct_slices_without_preamble_or_extension_are_loaded(tmp_path):
    st = _stored(6, seed=21)
    write_series(tmp_path, st, slopes=[2.0] * 6, icpts=[-10.0] * 6)
    files = sorted(tmp_path.iterdir())
    for k, f in enumerate(files):
        _strip_preamble_and_meta(f)
        f.rename(tmp_path / f"IM{k:04d}")
    (tmp_path / ".DS_Store").write_bytes(bytes(range(256)) * 4)
    v = load_series(tmp_path)
    assert v.data.shape == st.shape and v.provenance["headerless_files_accepted"] == 6
    assert np.allclose(v.data, st.astype(np.float32) * 2.0 - 10.0)
    assert len(v.provenance["skipped_files"]) == 1      # chỉ .DS_Store; không mất lát nào


# --- 2b. nhiều series --------------------------------------------------------
def test_two_series_list_choose_and_fail_closed_without_choice(tmp_path):
    a, b = _stored(6, seed=1), _stored(8, seed=2)
    ua, _ = write_series(tmp_path, a, desc="CBCT A")
    ub, _ = write_series(tmp_path, b, desc="CBCT B", ps=(0.4, 0.4))
    infos = list_series(tmp_path)
    assert all(isinstance(i, SeriesInfo) for i in infos)
    by = {i.uid: i for i in infos}
    assert by[ua].n_slices == 6 and by[ub].n_slices == 8
    assert by[ua].description == "CBCT A" and by[ua].modality == "CT" and (by[ua].rows, by[ua].columns) == (7, 9)
    with pytest.raises(IngestError) as ei:
        load_series(tmp_path)
    assert ua in str(ei.value) and ub in str(ei.value) and "series_uid" in str(ei.value)
    va, vb = load_series(tmp_path, series_uid=ua), load_series(tmp_path, series_uid=ub)
    assert va.data.shape[0] == 6 and vb.data.shape[0] == 8
    assert np.array_equal(va.data, a.astype(np.float32))
    assert vb.spacing[:2] == pytest.approx((0.4, 0.4))
    with pytest.raises(IngestError, match="series_uid"):
        load_series(tmp_path, series_uid="1.2.3")


# --- 3. Image Pixel / MONOCHROME1 / Rescale -----------------------------------
@pytest.mark.parametrize("signed,bits", [(True, 16), (False, 12), (True, 12)])
def test_monochrome1_values_not_inverted_only_flagged(tmp_path, signed, bits):
    """PS3.3 C.7.6.3.1.2: Photometric chỉ ảnh hưởng hiển thị; Modality LUT cho giá trị đo như nhau."""
    lo, hi = (-(1 << (bits - 1)), (1 << (bits - 1))) if signed else (0, 1 << bits)
    stored = np.random.default_rng(3).integers(lo, hi, (5, 6, 8)).astype(np.int16 if signed else np.uint16)
    slopes, icpts = [1.0, 2.0, 0.5, 1.0, 3.0], [-1024.0, 0.0, 10.0, 5.0, -7.0]
    write_series(tmp_path / "m2", stored, signed=signed, bits_stored=bits, slopes=slopes, icpts=icpts)
    write_series(tmp_path / "m1", stored, signed=signed, bits_stored=bits, slopes=slopes, icpts=icpts,
                 photometric="MONOCHROME1")
    v2, v1 = load_series(tmp_path / "m2"), load_series(tmp_path / "m1")
    assert np.array_equal(v1.data, v2.data)
    expect = stored.astype(np.float32) * np.array(slopes, np.float32)[:, None, None] + np.array(icpts, np.float32)[:, None, None]
    assert np.allclose(v1.data, expect, atol=1e-4)
    assert v1.provenance["display_inverted"] is True and v2.provenance["display_inverted"] is False
    assert v1.provenance["photometric_interpretation"] == "MONOCHROME1"


def test_unused_high_bits_are_ignored(tmp_path):
    logical = np.random.default_rng(4).integers(0, 4096, (4, 5, 5)).astype(np.uint16)
    dirty = logical | (np.random.default_rng(5).integers(0, 16, logical.shape).astype(np.uint16) << 12)
    write_series(tmp_path, dirty, signed=False, bits_stored=12)
    assert np.array_equal(load_series(tmp_path).data, logical.astype(np.float32))


def test_rescale_per_slice_and_unit_provenance(tmp_path):
    st = _stored(5, seed=7, lo=0, hi=2000)
    slopes, icpts = [1.0, 1.0, 2.0, 1.0, 0.5], [-1024.0, -1000.0, -1024.0, 0.0, -1024.0]
    write_series(tmp_path, st, slopes=slopes, icpts=icpts)
    v = load_series(tmp_path)
    for k in range(5):
        assert np.allclose(v.data[k], st[k] * slopes[k] + icpts[k])
    r = v.provenance["rescale"]
    assert r["varies_per_slice"] and r["slope_min"] == 0.5 and r["slope_max"] == 2.0 and r["rescale_type"] == ["HU"]
    assert v.provenance["intensity_unit"] == "HU"


@pytest.mark.parametrize("kw,unit", [
    (dict(rtype=None), "HU"),                      # CT + có Rescale, không RescaleType
    (dict(rtype="HU"), "HU"),
    (dict(rtype="US"), "unknown"),                 # RescaleType khác HU
    (dict(rtype="HU", modality="OT"), "unknown"),  # không phải CT
    (dict(no_rescale=True), "unknown"),            # thiếu Rescale
])
def test_intensity_unit_rule(tmp_path, kw, unit):
    write_series(tmp_path, _stored(), **kw)
    v = load_series(tmp_path)
    assert v.provenance["intensity_unit"] == unit and v.provenance["intensity_unit_basis"]
    if kw.get("no_rescale"):
        assert not v.provenance["rescale"]["present_on_all_slices"]
        assert np.array_equal(v.data, _stored().astype(np.float32))   # mặc định 1/0 nhưng được ghi nhận thiếu


def _mutate(tmp_path, fn):
    for f in tmp_path.iterdir():
        ds = pydicom.dcmread(f)
        fn(ds)
        write_dicom(f, ds)


def test_missing_tags_and_bad_pixel_module_raise_ingesterror(tmp_path):
    cases = {
        "PixelSpacing": lambda ds: delattr(ds, "PixelSpacing"),
        "ImagePositionPatient": lambda ds: delattr(ds, "ImagePositionPatient"),
        "ImageOrientationPatient": lambda ds: delattr(ds, "ImageOrientationPatient"),
        "PixelData": lambda ds: delattr(ds, "PixelData"),
        "SeriesInstanceUID": lambda ds: delattr(ds, "SeriesInstanceUID"),
        "Rows": lambda ds: delattr(ds, "Rows"),
        "SamplesPerPixel": lambda ds: setattr(ds, "SamplesPerPixel", 3),
        "PhotometricInterpretation": lambda ds: setattr(ds, "PhotometricInterpretation", "RGB"),
        "HighBit": lambda ds: setattr(ds, "HighBit", 7),
        "BitsAllocated": lambda ds: setattr(ds, "BitsAllocated", 32),
        "RescaleSlope": lambda ds: setattr(ds, "RescaleSlope", 0),
    }
    for i, (key, fn) in enumerate(cases.items()):
        d = tmp_path / f"c{i}"
        write_series(d, _stored(4))
        _mutate(d, fn)
        with pytest.raises(IngestError):
            load_series(d)


def test_pixel_length_mismatch_raises_ingesterror(tmp_path):
    write_series(tmp_path, _stored(4))
    _mutate(tmp_path, lambda ds: setattr(ds, "Rows", ds.Rows + 3))
    with pytest.raises(IngestError):
        load_series(tmp_path)


def test_modality_lut_sequence_rejected(tmp_path):
    write_series(tmp_path, _stored(4))

    def add(ds):
        it = Dataset()
        it.LUTDescriptor = [4, 0, 16]
        it.add_new(0x00283006, "US", [0, 1, 2, 3])
        ds.ModalityLUTSequence = [it]
    _mutate(tmp_path, add)
    with pytest.raises(IngestError, match="Modality LUT"):
        load_series(tmp_path)


# --- 4. multi-frame ---------------------------------------------------------
@pytest.mark.parametrize("per_frame_rescale", [False, True])
def test_multiframe_matches_multifile_affine_and_data(tmp_path, per_frame_rescale):
    n = 9
    st = _stored(n, 11, 13, seed=9, lo=-500, hi=2500)
    ps, dz = (0.31, 0.27), 0.45
    if per_frame_rescale:
        slopes, icpts = list(np.linspace(0.5, 2.0, n)), list(np.linspace(-1000, 200, n))
    else:
        slopes, icpts = [1.5] * n, [-1000.0] * n
    pos = _positions(n, IOP, dz=dz)
    write_series(tmp_path / "files", st, iop=IOP, ps=ps, dz=dz, slopes=slopes, icpts=icpts)
    (tmp_path / "mf").mkdir()
    sid = write_multiframe_ct(
        tmp_path / "mf" / "enh.dcm", st, positions=pos, orientation=IOP,
        pixel_spacing=ps, slice_thickness=dz,
        rescale_slope=slopes if per_frame_rescale else 1.5, rescale_intercept=icpts if per_frame_rescale else -1000.0,
        per_frame_rescale=per_frame_rescale)
    vf, vm = load_series(tmp_path / "files"), load_series(tmp_path / "mf")
    assert vm.series_uid == sid and vm.provenance["source_kind"] == "multi_frame" and vf.provenance["source_kind"] == "multi_file"
    assert np.allclose(vm.affine, vf.affine, atol=1e-6) and np.allclose(vm.spacing, vf.spacing, atol=1e-9)
    assert np.allclose(vm.data, vf.data, atol=1e-4)
    # đáp án giải tích: origin = IPP của frame đầu, trục k = pháp tuyến * dz
    assert np.allclose(vm.affine[:3, 3], pos[0], atol=1e-6)
    assert np.allclose(vm.affine[:3, 2], np.cross(IOP[:3], IOP[3:]) * dz, atol=1e-6)
    # file đơn cũng đọc được trực tiếp qua đường dẫn file
    assert np.allclose(load_series(tmp_path / "mf" / "enh.dcm").affine, vf.affine, atol=1e-6)


def test_multiframe_frames_out_of_order_are_sorted(tmp_path):
    n = 6
    st = _stored(n, seed=12)
    pos = _positions(n, (1, 0, 0, 0, 1, 0))
    perm = [3, 0, 5, 1, 4, 2]
    write_multiframe_ct(tmp_path / "e.dcm", st[perm], positions=[pos[i] for i in perm], pixel_spacing=(0.3, 0.3),
                        slice_thickness=0.5)
    v = load_series(tmp_path)
    assert np.array_equal(v.data, st.astype(np.float32))


def test_multiframe_insufficient_structure_fails_closed(tmp_path):
    n = 4
    st = _stored(n)
    pos = _positions(n, (1, 0, 0, 0, 1, 0))
    for i, fn in enumerate([
        lambda ds: delattr(ds, "PerFrameFunctionalGroupsSequence"),
        lambda ds: ds.PerFrameFunctionalGroupsSequence.pop(),
        lambda ds: delattr(ds.SharedFunctionalGroupsSequence[0], "PixelMeasuresSequence"),
        lambda ds: delattr(ds.SharedFunctionalGroupsSequence[0], "PlaneOrientationSequence"),
        lambda ds: delattr(ds.PerFrameFunctionalGroupsSequence[1], "PlanePositionSequence"),
    ]):
        d = tmp_path / f"m{i}"
        d.mkdir()
        write_multiframe_ct(d / "e.dcm", st, positions=pos)
        _mutate(d, fn)
        with pytest.raises(IngestError):
            load_series(d)


def test_multiframe_gantry_tilt_rejected(tmp_path):
    n = 6
    st = _stored(n)
    pos = [p + np.array([0, k * 0.5 * np.tan(np.radians(10)), 0]) for k, p in enumerate(_positions(n, (1, 0, 0, 0, 1, 0)))]
    write_multiframe_ct(tmp_path / "e.dcm", st, positions=pos)
    with pytest.raises(IngestError, match="gantry tilt"):
        load_series(tmp_path)


# --- 5. gantry tilt ---------------------------------------------------------
def test_gantry_tilt_rejected_with_angle(tmp_path):
    st = _stored(8)
    write_series(tmp_path, st)
    ang = np.radians(15.0)
    files = sorted(tmp_path.iterdir())
    for f in files:
        ds = pydicom.dcmread(f)
        z = float(ds.ImagePositionPatient[2])
        ds.ImagePositionPatient = [ds.ImagePositionPatient[0], float(ds.ImagePositionPatient[1]) + z * np.tan(ang), z]
        write_dicom(f, ds)
    with pytest.raises(IngestError, match="gantry tilt") as ei:
        load_series(tmp_path)
    assert "15.0" in str(ei.value) or "14.9" in str(ei.value) or "15.1" in str(ei.value)


# --- compressed transfer syntax không có codec --------------------------------
def test_compressed_transfer_syntax_without_codec_is_ingesterror(tmp_path):
    from pydicom.encaps import encapsulate
    ds = _ds(_stored(1)[0], (0, 0, 0), (1, 0, 0, 0, 1, 0), (0.3, 0.3), uid=generate_uid(), study=generate_uid(), foru=generate_uid())
    ds.file_meta.TransferSyntaxUID = JPEG2000Lossless
    ds.PixelData = encapsulate([b"\xff\x4f\xff\x51" + bytes(40)])
    ds["PixelData"].VR = "OB"
    ds["PixelData"].is_undefined_length = True
    import copy
    ds2 = copy.deepcopy(ds)
    ds2.SOPInstanceUID = generate_uid()
    ds2.ImagePositionPatient = [0, 0, 0.5]
    ds2["PixelData"].is_undefined_length = True
    write_dicom(tmp_path / "a.dcm", ds)
    write_dicom(tmp_path / "b.dcm", ds2)
    with pytest.raises(IngestError, match=r"Transfer Syntax.*JPEG 2000") as ei:
        load_series(tmp_path)
    assert "không tự cài" in str(ei.value)


# --- 6. run_case fail closed ------------------------------------------------
@pytest.fixture(scope="module")
def phantom_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("k1ph")
    P.write_phantom(d)
    return d


def test_run_case_accepts_synthetic_marker_and_refuses_unmarked(phantom_dir, tmp_path):
    cfg = dict(min_wall_mm=1.5, error_budget_mm=1.0)
    ok = run_case(phantom_dir, **cfg)
    assert ok["data_kind"] == "SYNTHETIC_PHANTOM" and ok["_ingest_provenance"]["synthetic_marker"] is True
    for f in phantom_dir.iterdir():
        ds = pydicom.dcmread(f)
        ds.PatientID = "REAL-LOOKING-1"
        write_dicom(tmp_path / f.name, ds)
    with pytest.raises(StandinRefusedError, match="allow_threshold_standin"):
        run_case(tmp_path, **cfg)
    forced = run_case(tmp_path, allow_threshold_standin=True, **cfg)
    assert forced["data_kind"] == "UNVERIFIED_THRESHOLD_STANDIN"
    assert np.array_equal(forced["_masks"]["vol"].data, ok["_masks"]["vol"].data)


# --- benchmark (số liệu trong docs/knowledge/K1.md) -----------------------------
def test_load_400_slices_256_is_fast(tmp_path):
    st = np.random.default_rng(0).integers(0, 3000, (400, 256, 256)).astype(np.int16)
    write_series(tmp_path, st, slopes=[1.0] * 400, icpts=[-1024.0] * 400)
    t = time.perf_counter()
    v = load_series(tmp_path)
    dt = time.perf_counter() - t
    assert v.data.shape == (400, 256, 256)
    assert dt < 10.0, f"nạp 400 lát quá chậm: {dt:.2f}s"


# --- vòng sửa K1R ------------------------------------------------------------
def _write_headerless(ds, path, *, implicit, little):
    from pydicom.filebase import DicomBytesIO
    b = DicomBytesIO()
    b.is_little_endian, b.is_implicit_VR = little, implicit
    d = Dataset()
    for e in ds:
        d.add(e)
    d.is_little_endian, d.is_implicit_VR = little, implicit
    pydicom.filewriter.write_dataset(b, d)
    path.write_bytes(b.getvalue())


def _headerless_dir(src_dir, dst_dir, *, implicit, little):
    dst_dir.mkdir(parents=True, exist_ok=True)
    for k, f in enumerate(sorted(src_dir.iterdir())):
        _write_headerless(pydicom.dcmread(f), dst_dir / f"IM{k:04d}", implicit=implicit, little=little)


@pytest.mark.parametrize("implicit", [False, True])
def test_h1_headerless_little_endian_explicit_and_implicit_accepted(tmp_path, implicit):
    st = _stored(6, seed=31)
    write_series(tmp_path / "src", st)
    _headerless_dir(tmp_path / "src", tmp_path / "h", implicit=implicit, little=True)
    v = load_series(tmp_path / "h")
    assert np.array_equal(v.data, st.astype(np.float32)) and v.provenance["headerless_files_accepted"] == 6


def test_h1_headerless_big_endian_rejected_not_silently_wrong(tmp_path):
    write_series(tmp_path / "src", _stored(6, seed=32))
    _headerless_dir(tmp_path / "src", tmp_path / "be", implicit=False, little=False)
    with pytest.raises(IngestError, match="File Meta"):
        load_series(tmp_path / "be")


def test_h1_headerless_truncated_pixeldata_rejected(tmp_path):
    write_series(tmp_path / "src", _stored(4, seed=33))
    _headerless_dir(tmp_path / "src", tmp_path / "h", implicit=False, little=True)
    f = sorted((tmp_path / "h").iterdir())[1]
    f.write_bytes(f.read_bytes()[:-10])
    with pytest.raises(IngestError):
        load_series(tmp_path / "h")


@pytest.mark.skipif(not hasattr(__import__("os"), "geteuid") or __import__("os").geteuid() == 0, reason="cần POSIX không phải root")
def test_m1_os_errors_do_not_leak_paths(tmp_path):
    import os
    d = tmp_path / "Nguyen_Van_A_19800101"
    write_series(d, _stored(4))
    f = sorted(d.iterdir())[1]
    os.chmod(f, 0)
    try:
        for fn in (lambda: load_series(d), lambda: list_series(d)):
            with pytest.raises(IngestError) as ei:
                fn()
            m = str(ei.value)
            assert "Nguyen" not in m and str(tmp_path) not in m and f.name not in m and "errno" in m
        with pytest.raises(IngestError) as ei:
            load_series(tmp_path / "Nguyen_Van_A_nonexistent")
        assert "Nguyen" not in str(ei.value)
    finally:
        os.chmod(f, 0o644)


def test_m2_ext_whitelist_and_no_name_fragments(tmp_path):
    write_series(tmp_path, _stored(4))
    for n in ("Nguyen.Van.A", "BN.Tran.1980", "x.report", "ghi_chu.txt"):
        (tmp_path / n).write_bytes(b"junk" * 50)
    v = load_series(tmp_path)
    exts = sorted(s["ext"] for s in v.provenance["skipped_files"])
    assert exts == [".txt", "other", "other", "other"]
    assert not any(x in str(v.provenance) for x in ("Nguyen", "1980", "Tran", ".a'", "report"))


def test_m4_skipped_file_with_same_series_uid_fails_closed(tmp_path):
    st = _stored(6, seed=41)
    uid, pos = write_series(tmp_path, st)
    # lát thứ 7 là Secondary Capture cùng SeriesInstanceUID: bị bỏ qua theo SOP class -> không được âm thầm ngắn volume
    ds = _ds(st[0], pos[-1] + 0.5, (1, 0, 0, 0, 1, 0), (0.3, 0.25), uid=uid, study=generate_uid(), foru=generate_uid(),
             sop="1.2.840.10008.5.1.4.1.1.7")
    write_dicom(tmp_path / "sc.dcm", ds)
    with pytest.raises(IngestError, match="cùng SeriesInstanceUID"):
        load_series(tmp_path)
    # file không preamble/không đuôi nhưng hỏng pixel không được bỏ qua âm thầm: đã có test H1; file lạ UID khác thì được bỏ qua
    other = _ds(st[0], pos[-1] + 0.5, (1, 0, 0, 0, 1, 0), (0.3, 0.25), uid=generate_uid(), study=generate_uid(),
                foru=generate_uid(), sop="1.2.840.10008.5.1.4.1.1.7")
    write_dicom(tmp_path / "sc.dcm", other)
    assert load_series(tmp_path).data.shape[0] == 6


def test_l1_hidden_and_appledouble_skipped_consistently(tmp_path):
    write_series(tmp_path, _stored(4))
    (tmp_path / "._abc.dcm").write_bytes(b"\x00\x05\x16\x07" + bytes(100))     # AppleDouble đuôi .dcm
    (tmp_path / "ad_noext").write_bytes(b"\x00\x05\x16\x07" + bytes(100))     # AppleDouble không tên ẩn
    (tmp_path / ".hidden").write_bytes(b"xx")
    v = load_series(tmp_path)
    reasons = sorted(s["reason"] for s in v.provenance["skipped_files"])
    assert len(reasons) == 3 and sum("AppleDouble" in r for r in reasons) == 3


def test_l2_standin_marks_case_and_schema_and_passes_salt(phantom_dir, tmp_path):
    from ivn.schema_validate import SchemaValidationError  # noqa: F401  (đảm bảo module import được)
    import json
    from pathlib import Path
    cfg = dict(min_wall_mm=1.5, error_budget_mm=1.0)
    for f in phantom_dir.iterdir():
        ds = pydicom.dcmread(f)
        ds.PatientID = "X"
        write_dicom(tmp_path / f.name, ds)
    (tmp_path / "note.txt").write_text("x", encoding="utf-8")
    r = run_case(tmp_path, allow_threshold_standin=True, salt=b"s1", **cfg)
    assert r["data_kind"] == "UNVERIFIED_THRESHOLD_STANDIN" and "UNVERIFIED" in r["case_id"]
    assert r["segmentation"]["review_status"] == "UNVERIFIED_THRESHOLD_STANDIN"
    import hashlib, hmac
    got = r["_ingest_provenance"]["skipped_files"][0]["path_sha256"]
    assert got == hmac.new(b"s1", b"note.txt", hashlib.sha256).hexdigest()
    schema = json.loads((Path(__file__).resolve().parents[2] / "ivn" / "schema" / "case.schema.json").read_text(encoding="utf-8"))
    assert "UNVERIFIED_THRESHOLD_STANDIN" in schema["properties"]["data_kind"]["enum"]
