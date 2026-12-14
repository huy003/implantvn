"""Ghep anh walkthrough (scripts/slicer_demo_walkthrough.py) thanh mp4 H.264 bang ffmpeg + Pillow.

    python scripts/build_demo_video.py [--frames outputs/demo_video/frames] \
        [--out outputs/demo_video/implantvn_demo_r46_r16.mp4]

Chu thich tieng Viet duoc ve bang Pillow (ffmpeg ban hien tai khong co drawtext).
Phantom tong hop - khong dung lam sang.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(REPO_ROOT / "slicer" / "ImplantVN"), str(REPO_ROOT)]

FFMPEG = os.environ.get("FFMPEG_BIN") or shutil.which("ffmpeg") or "ffmpeg"
W, H = 1920, 1080
SHOT_H = 690
BANNER = "PHANTOM TỔNG HỢP — KHÔNG DÙNG LÂM SÀNG"
MAX_FILE_MB = 50


def _font(size: int, bold: bool = False):
    import matplotlib
    from PIL import ImageFont

    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    return ImageFont.truetype(str(Path(matplotlib.get_data_path()) / "fonts" / "ttf" / name), size)


def _wrap(draw, text: str, font, width: int):
    words, lines, cur = text.split(" "), [], ""
    for w in words:
        trial = (cur + " " + w).strip()
        if draw.textlength(trial, font=font) <= width:
            cur = trial
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines


def _caption_title(item: dict, steps) -> str:
    case = str(item["case"]).upper()
    if item["kind"] == "loaded":
        return f"Ca {case} — nạp ca demo phantom"
    if item["kind"] == "rotate":
        return f"Ca {case} — xoay 3D quanh implant (mão, IOS, xương, trụ, trục)"
    spec = steps[int(item["step"]) - 1]
    suffix = " — đã duyệt (kịch bản demo)" if item["kind"] == "approved" else ""
    return f"Ca {case} — Bước {spec.index}: {spec.title_vi}{suffix}"


def _compose(item: dict, frames_dir: Path, steps, bundle_lines, out_path: Path) -> None:
    from PIL import Image, ImageDraw

    if item["kind"] == "rotate":
        bundle_lines = ["Mão ảo, mesh IOS, xương (làm mờ), trụ implant và trục implant."]

    canvas = Image.new("RGB", (W, H), (24, 24, 28))
    shot = Image.open(frames_dir / item["file"]).convert("RGB")
    box_h = SHOT_H
    scale = min(W / shot.width, box_h / shot.height)
    shot = shot.resize((int(shot.width * scale), int(shot.height * scale)), Image.LANCZOS)
    canvas.paste(shot, ((W - shot.width) // 2, (box_h - shot.height) // 2))
    d = ImageDraw.Draw(canvas)
    y = box_h
    d.rectangle([0, y, W, y + 46], fill=(185, 28, 28))
    d.text((24, y + 5), BANNER, font=_font(32, True), fill=(255, 255, 255))
    y += 56
    d.text((24, y), _caption_title(item, steps), font=_font(34, True), fill=(255, 255, 255))
    y += 50
    f = _font(22)
    max_lines = 7
    lines = []
    for raw in bundle_lines:
        if raw.strip() == BANNER:
            continue
        lines.extend(_wrap(d, raw, f, W - 48))
    for ln in lines[:max_lines]:
        d.text((24, y), ln, font=f, fill=(230, 230, 230))
        y += 28
    if len(lines) > max_lines:
        d.text((24, y), "…", font=f, fill=(230, 230, 230))
    canvas.save(out_path)


def build(frames_dir: Path, out_mp4: Path) -> Path:
    from ImplantVNLib.logic.workflow_gate import STEPS

    items = json.loads((frames_dir / "manifest.json").read_text(encoding="utf-8"))
    comp_dir = frames_dir.parent / "composed"
    comp_dir.mkdir(parents=True, exist_ok=True)
    for old in comp_dir.glob("*.png"):
        old.unlink()
    concat = []
    for it in items:
        out = comp_dir / it["file"]
        _compose(it, frames_dir, STEPS, it["lines"], out)
        concat.append(f"file '{out.as_posix()}'\nduration {it['seconds']:.6f}")
    concat.append(f"file '{(comp_dir / items[-1]['file']).as_posix()}'")  # concat demuxer: lặp frame cuối
    lst = comp_dir / "list.txt"
    lst.write_text("\n".join(concat) + "\n", encoding="utf-8")
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [FFMPEG, "-y", "-hide_banner", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(lst),
         "-vf", "fps=24,format=yuv420p", "-c:v", "libx264", "-crf", "23", "-preset", "medium",
         "-movflags", "+faststart", str(out_mp4)],
        env={**os.environ, "PYTHONUTF8": "1"},
        check=True,
    )
    size_mb = out_mp4.stat().st_size / 1e6
    if size_mb > MAX_FILE_MB:
        raise RuntimeError(f"mp4 {size_mb:.1f} MB vượt {MAX_FILE_MB} MB")
    return out_mp4


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--frames", type=Path, default=REPO_ROOT / "outputs" / "demo_video" / "frames")
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "outputs" / "demo_video" / "implantvn_demo_r46_r16.mp4")
    args = ap.parse_args(list(argv) if argv is not None else None)
    path = build(args.frames, args.out)
    print(f"OK: {path} ({path.stat().st_size / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
