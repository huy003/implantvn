"""Create a clean git archive snapshot of tracked ImplantVN source files."""

from __future__ import annotations

import argparse
import hashlib
import os
import subprocess
import sys
from pathlib import Path


def _run_git(args: list[str], repo_root: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *args],
        cwd=str(repo_root),
        env={**os.environ, "PYTHONUTF8": "1"},
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=60,
        check=False,
    )


def create_snapshot(repo_root: Path, out: Path | None = None, ref: str = "HEAD") -> dict[str, str]:
    """Archive tracked files at ``ref`` into ``implantvn-<short_commit>.zip``."""
    repo_root = repo_root.resolve()

    full_proc = _run_git(["rev-parse", "--verify", f"{ref}^{{commit}}"], repo_root)
    if full_proc.returncode != 0:
        raise RuntimeError(
            f"Invalid git ref '{ref}' in {repo_root}: {full_proc.stderr.strip()}"
        )
    full_commit = full_proc.stdout.strip()

    short_proc = _run_git(["rev-parse", "--short", full_commit], repo_root)
    if short_proc.returncode != 0:
        raise RuntimeError(f"Failed to resolve short commit: {short_proc.stderr.strip()}")
    short_commit = short_proc.stdout.strip()

    default_filename = f"implantvn-{short_commit}.zip"
    if out is None:
        zip_path = repo_root / default_filename
    elif out.suffix.lower() == ".zip":
        zip_path = out
    else:
        zip_path = out / default_filename

    zip_path.parent.mkdir(parents=True, exist_ok=True)

    archive_proc = _run_git(
        [
            "archive",
            "--format=zip",
            f"--prefix=implantvn-{short_commit}/",
            f"--output={zip_path}",
            full_commit,
        ],
        repo_root,
    )
    if archive_proc.returncode != 0:
        raise RuntimeError(f"git archive failed: {archive_proc.stderr.strip()}")

    sha256 = hashlib.sha256(zip_path.read_bytes()).hexdigest()
    return {
        "zip_path": str(zip_path),
        "commit": full_commit,
        "short_commit": short_commit,
        "sha256": sha256,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    default_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(
        description="Create a clean source snapshot zip using git archive."
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output directory or .zip file path (default: repo root).",
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=default_root,
        help="Repository root directory.",
    )
    parser.add_argument(
        "--ref",
        default="HEAD",
        help="Git ref to archive (default: HEAD).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        info = create_snapshot(repo_root=args.repo_root, out=args.out, ref=args.ref)
    except RuntimeError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(f"Output: {info['zip_path']}")
    print(f"Commit: {info['commit']} ({info['short_commit']})")
    print(f"SHA256: {info['sha256']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
