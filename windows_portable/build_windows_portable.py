#!/usr/bin/env python3
"""Build the self-contained Windows x64 portable Milltron package.

The resulting archive contains the official Python 3.12 embeddable
distribution, CPython-3.12 Windows wheels (PyTorch CPU, tokenizers, numpy and
their dependencies), the MSVC runtime DLLs, and the Milltron runtime files.
It does not need an installed Python or network access on the target machine.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
BUNDLE_NAME = "Milltron-50M-1.1-test-windows-x64"
PYTHON_VERSION = "3.12.10"
PYTHON_EMBED_URL = (
    f"https://www.python.org/ftp/python/{PYTHON_VERSION}/"
    f"python-{PYTHON_VERSION}-embed-amd64.zip"
)
TORCH_VERSION = "2.16.0"
TOKENIZERS_VERSION = "0.22.2"
NUMPY_VERSION = "2.5.5"
MSVC_RUNTIME_VERSION = "14.51.36231"


def _print(message: str) -> None:
    print(f"[windows-portable] {message}", flush=True)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _download(url: str, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and target.stat().st_size > 0:
        _print(f"reusing {target.name} ({target.stat().st_size / 1e6:.1f} MB)")
        return
    _print(f"downloading {url}")
    request = urllib.request.Request(url, headers={"User-Agent": "Milltron-release-builder"})
    with urllib.request.urlopen(request, timeout=120) as response, target.open("wb") as out:
        shutil.copyfileobj(response, out)
    _print(f"downloaded {target.name} ({target.stat().st_size / 1e6:.1f} MB)")


def _download_wheels(wheel_dir: Path) -> None:
    if any(wheel_dir.glob("*.whl")):
        _print(f"reusing wheels in {wheel_dir}")
        return
    cmd = [
        sys.executable,
        "-m",
        "pip",
        "download",
        "--dest",
        str(wheel_dir),
        "--only-binary=:all:",
        "--platform",
        "win_amd64",
        "--python-version",
        "3.12",
        "--implementation",
        "cp",
        "--abi",
        "cp312",
        "--index-url",
        "https://download.pytorch.org/whl/cpu",
        "--extra-index-url",
        "https://pypi.org/simple",
        f"torch=={TORCH_VERSION}",
        f"tokenizers=={TOKENIZERS_VERSION}",
        f"numpy=={NUMPY_VERSION}",
        f"msvc-runtime=={MSVC_RUNTIME_VERSION}",
    ]
    _print("downloading Windows wheels via pip")
    subprocess.run(cmd, check=True)


def _extract_wheel(wheel: Path, python_dir: Path, site_packages: Path) -> None:
    """Install a wheel into the embedded layout, including .data/data files."""

    with zipfile.ZipFile(wheel) as archive:
        for info in archive.infolist():
            if info.is_dir():
                continue
            parts = PurePosixPath(info.filename).parts
            if not parts or ".." in parts:
                continue
            if parts[0].endswith(".data") and len(parts) >= 3:
                kind = parts[1]
                rest = parts[2:]
                if kind == "data":
                    # Windows' msvc-runtime wheel keeps its DLLs under
                    # .data/data and Scripts/.  Copy them beside python.exe;
                    # the loader finds them there.
                    if rest and rest[0].lower() == "scripts":
                        continue
                    destination_root = python_dir
                elif kind in {"purelib", "platlib"}:
                    destination_root = site_packages
                else:
                    continue
            else:
                destination_root = site_packages
                rest = parts

            destination = destination_root.joinpath(*rest)
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(archive.read(info))


def _copy_payload(stage: Path) -> None:
    ignore = shutil.ignore_patterns("__pycache__", "*.pyc", ".DS_Store")
    for directory in ("chatlm", "configs"):
        shutil.copytree(ROOT / directory, stage / directory, ignore=ignore)

    # Keep the small evaluation reports in the package as evidence, without
    # dragging in the local/ignored legacy report directory.
    (stage / "reports").mkdir(parents=True, exist_ok=True)
    for report in sorted((ROOT / "reports").glob("*.json")):
        shutil.copy2(report, stage / "reports" / report.name)

    for relative in (
        "README.md",
        "RELEASE_NOTES.md",
        "LICENSE",
        "requirements.txt",
        "pyproject.toml",
        "data/eval_cases.jsonl",
        "data/eval_memory.jsonl",
        "checkpoints/milltron-50m-v1-test.best.pt",
    ):
        source = ROOT / relative
        destination = stage / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)

    shutil.copy2(
        ROOT / "windows_portable" / "README-WINDOWS.txt",
        stage / "README-WINDOWS.txt",
    )
    bat_text = (ROOT / "windows_portable" / "start_milltron.bat").read_text(
        encoding="utf-8"
    )
    (stage / "start_milltron.bat").parent.mkdir(parents=True, exist_ok=True)
    with (stage / "start_milltron.bat").open(
        "w", encoding="utf-8", newline="\r\n"
    ) as handle:
        handle.write(bat_text.replace("\r\n", "\n"))


def _write_manifest(stage: Path, wheel_files: list[Path]) -> None:
    manifest = stage / "BUNDLE_MANIFEST.txt"
    lines = [
        "Milltron-50M-1.1-test Windows x64 portable bundle",
        f"Python embeddable: {PYTHON_VERSION} (win_amd64)",
        f"torch: {TORCH_VERSION}+cpu",
        f"tokenizers: {TOKENIZERS_VERSION}",
        f"numpy: {NUMPY_VERSION}",
        f"msvc-runtime: {MSVC_RUNTIME_VERSION}",
        "Requested wheels:",
    ]
    lines += [f"  {w.name}  sha256={_sha256(w)}" for w in sorted(wheel_files)]
    manifest.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="dist", help="directory for the zip asset")
    parser.add_argument(
        "--work",
        default=None,
        help="optional reusable download/build directory (default: tempdir)",
    )
    args = parser.parse_args()

    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    work = Path(args.work).resolve() if args.work else (out_dir / "_build")
    wheels_dir = work / "wheels"
    wheels_dir.mkdir(parents=True, exist_ok=True)
    python_zip = work / "python-embed.zip"

    _download(PYTHON_EMBED_URL, python_zip)
    _download_wheels(wheels_dir)
    wheel_files = sorted(wheels_dir.glob("*.whl"))
    if not wheel_files:
        raise RuntimeError("no wheel files were downloaded")

    stage_parent = work / "stage"
    if stage_parent.exists():
        shutil.rmtree(stage_parent)
    stage = stage_parent / BUNDLE_NAME
    python_dir = stage / "python"
    site_packages = python_dir / "Lib" / "site-packages"
    site_packages.mkdir(parents=True, exist_ok=True)

    _print("extracting embedded Python")
    with zipfile.ZipFile(python_zip) as archive:
        archive.extractall(python_dir)

    # The embeddable distribution ignores site-packages and its own directory
    # is python/.  Add site-packages and the bundle root, then enable site.
    pth = python_dir / "python312._pth"
    pth.write_text(
        "python312.zip\n.\nLib\\site-packages\n..\nimport site\n",
        encoding="ascii",
        newline="\n",
    )

    _print(f"extracting {len(wheel_files)} wheels into the embedded Python")
    for wheel in wheel_files:
        _extract_wheel(wheel, python_dir, site_packages)

    _print("copying Milltron payload")
    _copy_payload(stage)
    _write_manifest(stage, wheel_files)

    total_files = sum(1 for path in stage.rglob("*") if path.is_file())
    total_bytes = sum(path.stat().st_size for path in stage.rglob("*") if path.is_file())
    _print(f"staged {total_files} files, {total_bytes / 1e6:.1f} MB uncompressed")

    zip_path = out_dir / f"{BUNDLE_NAME}.zip"
    _print(f"writing {zip_path}")
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for path in sorted(stage.rglob("*")):
            if path.is_file():
                archive.write(path, f"{BUNDLE_NAME}/{path.relative_to(stage).as_posix()}")
    _print(f"written {zip_path} ({zip_path.stat().st_size / 1e6:.1f} MB)")
    checksum = _sha256(zip_path)
    (out_dir / f"{BUNDLE_NAME}.zip.sha256").write_text(
        f"{checksum}  {zip_path.name}\n", encoding="ascii"
    )
    _print(f"sha256 {checksum}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
