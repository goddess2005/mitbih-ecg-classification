"""Dataset download and validation for MIT-BIH Arrhythmia Database."""

from __future__ import annotations

import hashlib
import json
import math
import shutil
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import wfdb

from .config import record_name


EXPECTED_EXTENSIONS = (".dat", ".hea", ".atr")
PHYSIONET_BASE_URL = "https://physionet.org/files/mitdb/1.0.0/"


def all_records(config: Dict[str, Any]) -> List[int]:
    """Return the sorted unique records used by both dataset splits."""
    records = config["dataset"]["train_records"] + config["dataset"]["test_records"]
    return sorted(set(int(x) for x in records))


def _download_file(url: str, target: Path, retries: int = 6) -> None:
    """Download one file atomically with bounded retries for transient HTTP errors."""
    temporary = target.with_suffix(target.suffix + ".part")
    last_error: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            request = urllib.request.Request(
                url,
                headers={"User-Agent": "Mozilla/5.0 (MIT-BIH course project downloader)"},
            )
            with urllib.request.urlopen(request, timeout=90) as response, temporary.open("wb") as output:
                shutil.copyfileobj(response, output)
            if temporary.stat().st_size == 0:
                raise IOError("downloaded file is empty")
            temporary.replace(target)
            return
        except Exception as exc:
            last_error = exc
            if temporary.exists():
                temporary.unlink()
            if attempt < retries:
                delay = min(30, 2 ** (attempt - 1))
                print(f"  retry {attempt}/{retries - 1} for {target.name} after {delay}s: {exc}", flush=True)
                time.sleep(delay)
    raise RuntimeError(f"Could not download {url}: {last_error}") from last_error


def _expected_dat_size(header: Any) -> int:
    """Return the expected MIT-BIH 212-format data size in bytes."""
    formats = [str(fmt) for fmt in header.fmt]
    if not formats or any(fmt != "212" for fmt in formats):
        raise ValueError(f"Unsupported signal format in header: {formats}")
    # WFDB 212 packs two 12-bit samples into each group of three bytes.
    samples_per_channel = int(header.sig_len)
    channel_count = len(formats)
    groups = math.ceil(samples_per_channel / 2)
    return int(groups * channel_count * 3)


def _file_is_valid(data_dir: Path, name: str, extension: str, expected_dat: int | None) -> bool:
    path = data_dir / f"{name}{extension}"
    if not path.is_file() or path.stat().st_size == 0:
        return False
    if extension == ".dat" and expected_dat is not None:
        return path.stat().st_size == expected_dat
    return True


def download_dataset(config: Dict[str, Any], force: bool = False) -> Dict[str, Any]:
    """Download missing or truncated MIT-BIH files directly from PhysioNet."""
    data_dir = Path(config["paths"]["data_dir"])
    data_dir.mkdir(parents=True, exist_ok=True)

    for record in all_records(config):
        name = record_name(record)
        header_path = data_dir / f"{name}.hea"
        if force or not header_path.is_file() or header_path.stat().st_size == 0:
            print(f"Downloading {header_path.name}", flush=True)
            _download_file(f"{PHYSIONET_BASE_URL}{header_path.name}", header_path)

        header = wfdb.rdheader(str(data_dir / name))
        expected_dat = _expected_dat_size(header)

        for extension in (".atr", ".dat"):
            target = data_dir / f"{name}{extension}"
            if force or not _file_is_valid(data_dir, name, extension, expected_dat):
                print(f"Downloading {target.name}", flush=True)
                _download_file(f"{PHYSIONET_BASE_URL}{target.name}", target)

    return validate_dataset(config, write_manifest=True)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_dataset(config: Dict[str, Any], write_manifest: bool = False) -> Dict[str, Any]:
    """Validate files, lengths, headers, signals, and expert annotations."""
    data_dir = Path(config["paths"]["data_dir"])
    expected_fs = float(config["dataset"]["sampling_frequency_hz"])
    entries = []
    problems = []

    for record in all_records(config):
        name = record_name(record)
        base = data_dir / name
        missing = [ext for ext in EXPECTED_EXTENSIONS if not base.with_suffix(ext).is_file()]
        if missing:
            problems.append(f"{name}: missing {', '.join(missing)}")
            continue

        header = wfdb.rdheader(str(base))
        if abs(float(header.fs) - expected_fs) > 1e-9:
            problems.append(f"{name}: unexpected sampling rate {header.fs}")
        if header.sig_len <= 0 or header.n_sig < 1:
            problems.append(f"{name}: invalid signal header")
        if not header.sig_name or not header.sig_name[0]:
            problems.append(f"{name}: first lead name is missing")

        expected_dat = _expected_dat_size(header)
        actual_dat = (data_dir / f"{name}.dat").stat().st_size
        if actual_dat != expected_dat:
            problems.append(f"{name}: truncated .dat ({actual_dat} != {expected_dat} bytes)")

        annotations = wfdb.rdann(str(base), "atr")
        if len(annotations.sample) == 0:
            problems.append(f"{name}: no annotations")

        file_info = {}
        total_bytes = 0
        for ext in EXPECTED_EXTENSIONS:
            file_path = base.with_suffix(ext)
            size = file_path.stat().st_size
            total_bytes += size
            file_info[ext] = {"bytes": size, "sha256": _sha256(file_path)}

        entries.append(
            {
                "record": name,
                "sampling_frequency_hz": float(header.fs),
                "signal_length": int(header.sig_len),
                "expected_data_bytes": expected_dat,
                "leads": list(header.sig_name),
                "annotation_count": int(len(annotations.sample)),
                "files": file_info,
                "total_bytes": total_bytes,
            }
        )

    if problems:
        raise ValueError("Dataset validation failed: " + "; ".join(problems))

    manifest = {
        "database": config["dataset"]["database"],
        "validated_utc": datetime.now(timezone.utc).isoformat(),
        "record_count": len(entries),
        "expected_sampling_frequency_hz": expected_fs,
        "records": entries,
    }

    if write_manifest:
        output = Path(config["paths"]["artifacts_dir"])
        output.mkdir(parents=True, exist_ok=True)
        with (output / "data_manifest.json").open("w", encoding="utf-8") as handle:
            json.dump(manifest, handle, indent=2)
    return manifest
