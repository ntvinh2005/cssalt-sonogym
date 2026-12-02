"""Verify a pinned TotalSegmentator release and index its published case members."""

from collections import defaultdict
import csv
import gzip
from hashlib import md5, sha256
import io
import json
from pathlib import Path, PurePosixPath
import re
import shutil
from zipfile import ZipFile

import nibabel as nib

RELEASES = {
    "10047263": ("2.0.1", "Totalsegmentator_dataset_small_v201.zip", 3244617817,
                 "6b5524af4b15e6ba06ef2d700c0c73e0", 102),
    "22688904": ("3.0.0", "Totalsegmentator_dataset_v300.zip", 37415622057,
                 "0728beea76475e92cdb3160e228265d1", 1939),
}
CASE = re.compile(r"s[0-9]{4,6}")


def file_hash(path, algorithm=sha256):
    result = algorithm()
    with path.open("rb") as f:
        for data in iter(lambda: f.read(8 << 20), b""):
            result.update(data)
    return result.hexdigest()


def write_json(path, value):
    pending = path.with_suffix(path.suffix + ".tmp")
    pending.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    pending.replace(path)


def verify_archive(archive, metadata, record, output):
    version, filename, size, expected_md5, count = RELEASES[record]
    official = json.loads(metadata.read_text())
    entry = next(f for f in official["files"] if f["key"] == filename)
    if (str(official["id"]) != record or official["metadata"]["version"] != version
            or official["metadata"]["license"]["id"] != "cc-by-4.0" or entry["size"] != size
            or entry["checksum"] != f"md5:{expected_md5}" or archive.stat().st_size != size):
        raise ValueError("archive or official metadata differs from the pinned release")
    if file_hash(archive, md5) != expected_md5:
        raise ValueError("archive failed the published MD5")
    receipt = {"record": record, "version": version, "license": "CC BY 4.0", "case_count": count,
               "archive": str(archive.resolve()), "filename": filename, "bytes": size,
               "published_md5": expected_md5, "verified_md5": expected_md5,
               "metadata_sha256": file_hash(metadata), "doi": f"https://doi.org/10.5281/zenodo.{record}",
               "citation": "Wasserthal et al., Radiology: Artificial Intelligence (2023), DOI 10.1148/ryai.230024"}
    write_json(output, receipt)
    return receipt


def members(archive):
    cases, metadata = defaultdict(dict), []
    for info in archive.infolist():
        name = PurePosixPath(info.filename)
        if info.is_dir():
            continue
        if name.name == "meta.csv":
            metadata.append(info)
        for i, part in enumerate(name.parts[:-1]):
            if CASE.fullmatch(part):
                key = "/".join(name.parts[i+1:])
                if key in cases[part]:
                    raise ValueError(f"duplicate member: {info.filename}")
                cases[part][key] = info
                break
    if len(metadata) != 1:
        raise ValueError("expected exactly one archive metadata table")
    rows = csv.DictReader(io.StringIO(archive.read(metadata[0]).decode("utf-8-sig")), delimiter=";")
    meta = {}
    for row in rows:
        key = row["image_id"]
        if key in meta:
            raise ValueError(f"duplicate metadata row: {key}")
        meta[key] = row
    return dict(sorted(cases.items())), meta


def archive_image(archive, info):
    blob = archive.read(info)
    return nib.Nifti1Image.from_bytes(gzip.decompress(blob)), sha256(blob).hexdigest()


def stage_case(archive, entries, output, expected_ct_sha):
    output.mkdir(parents=True, exist_ok=True)
    for name, info in entries.items():
        parts = PurePosixPath(name).parts
        if not (parts == ("ct.nii.gz",) or
                (len(parts) == 2 and parts[0] == "segmentations" and
                 re.fullmatch(r"[a-zA-Z0-9_]+\.nii\.gz", parts[1]))):
            continue
        path = output.joinpath(*parts)
        path.parent.mkdir(exist_ok=True)
        if path.exists():
            import zlib
            crc = 0
            with path.open("rb") as data:
                for part in iter(lambda: data.read(8 << 20), b""):
                    crc = zlib.crc32(part, crc)
            if path.stat().st_size != info.file_size or crc != info.CRC:
                raise ValueError(f"existing staged input differs: {path}")
        else:
            pending = path.with_suffix(".part")
            with archive.open(info) as data, pending.open("wb") as dest:
                shutil.copyfileobj(data, dest, length=1 << 20)
            pending.replace(path)
    if file_hash(output / "ct.nii.gz") != expected_ct_sha:
        raise ValueError("staged CT differs from the screened CT")
