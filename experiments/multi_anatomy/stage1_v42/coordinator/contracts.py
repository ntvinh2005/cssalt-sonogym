"""Pin V42 evaluation scopes and join fit receipts by complete identity role."""

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path


PROTOCOL = json.loads(Path(__file__).with_name("protocol.json").read_text())


def file_hash(path):
    out = sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            out.update(block)
    return out.hexdigest()


def verify(path, digest):
    actual = file_hash(path)
    if actual != digest:
        raise ValueError(f"Artifact changed: {Path(path).name}")
    return actual


def identity(roles):
    fit = tuple(sorted(roles["train"]))
    held = roles["test"]
    calibration = roles["validation"]
    if len(set(fit)) != 7 or len(fit) != 7 or held == calibration or {held, calibration} & set(fit):
        raise ValueError("Fitting, calibration and held person roles overlap")
    return held, calibration, fit


def role_for(receipt, expected):
    roles = receipt.get("split", receipt.get("fold"))
    if not isinstance(roles, dict) or identity(roles) != identity(expected):
        raise ValueError("Model and canonical participant role tuples differ")
    if roles.get("fold") != expected["fold"]:
        raise ValueError("Canonical role identifier metadata changed")
    return roles


def real_manifest(path):
    verify(path, PROTOCOL["manifests"]["real_v40"])
    data = json.loads(Path(path).read_text())
    scans = data["scans"]
    flags = PROTOCOL["real"]
    count = Counter()
    roster = {}
    for scan in scans:
        key = scan["scan"]
        if key in roster:
            raise ValueError("Duplicate verified scan")
        roster[key] = (scan["subject"], scan["protocol"])
        count[scan["protocol"]] += scan["counts"]["positive_frames"]
    roles = {identity(row): row for row in data["folds"]}
    if len(roles) != flags["folds"] or len(scans) != flags["bundles"] or sum(count.values()) != flags["positive_reference_frames"]:
        raise ValueError("Locked annotated population changed")
    for protocol, n in flags["subjects_by_protocol"].items():
        actual = {r["subject"] for r in scans if r["protocol"] == protocol and r["counts"]["positive_frames"]}
        if len(actual) != n:
            raise ValueError("Locked protocol population changed")
    participants = {r["subject"] for r in scans}
    if {role[0] for role in roles} != participants or len(roles) != len(participants):
        raise ValueError("LOSO held membership changed")
    if any({held, dev, *train} != participants for held, dev, train in roles):
        raise ValueError("LOSO one-fold roster membership changed")
    return data


def scan_identity(entry, canonical):
    key = (entry["scan"], entry["subject"], entry["protocol"])
    expected = (canonical["scan"], canonical["subject"], canonical["protocol"])
    if key != expected:
        raise ValueError("Scan, participant or protocol mismatch")
    return key
