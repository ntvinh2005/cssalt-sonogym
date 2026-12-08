"""Package sealed V13.8 numerical results and measured diagnostic maps."""

import argparse
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from experiments.multi_anatomy.stage1_model_b_v13_1.package_review import check, digest, sealed, sha256_stream
from experiments.multi_anatomy.stage1_model_b_v13_6b.package import verify_viewer
from workflows.multi_anatomy.stage1_landmark_v138_graph import DIAGNOSTIC


def publish(out):
    checkout=Path(__file__).resolve().parents[3]
    review=sealed(out/"review/review_manifest.json")
    check(out/"historical_lock.json",review["lock_sha256"])
    if set(review["sessions"])!=set(DIAGNOSTIC):
        raise ValueError("Requested diagnostic maps are incomplete")
    for sid,row in review["sessions"].items():
        if not row["exact_index_exports_verified"]:
            raise ValueError(f"Missing measured geometry verification for {sid}")
        for name,h in (row["maps_sha256"]|row["view_sha256"]).items():
            check(out/"review"/name,h)
        verify_viewer(out/"review",sid,row)
    for mode,name in (("actor","index_actor.html"),("evaluator","index.html")):
        check(out/"review"/mode/name,review["indexes"][mode])
    (out/"review_verification.txt").write_text(
        "Verified all nine diagnostic actor/evaluator pairs, original XYZ and vertex indices, and reference isolation.\n")
    source={}
    for pattern in ("*.json","*.sha256","*.txt","*.csv","*.psv","*.log","graph/**/*",
                    "fold-*/**/*","historical/**/*","review/**/*"):
        source.update({p.relative_to(out).as_posix():p for p in out.glob(pattern)
                       if p.is_file() and not p.name.startswith(("MODEL_B_V13_8_REVIEW","package-"))})
    for pattern in ("docs/research/PHASE1_MODEL_B_V13_8_REPORT.md",
                    "experiments/multi_anatomy/stage1_model_b_v13_8/*","tests/test_stage1_landmark_v138.py",
                    "workflows/multi_anatomy/stage1_landmark_v138*.py",
                    "workflows/multi_anatomy/stage1_landmark_v131_review.py"):
        source.update({p.relative_to(checkout).as_posix():p for p in checkout.glob(pattern) if p.is_file()})
    hashes={k:digest(p) for k,p in sorted(source.items())}
    pending=out/"MODEL_B_V13_8_REVIEW.pending.zip"
    final=out/"MODEL_B_V13_8_REVIEW.zip"
    with ZipFile(pending,"w",ZIP_DEFLATED,compresslevel=3) as z:
        for name,path in sorted(source.items()):
            z.write(path,name)
        z.writestr("SHA256SUMS","".join(f"{h}  {k}\n" for k,h in hashes.items()))
    with ZipFile(pending) as z:
        for name,h in hashes.items():
            with z.open(name) as file:
                if sha256_stream(file)!=h:
                    raise ValueError(f"Changed ZIP member {name}")
    pending.replace(final)
    h=digest(final)
    final.with_suffix(".zip.sha256").write_text(f"{h}  {final.name}\n")
    print(final,len(hashes),final.stat().st_size,h,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    publish(p.parse_args().out)
