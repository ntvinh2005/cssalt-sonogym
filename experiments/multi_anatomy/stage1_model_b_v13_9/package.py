"""Verify and package the joint-training experiment and measured maps."""

import argparse
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from experiments.multi_anatomy.stage1_model_b_v13_1.package_review import check, digest, sealed, sha256_stream
from experiments.multi_anatomy.stage1_model_b_v13_6b.package import verify_viewer
from workflows.multi_anatomy.stage1_landmark_v139_run import ARMS, DIAGNOSTIC, training_pair


def build(out):
    root=Path(__file__).resolve().parents[3]
    training_pair(out)
    review=sealed(out/"review/review_manifest.json")
    check(out/"selection.json",review["selection_sha256"])
    if set(review["sessions"])!=set(DIAGNOSTIC):
        raise ValueError("The diagnostic maps are incomplete")
    for sid,row in review["sessions"].items():
        if not row["exact_index_exports_verified"]:
            raise ValueError(f"Measured geometry export not verified for {sid}")
        for name,h in (row["maps_sha256"]|row["view_sha256"]).items():
            check(out/"review"/name,h)
        verify_viewer(out/"review",sid,row)
    for mode,name in (("actor","index_actor.html"),("evaluator","index.html")):
        check(out/"review"/mode/name,review["indexes"][mode])
    (out/"viewer_verification.txt").write_text(
        f"Verified {len(DIAGNOSTIC)} measured actor and evaluator map pairs, original coordinates and indices, "
        "and reference isolation.\n")
    sources={}
    for pattern in ("*.json","*.sha256","*.txt","*.csv","*.psv","*.log","*.png","*.md","failed-*/**/*","models/**/*",
                    "review/**/*",*(a+"/**/*" for a in ARMS)):
        sources.update({p.relative_to(out).as_posix():p for p in out.glob(pattern)
                        if p.is_file() and not p.name.startswith(("MODEL_B_V13_9_REVIEW","package-"))})
    for pattern in ("docs/research/PHASE1_MODEL_B_V13_9*.md",
                    "experiments/multi_anatomy/stage1_model_b_v13_9/*","tests/test_stage1_landmark_v139.py",
                    "workflows/multi_anatomy/stage1_landmark_v139*.py",
                    "workflows/multi_anatomy/stage1_landmark_v11_model.py",
                    "workflows/multi_anatomy/stage1_landmark_v138_run.py"):
        sources.update({p.relative_to(root).as_posix():p for p in root.glob(pattern) if p.is_file()})
    hashes={k:digest(p) for k,p in sorted(sources.items())}
    pending=out/"MODEL_B_V13_9_REVIEW.pending.zip"
    final=out/"MODEL_B_V13_9_REVIEW.zip"
    with ZipFile(pending,"w",ZIP_DEFLATED,compresslevel=3) as z:
        for k,p in sorted(sources.items()):
            z.write(p,k)
        z.writestr("SHA256SUMS","".join(f"{h}  {k}\n" for k,h in hashes.items()))
    with ZipFile(pending) as z:
        for k,h in hashes.items():
            with z.open(k) as f:
                if sha256_stream(f)!=h:
                    raise ValueError(f"Changed ZIP member {k}")
    pending.replace(final)
    stamp=digest(final)
    final.with_suffix(".zip.sha256").write_text(f"{stamp}  {final.name}\n")
    print(final,final.stat().st_size,len(hashes),stamp,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    build(p.parse_args().out)
