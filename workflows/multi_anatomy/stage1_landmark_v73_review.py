"""Export V7.3 maps and assemble their measured-data review package."""

import argparse
from pathlib import Path

from .stage1_landmark_v72_package import package
from .stage1_landmark_v72_review import render
from .stage1_landmark_v73_study import verify


def render_review(source,v6,old,prior,out):
    render(source,v6,old,prior,out,version="V7.3",verify_run=verify,
           reproduction="Q0",previous_method="V7.2 P3")


def package_review(source,v6,out):
    package(source,v6,out,version="7_3",regression_count=35,
            receipts=("investigation","diagnostic_evidence","calibration","predictions","evaluation","robustness","fixed_side_subdivision"))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path)
    p.add_argument("v6",type=Path)
    p.add_argument("old",type=Path)
    p.add_argument("prior",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--package",action="store_true")
    a=p.parse_args()
    if a.package:
        package_review(a.source,a.v6,a.out)
    else:
        render_review(a.source,a.v6,a.old,a.prior,a.out)
