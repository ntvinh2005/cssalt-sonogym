"""Export the native5 fold-zero inner validation selection without private identifiers."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

p=argparse.ArgumentParser(description=__doc__)
p.add_argument("--run",type=Path,required=True)
p.add_argument("--out",type=Path,required=True)
a=p.parse_args()
fit=a.run/"fits/native5/fold_00"
record=json.loads((fit/"complete.json").read_text())
model_hash=sha256((fit/"best.pt").read_bytes()).hexdigest()
if record["variant"]!="native5" or record["fold"]["fold"]!=0 or record["checkpoint_sha256"]!=model_hash:
    raise ValueError("Native5 candidate provenance differs")
data=dict(variant="native5",fold_index=0,checkpoint_sha256=model_hash,
          validation_threshold=record["val_selected_threshold"],
          threshold_provenance="V41 real inner validation only; simulation outcomes appraised after selection")
a.out.parent.mkdir(exist_ok=True,parents=True)
a.out.write_text(json.dumps(data,indent=2)+"\n")
