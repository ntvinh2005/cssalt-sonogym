"""Run the archived physical evaluator with the V43.1 residual readout."""
from .common import *
import sys
from ..stage1_v43.integration import retrospective as p2
from ..stage1_v43.simulation_data.prepare import derivative_lineage

if __name__=='__main__':
    bank,state=setup('p2')
    root=ROOT/'43043/tracked'
    link=root/'fits/wide_replay'
    if not link.exists():
        link.symlink_to((OLD/'real/fits/wide_replay').resolve(),target_is_directory=True)
    assert link.resolve()==(OLD/'real/fits/wide_replay').resolve()
    p2.SonoFormer=model.Refiner
    p2.readout=model.readout
    # Recheck sealed 28 vs 44 metadata without opening reserved cases.
    def lineage(bank,previous,reserve_file):
        meta=json.loads((previous/'scratch_receipt.json').read_text())
        score.verified(previous/'inventory.json',meta['inventory_sha256'])
        inv=json.loads((previous/'inventory.json').read_text())
        assert set(meta['fitting'])==set(inv['fit']) and len(inv['fit'])==28
        assert set(bank.cases)==set(inv['eligible']) and not set(inv['fit'])&set(bank.cases)
        save(ROOT/'fingerprints.json',derivative_lineage(bank,previous,inv,set(inv['fit'])))
    p2.lineage=lineage
    args=dict(root=BLUE/'artifacts',v4=ARGS.v4/'artifacts/model-a-v4',
        adapt_fit=V40/'artifacts/stage1-v40/model_a_adaptation/fits/finetune/fold_00',
        archive=SHARED/'cssalt-sonogym-v42/artifacts/stage1-v42/integration',
        v41=SHARED/'cssalt-sonogym-v41/artifacts/stage1-v41',real=root,roster=ARGS.roles,
        output=ROOT/'integration',anatomy_folds=FOLDS,simulator_data=OLD/'simulation_data',
        scratch_lineage=PREV,reserve='UNUSED',protocol=ARGS.protocol)
    sys.argv=[__file__,'evaluate']
    for k,v in args.items():
        sys.argv.extend(['--'+k.replace('_','-'),str(v)])
    p2.main()
