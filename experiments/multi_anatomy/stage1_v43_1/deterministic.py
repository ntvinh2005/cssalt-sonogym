"""Separate floating-point accumulation order from gradient path changes."""
import unittest
from . import feedback
from .common import *

if __name__=='__main__':
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    torch.manual_seed(43043)
    bank=Bank(BLUE,FOLDS,OLD/'simulation_data')
    state,_=rt.checkpoint(ARGS,bank,0)
    feedback.DEV=torch.device('cpu')
    result=feedback.gradient_gate(bank,state)
    print('DETERMINISTIC',result)
    assert result['surface'][2]==0 and result['surface'][0]>0
    assert all(result[k][0]>0 and result[k][1]==0 for k in ['part','relation','anchor'])
    tests=unittest.defaultTestLoader.loadTestsFromNames(['experiments.multi_anatomy.stage1_v43.'+n for n in
        ['hybrid.test_hybrid','simulation.test_score','real.test_contract','repair.test_losses']])
    tested=unittest.TextTestRunner(verbosity=1).run(tests)
    save(ROOT/'deterministic.json',dict(revision=os.environ['REV'],grad=result,tests=tested.testsRun,passed=tested.wasSuccessful()))
    assert tested.wasSuccessful()
