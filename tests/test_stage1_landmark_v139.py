import unittest
from collections import Counter

import numpy as np

from workflows.multi_anatomy.stage1_landmark_v11_model import epoch_cases


class MatchedUpdateTest(unittest.TestCase):
    def setUp(self):
        self.ordinary=[{"case":f"parent{i}"} for i in range(16)]
        self.hard={x["case"]:{"case":x["case"]+"-hard"} for x in self.ordinary[:5]}

    def schedule(self,mode):
        rng=np.random.default_rng(61)
        return [(e,p["case"],v["case"],extra) for e in range(1,37)
                for p,v,extra in epoch_cases(self.ordinary,rng.permutation(16),e,self.hard,mode)]

    def test_additive_and_replay_have_exactly_matched_parent_slots(self):
        mixed=self.schedule("append")
        long=self.schedule("replay")
        self.assertEqual(len(mixed),666)
        self.assertEqual([(e,p,k) for e,p,v,k in mixed],[(e,p,k) for e,p,v,k in long])
        self.assertEqual(Counter(p for _,p,_,extra in mixed if not extra),
                         {p["case"]:36 for p in self.ordinary})
        self.assertEqual(Counter(p for _,p,_,extra in mixed if extra),
                         {p:18 for p in self.hard})
        for i,(epoch,parent,view,extra) in enumerate(mixed):
            self.assertEqual(view,parent+"-hard" if extra else parent)
            if extra:
                self.assertEqual(epoch%2,0)
                self.assertEqual(mixed[i-1],(epoch,parent,parent,False))
        self.assertTrue(all(p==v for _,p,v,_ in long))

    def test_archived_substitution_is_preserved(self):
        original=self.schedule("substitute")
        self.assertEqual(len(original),576)
        self.assertFalse(any(extra for _,_,_,extra in original))
        self.assertEqual(sum(p!=v for _,p,v,_ in original),90)


if __name__=="__main__":
    unittest.main()
