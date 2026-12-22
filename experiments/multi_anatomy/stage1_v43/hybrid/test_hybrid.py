"""Executable CPU contract checks for the V43 hybrid."""

import unittest

import torch

from .losses import real_surface, simulation_losses
from .model import SonoFormer, compensate, peaks, project, readout, windows, wide_features
from .pool import Mixer, adjacency, sparse_pool


class HybridChecks(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(12)
        torch.set_num_threads(1)
        self.image=torch.randn(2,1,24,12)
        self.origin=torch.tensor([[1.,2.,3.],[2.,4.,5.]])
        self.basis=torch.eye(3).repeat(2,1,1)
        self.views=torch.arange(2)

    def tracked(self, model, **kwargs):
        return model(self.image,self.origin,self.basis,view_id=self.views,**kwargs)

    def test_wide_and_untracked(self):
        model=SonoFormer("F",width=16)
        logits,features=wide_features(model.wide,self.image)
        torch.testing.assert_close(model.wide(self.image),logits,rtol=0,atol=0)
        self.assertEqual(features.shape,(2,8,24,12))
        out=model(self.image)
        self.assertFalse(out["context"])
        torch.testing.assert_close(out["probability"],logits.softmax(1))
        self.assertTrue(torch.equal(readout(out)[0],logits[:,:-1].argmax(1)))

    def test_empty_viewport(self):
        model=SonoFormer("B",width=16)
        output=self.tracked(model,valid=torch.zeros(2,24,12,dtype=torch.bool))
        self.assertFalse(output["live"].any())
        self.assertFalse(readout(output)[1].any())
        torch.testing.assert_close(output["probability"][:,-1],torch.ones(2,12))
        label=torch.full((2,12),-100)
        parts=torch.full_like(label,-1)
        owners=torch.zeros_like(label)
        losses=simulation_losses(output,label,parts,owners)
        for loss in losses.values():
            self.assertEqual(loss.item(),0)

    def test_peak_separation_conservation_and_recovery(self):
        # In view 0, the shallow peak is initially stronger. View 1 observes
        # the deeper point from a translated probe origin.
        depth=torch.zeros(2,1,20)
        depth[0,0,3]=.48
        depth[0,0,4]=.15
        depth[0,0,12]=.25
        depth[1,0,2]=.04
        depth[1,0,8]=.83
        none=1-depth.sum(-1)
        valid=torch.ones_like(depth,dtype=torch.bool)
        axial=torch.arange(20)*.5
        rows,alive=peaks(depth,valid,3,axial)
        self.assertEqual(rows[0,0,:2].tolist(),[3,12])
        self.assertEqual(alive[0,0].tolist(),[True,True,False])
        index,local=windows(depth,valid,rows,alive,axial)
        prob,old=compensate(depth,none,index,local,torch.zeros(2,1,3),torch.zeros(2,1))
        torch.testing.assert_close(prob,torch.cat((depth,none[...,None]),-1))
        xyz=project(torch.tensor([[0.,0.,0.],[0.,0.,2.]]),self.basis,torch.zeros(1),axial[rows])
        distances=torch.cdist(xyz[0,0],xyz[1,0])
        cross=(distances<.1)&alive[0,0,:,None]&alive[1,0,None,:]
        self.assertEqual(cross.nonzero().tolist(),[[1,0]] if rows[1,0,0]==8 else [[1,1]])
        evidence=old.new_zeros(2,1,3)
        evidence[0,0]=2*cross.any(1)
        evidence[1,0]=2*cross.any(0)
        prob,new=compensate(depth,none,index,local,evidence,torch.zeros(2,1))
        self.assertEqual(old[0,0].argmax().item(),0)
        self.assertEqual(new[0,0].argmax().item(),1)
        torch.testing.assert_close(prob.sum(-1),torch.ones(2,1))

    def test_project_known_frame(self):
        basis=torch.tensor([[[0.,1.,0.],[1.,0.,0.],[0.,0.,-1.]]])
        xyz=project(torch.tensor([[10.,20.,30.]]),basis,torch.tensor([-2.,3.]),
                    torch.tensor([[[4.,7.],[1.,3.]]]))
        expected=torch.tensor([[[[10.,18.,26.],[10.,18.,23.]],[[10.,23.,29.],[10.,23.,27.]]]])
        torch.testing.assert_close(xyz,expected)
        geom_side=((xyz-torch.tensor([10.,20.,30.]))*basis[0,:,0]).sum(-1).sign()
        turn=torch.tensor([[0.,1.,0.],[-1.,0.,0.],[0.,0.,1.]])
        converted=(xyz-torch.tensor([10.,20.,30.]))@turn.T
        torch.testing.assert_close((converted*(turn@basis[0,:,0])).sum(-1).sign(),geom_side)

    def test_repeated_view_support(self):
        xyz=torch.zeros(2,3)
        feat=torch.ones(2,4)
        mass=torch.ones(2)
        args=xyz,feat,mass
        one=sparse_pool(*args,torch.tensor([4,4]),2.)[1]
        two=sparse_pool(*args,torch.tensor([4,7]),2.)[1]
        self.assertEqual(one[0,-2].exp().round().item(),2.)
        self.assertEqual(two[0,-2].exp().round().item(),3.)
        torch.testing.assert_close(one[0,:4],two[0,:4])

    def test_chunk_parity(self):
        lattice=torch.stack((torch.arange(1027),torch.zeros(1027),torch.zeros(1027)),dim=1).long()
        # All filled neighbors remain available to each query in both runs.
        ids,live=adjacency(lattice)
        a=Mixer(8,4,True)
        x=torch.randn(len(lattice),8)
        first=a(x,lattice.float(),ids,live)
        q=torch.arange(len(lattice))
        perm=torch.randperm(len(lattice))
        inv=torch.empty_like(perm)
        inv[perm]=q
        second=a(x[perm],lattice[perm].float(),inv[ids[perm]],live[perm])
        torch.testing.assert_close(first,second[inv],rtol=1e-5,atol=1e-6)

    def test_joint_and_detach(self):
        f=SonoFormer("F",width=16,max_regions=16)
        g=SonoFormer("G",width=16,max_regions=16)
        g.load_state_dict(f.state_dict())
        target=f(self.image)["probability"][:,:-1].argmax(1)
        part=torch.zeros_like(target)
        part[:,6:]=3
        owner=torch.where(part==3,0,1)
        fo=self.tracked(f)
        go=self.tracked(g)
        for name in ("logits","probability","part","same","anchor","xyz"):
            torch.testing.assert_close(fo[name],go[name],rtol=0,atol=0)
        for out,connected in ((fo,True),(go,False)):
            losses=simulation_losses(out,target,part,owner)
            actor=losses["part"]+losses["relation"]+losses["anchor"]
            grads=torch.autograd.grad(actor,(out["logits"],out["features"]),
                                      allow_unused=True,retain_graph=True)
            for grad in grads:
                if connected:
                    self.assertIsNotNone(grad)
                    self.assertTrue(grad.isfinite().all() and grad.abs().sum()>0)
                else:
                    self.assertIsNone(grad)
            direct,=torch.autograd.grad(losses["surface"],(out["logits"],))
            self.assertTrue(direct.isfinite().all() and direct.abs().sum()>0)

    def test_absent_targets_and_translation(self):
        model=SonoFormer("F",width=16,max_regions=16)
        output=self.tracked(model)
        other=model(self.image,self.origin+128,self.basis,view_id=self.views)
        for name in ("probability","part","same","anchor"):
            torch.testing.assert_close(output[name],other[name])
        target=torch.full((2,12),-100)
        blank=simulation_losses(output,target,torch.full_like(target,-1),torch.zeros_like(target))
        anatomy=blank["part"]+blank["relation"]+blank["anchor"]
        grad,=torch.autograd.grad(anatomy,(output["features"],))
        self.assertEqual(grad.abs().sum().item(),0)
        mask=torch.zeros((2,24,12),dtype=torch.bool)
        self.assertEqual(real_surface(output,mask).item(),0)
        mask[0,12:14,7]=True
        probability=output["probability"][0,12:14,7].sum()
        torch.testing.assert_close(real_surface(output,mask),-probability.log())

    def test_all_arms_forward_backward(self):
        for arm in "BCDEFG":
            model=SonoFormer(arm,width=16,max_regions=16)
            with torch.autocast("cpu",dtype=torch.bfloat16):
                out=self.tracked(model)
                loss=out["part"].float().square().mean()+out["probability"][:,:-1].square().mean()
            loss.backward()
            self.assertTrue(all(p.grad is None or p.grad.isfinite().all() for p in model.parameters()))
            self.assertEqual(any(p.grad is not None for p in model.wide.parameters()),arm in "FG")


if __name__=="__main__":
    unittest.main()

