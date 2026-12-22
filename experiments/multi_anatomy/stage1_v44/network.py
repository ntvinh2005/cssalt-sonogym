"""Offline single-scan SonoFormer-MT. No annotation or identity input."""
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from ..stage1_v43.hybrid.model import peaks, windows, project, WideSurfaceUNet
from ..stage1_v43_1.model import residual, readout


def summary(images,origins,bases,valid=None):
    """Nonlearned field descriptors across all frames. No learned tensor cached between updates."""
    images=np.asarray(images).reshape(-1,200,150)
    mask=np.ones((200,150),bool) if valid is None else np.asarray(valid,bool)
    n=len(images)
    assert n==len(origins)==len(bases)
    center=origins.mean(0)
    u,z=np.meshgrid(np.arange(150)*.5-37.5,np.arange(200)*.5)
    patch=lambda x:x.reshape(-1,8,25,6,25).transpose(0,1,3,2,4).reshape(-1,48,625)
    m=patch(mask)[0]
    support=m.sum(1)
    live=support>0
    xy=np.stack([(patch(c*mask)[0].sum(-1)/support.clip(1))[live] for c in (u,z)],1)
    xyz=origins[:,None]-center+xy[None,:,0:1]*bases[:,None,:,0]+xy[None,:,1:]*bases[:,None,:,2]
    xyz=xyz.reshape(-1,3)
    blocks=[]
    for i in range(0,n,64):
        x=patch(images[i:i+64].astype(np.float32))*m
        blocks.append(np.stack([x.sum(-1)/support.clip(1),x.max(-1),np.square(x).sum(-1)/support.clip(1)],-1)[:,live])
    stats=np.concatenate(blocks).reshape(-1,3)
    # Spatial grid, independent of frame order. Empty cells are explicitly masked.
    pos=np.floor((xyz-xyz.min(0))/np.ptp(xyz,axis=0).clip(1)*8).clip(0,7).astype(int)
    key=pos@np.array([64,8,1])
    count=np.bincount(key,minlength=512)
    def avg(x):
        return np.stack([np.bincount(key,weights=a,minlength=512)/count.clip(1) for a in x.T],1)
    centroid=avg(xyz)
    spread=np.sqrt(avg((xyz-centroid[key])**2))
    tokens=np.column_stack((centroid/100,spread/10,avg(stats),np.log1p(count)/10))
    assert np.isfinite(tokens).all()
    return dict(center=center.astype('f'),tokens=tokens.astype('f'),missing=count==0,frames=np.array(n))


def block():
    return nn.TransformerEncoderLayer(64,4,128,dropout=0.,activation='gelu',batch_first=True,norm_first=True)


def pool(values,weight,index,n):
    weight=weight.float()
    count=weight.new_zeros(n).index_add(0,index,weight)
    features=values.float()*weight[:,None]
    return features.new_zeros(n,values.shape[-1]).index_add(0,index,features)/count.clamp_min(1e-7)[:,None],count


class MT(nn.Module):
    def __init__(self,*args):
        super().__init__()
        self.wide=WideSurfaceUNet()
        self.mid=nn.Conv2d(32,4,1)
        self.skip=nn.Conv2d(24,4,1)
        self.encoder=nn.Sequential(nn.Linear(25,64),nn.LayerNorm(64),nn.SiLU(),nn.Linear(64,64))
        self.memory_in=nn.Linear(10,64)
        self.global_blocks=nn.ModuleList([block(),block()])
        self.voxel=nn.Sequential(nn.Linear(64+5,64),nn.LayerNorm(64),nn.SiLU())
        self.region=nn.Linear(64+8,64)
        self.context=nn.MultiheadAttention(64,4,batch_first=True)
        self.branches=nn.ModuleList(block() for _ in range(4))
        self.exchange=nn.MultiheadAttention(64,4,batch_first=True)
        self.gates=nn.Parameter(torch.full((4,),-2.))
        self.heads=nn.ModuleList(nn.Sequential(nn.Linear(128,64),nn.LayerNorm(64),nn.SiLU(),nn.Linear(64,n)) for n in [3,5,8,2])
        for p in self.heads[0][-1].parameters():
            nn.init.zeros_(p)
        self.memory=None
        self.coverage=[0,0,0]

    def prepare(self,packet):
        device=next(self.parameters()).device
        center,tokens,mask=[torch.as_tensor(packet[k],device=device) for k in ('center','tokens','missing')]
        assert (~mask).any()
        x=self.memory_in(tokens)[None]
        for layer in self.global_blocks:
            x=layer(x,src_key_padding_mask=mask[None])
        return center,x,mask[None]

    def features(self,image):
        a=self.wide
        e0=a.encoder0(F.pad(image,(0,2,0,0),mode='replicate'))
        e1=a.encoder1(F.max_pool2d(e0,2))
        middle=a.middle(F.max_pool2d(e1,2))
        d1=a.decoder1(torch.cat([e1,F.interpolate(middle,scale_factor=2)],1))
        f=a.decoder0(torch.cat([e0,F.interpolate(d1,scale_factor=2)],1))[...,:150]
        logits=torch.cat([a.depth(f).squeeze(1),a.none(torch.cat([f.mean(2),f.amax(2)],1))+math.log(200)],1)
        maps=torch.cat([f,F.interpolate(self.skip(d1),scale_factor=2)[...,:150],
                        F.interpolate(self.mid(middle),scale_factor=4)[...,:150]],1)
        return logits,maps

    def forward(self,image,origin=None,basis=None,view_id=None,valid=None,context=True,memory=None,**unused):
        if not context or origin is None:
            return dict(logits=self.wide(image),context=False)
        mem=memory if memory is not None else self.memory
        if mem is None:
            raise ValueError('Missing scan context')
        center,global_tokens,padding=mem
        n=len(image)
        assert image.shape[1:]==(1,200,150) and n<=32
        origin,basis=origin.float(),basis.float()
        logits,maps=self.features(image)
        valid=torch.ones_like(logits[:,:200],dtype=torch.bool) if valid is None else valid.bool()
        prob=logits.float().masked_fill(~torch.cat([valid,torch.ones_like(valid[:,:1])],1),-torch.inf).softmax(1)
        depth=prob[:,:200].transpose(1,2)
        axis=torch.arange(200,device=image.device)*.5
        lateral=axis[:150]-37.5
        rows,live=peaks(depth,valid.transpose(1,2),3,axis)
        idx,window=windows(depth,valid.transpose(1,2),rows,live,axis)
        mass=window.sum(-1)
        norm=window/mass[...,None].clamp_min(1e-8)
        z=(norm*axis[idx]).sum(-1)
        var=(norm*(axis[idx]-z[...,None]).square()).sum(-1)
        none=prob[:,-1:]
        omitted=(1-none.squeeze(1)-mass.sum(-1)).clamp_min(0)
        ii=torch.arange(n,device=image.device)[:,None,None,None]
        jj=torch.arange(150,device=image.device)[None,:,None,None]
        signal=(maps.permute(0,3,2,1)[ii,jj,idx]*norm[...,None]).sum(-2)
        scalars=torch.stack([mass,none.transpose(1,2).expand_as(z),omitted[...,None].expand_as(z),
            z/100,var,lateral[None,:,None].expand_as(z)/75],-1)
        beam=basis[:,None,None,:,2].expand(*z.shape,3)
        x=self.encoder(torch.cat((signal,scalars,beam),-1))
        xyz=project(origin.float()-center,basis.float(),lateral,z)
        # Empty slots have no mass and no supervision. Group only live voxels.
        pos=xyz[live]
        if not len(pos):
            raise ValueError('No valid beam in a tracked window')
        cells=torch.floor(pos.detach()/2).long()
        span=cells.amax(0)-cells.amin(0)+1
        stride=torch.stack([span[1]*span[2],span[2],span.new_tensor(1)])
        key=((cells-cells.amin(0))*stride).sum(1)
        unique,ix=torch.unique(key,return_inverse=True)
        w=mass[live].float()
        views=view_id[:,None,None].expand_as(live)[live].long()
        _,views=torch.unique(views,return_inverse=True)
        source,back=torch.unique(ix*(n+1)+views,return_inverse=True)
        weight=w/w.new_zeros(len(source)).index_add(0,back,w)[back].clamp_min(1.)
        distinct=w.new_zeros(len(unique)).index_add(0,source//(n+1),w.new_ones(len(source)))
        values,support=pool(torch.cat([x[live].float(),pos],1),weight,ix,len(unique))
        where=values[:,64:]
        local=self.voxel(torch.cat([values[:,:64],where/100,support.log1p()[:,None],distinct.log1p()[:,None]],1))
        # 4 x 2 x 2 bounded spatial cells. Keep location, spatial SD, support and view count.
        lo=where.detach().amin(0)
        size=where.new_tensor([4,2,2])
        cell=torch.floor((where.detach()-lo)/(where.detach().amax(0)-lo).clamp_min(.1)*size)
        cell=torch.minimum(cell,size-1).long()
        _,region=torch.unique(cell[:,0]*4+cell[:,1]*2+cell[:,2],return_inverse=True)
        count=int(region.max())+1
        pooled,weight_sum=pool(torch.cat([local.float(),where,distinct[:,None]],1),support,region,count)
        spread,_=pool((where-pooled[region,64:67]).square(),support,region,count)
        query=self.region(torch.cat([pooled[:,:64],pooled[:,64:67]/100,(spread+1e-6).sqrt()/10,
                                     pooled[:,67:68].log1p(),weight_sum.log1p()[:,None]],1))[None]
        query=query+self.context(query,global_tokens,global_tokens,key_padding_mask=padding,need_weights=False)[0]
        tasks=torch.cat([layer(query) for layer in self.branches],0)
        compact=tasks.mean(1)[None]
        update=self.exchange(compact,compact,compact,need_weights=False)[0][0]
        tasks=tasks+self.gates.sigmoid()[:,None,None]*update[:,None]
        output=[]
        for task,head in zip(tasks,self.heads):
            y=head(torch.cat((x[live],local[ix]+task[region[ix]]),1))
            field=y.new_zeros((*live.shape,y.shape[-1]))
            field[live]=y
            output.append(field.float())
        self.coverage[0]+=n
        self.coverage[1]+=count
        self.coverage[2]+=1
        surface,part,same,anchor=output
        gain=3*surface[...,0].tanh()*live
        slope=2*surface[...,1].tanh()*live
        delta=3*surface[...,2].masked_fill(~live,-torch.inf).amax(-1).tanh()*live.any(-1)
        corrected=residual(logits,valid,rows,live,gain,slope,delta)
        out=dict(probability=corrected,base_probability=prob,context=True,row=rows,live=live,valid=valid,
            part=part,same=F.normalize(same,dim=-1),anchor=anchor,validity=gain,axial_spacing=.5,
            axial_origin=0.,refined_row=rows.float(),candidate_xyz=project(origin,basis,lateral,rows*.5))
        row=readout(out)[0]
        rank=(rows-row[...,None]).abs().masked_fill(~live,1000).argmin(-1)
        out['mass']=F.one_hot(rank,3)*live
        out['xyz']=project(origin,basis,lateral,row[...,None]*.5).expand_as(xyz)
        return out
