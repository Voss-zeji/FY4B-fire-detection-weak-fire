"""Five-slot image-to-image two-head detectors and a residual tabular stacker."""

import torch
from torch import nn
from torch.nn import functional as F

from .stage6_features import CHANNELS

VALID = CHANNELS.index("valid")


class Residual(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv2d(width,width,3,padding=1),nn.GroupNorm(4,width),
                                  nn.SiLU(),nn.Conv2d(width,width,3,padding=1))

    def forward(self,x):
        return F.silu(x+self.conv(x))


class CausalPool(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.time = nn.Conv1d(width,width,3,groups=width)
        self.gate = nn.Linear(width,1)

    def forward(self,x,valid):
        n,t,c,h,w = x.shape
        tokens = x.permute(0,3,4,2,1).reshape(-1,c,t)
        tokens = tokens+self.time(F.pad(tokens,(2,0)))
        tokens = tokens.transpose(1,2)
        seen = valid.permute(0,2,3,1).reshape(-1,t).clone()
        seen[:,-1] = True
        weight = self.gate(tokens).masked_fill(~seen[...,None],-1e4).softmax(1)
        return (tokens*weight).sum(1).reshape(n,h,w,c).permute(0,3,1,2)


class CausalUNet2DT(nn.Module):
    def __init__(self,width=24):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(len(CHANNELS),width,3,padding=1),Residual(width))
        self.enc1 = nn.Sequential(nn.Conv2d(width,width,3,stride=2,padding=1),Residual(width))
        self.enc2 = nn.Sequential(nn.Conv2d(width,width*2,3,stride=2,padding=1),Residual(width*2))
        self.temporal1 = CausalPool(width)
        self.temporal2 = CausalPool(width*2)
        self.decode1 = nn.Sequential(nn.Conv2d(width*3,width,1),Residual(width))
        self.decode0 = nn.Sequential(nn.Conv2d(width*2,width,1),Residual(width),nn.Conv2d(width,2,1))

    def forward(self,x,day):
        n,t,_,h,w = x.shape
        keep = x[:,:,VALID].flatten(0,1)[:,None]
        a = self.stem(x.flatten(0,1))*keep
        keep1 = F.max_pool2d(keep,2)
        keep2 = F.max_pool2d(keep1,2)
        b = self.enc1(a)*keep1
        c = self.enc2(b)*keep2
        b = self.temporal1(b.unflatten(0,(n,t)),keep1.reshape(n,t,h//2,w//2)>0)
        c = self.temporal2(c.unflatten(0,(n,t)),keep2.reshape(n,t,h//4,w//4)>0)
        u = self.decode1(torch.cat((F.interpolate(c,size=b.shape[-2:],mode="nearest"),b),1))
        latest = a.unflatten(0,(n,t))[:,-1]
        return self.decode0(torch.cat((F.interpolate(u,size=(h,w),mode="nearest"),latest),1))


class TemporalAttention(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.qkv = nn.Linear(width,3*width)
        self.position = nn.Parameter(torch.zeros(1,5,width))
        self.norm = nn.LayerNorm(width)
        self.ffn = nn.Sequential(nn.Linear(width,2*width),nn.GELU(),nn.Linear(2*width,width))

    def forward(self,x,valid):
        n,t,c,h,w = x.shape
        tokens = x.permute(0,3,4,1,2).reshape(-1,t,c)+self.position
        q,k,v = (a.reshape(-1,t,4,c//4).transpose(1,2)
                 for a in self.qkv(self.norm(tokens)).chunk(3,-1))
        seen = valid.permute(0,2,3,1).reshape(-1,t).clone()
        seen[:,-1] = True
        # The current slot is the only query and all keys are at or before it.
        out = F.scaled_dot_product_attention(q[:,:,-1:],k,v,attn_mask=seen[:,None,None])
        out = out.reshape(-1,c)+tokens[:,-1]
        return (out+self.ffn(self.norm(out))).reshape(n,h,w,c).permute(0,3,1,2)


class SubpixelMSSTFv2(nn.Module):
    """Two spatial scales, temporal attention and current-sun geometry FiLM."""

    def __init__(self,width=32):
        super().__init__()
        self.embed = nn.Sequential(nn.Conv2d(len(CHANNELS),width,3,padding=1),Residual(width))
        self.local = nn.Conv2d(width,width,3,stride=2,padding=1)
        self.wide = nn.Conv2d(width,width,5,stride=4,padding=2)
        self.film = nn.Sequential(nn.Linear(3,width),nn.SiLU(),nn.Linear(width,2*width))
        self.short, self.long = (TemporalAttention(width) for _ in range(2))
        self.readout = nn.Sequential(nn.Conv2d(3*width,width,1),Residual(width),nn.Conv2d(width,2,1))

    def forward(self,x,day):
        n,t,_,h,w = x.shape
        seen = x[:,:,VALID].flatten(0,1)[:,None]
        spatial = self.embed(x.flatten(0,1))*seen
        sun = x[:,-1,[9,10]].sum((2,3))/x[:,-1,VALID].sum((1,2))[:,None].clamp_min(1)
        scale,bias = self.film(torch.cat((sun,day[:,None].float()),1)).chunk(2,1)
        def attend(layer,pool,k):
            valid = F.max_pool2d(seen,k).unflatten(0,(n,t))[:,:,0]>0
            a = layer(spatial).unflatten(0,(n,t))
            a = ((1+scale[:,None,:,None,None])*a+bias[:,None,:,None,None])*valid[:,:,None]
            return F.interpolate(pool(a,valid),size=(h,w),mode="bilinear",align_corners=False)
        return self.readout(torch.cat((spatial.unflatten(0,(n,t))[:,-1],
                                      attend(self.local,self.short,2),attend(self.wide,self.long,4)),1))


class ConvNeXtBlock(nn.Module):
    def __init__(self,width,kernel):
        super().__init__()
        self.depthwise = nn.Conv2d(width,width,kernel,padding=kernel//2,groups=width)
        self.mix = nn.Sequential(nn.GroupNorm(1,width),nn.Conv2d(width,2*width,1),
                                 nn.GELU(),nn.Conv2d(2*width,width,1))
        self.scale = nn.Parameter(torch.full((1,width,1,1),.1))

    def forward(self,x):
        return x+self.scale*self.mix(self.depthwise(x))


class CausalConvNeXt2DT(nn.Module):
    """Wide spatial context and gated temporal context with a full-resolution readout."""
    def __init__(self,width=24):
        super().__init__()
        self.detail = nn.Conv2d(len(CHANNELS),width,3,padding=1)
        self.context = nn.Sequential(ConvNeXtBlock(width,5),ConvNeXtBlock(width,7))
        self.wide = nn.Sequential(nn.Conv2d(width,width,3,stride=2,padding=1),
                                  ConvNeXtBlock(width,7))
        self.temporal = CausalPool(width)
        self.film = nn.Sequential(nn.Linear(3,width),nn.SiLU(),nn.Linear(width,2*width))
        self.out = nn.Sequential(nn.Conv2d(width*2,width,1),ConvNeXtBlock(width,5),
                                 nn.Conv2d(width,2,1))

    def forward(self,x,day):
        n,t,_,h,w = x.shape
        present = x[:,:,VALID]
        seen = present.flatten(0,1)[:,None]
        detail = self.detail(x.flatten(0,1))*seen
        near = self.context(detail)*seen
        coarse_mask = F.max_pool2d(seen,2)
        wide = self.wide(near)*coarse_mask
        z = self.temporal(wide.unflatten(0,(n,t)),coarse_mask.reshape(n,t,h//2,w//2)>0)
        sun = x[:,-1,[9,10]].sum((2,3))/present[:,-1].sum((1,2))[:,None].clamp_min(1)
        scale,bias = self.film(torch.cat((sun,day[:,None].float()),1)).chunk(2,1)
        z = F.interpolate(z,size=(h,w),mode="bilinear",align_corners=False)
        z = z*(1+scale[:,:,None,None])+bias[:,:,None,None]
        latest = near.unflatten(0,(n,t))[:,-1]
        return self.out(torch.cat((latest,z),1))


class ResidualMLP(nn.Module):
    def __init__(self,channels,width=96):
        super().__init__()
        self.entry = nn.Linear(channels,width)
        self.blocks = nn.ModuleList(nn.Sequential(nn.LayerNorm(width),nn.Linear(width,width),
                                                  nn.SiLU(),nn.Dropout(.08),nn.Linear(width,width))
                                    for _ in range(2))
        self.head = nn.Linear(width,2)

    def forward(self,x):
        x = F.silu(self.entry(torch.asinh(x)))
        for block in self.blocks:
            x = x+block(x)
        return self.head(x)


def objective(logits,y,halo_weight,background_weight):
    """Detection ignores unresolved pixels. The centre head learns from them explicitly."""
    logits = logits.float().reshape(-1,2)
    y = y.flatten()
    positive = (y>0).float()
    positive_weight = torch.where(y==1,1.55,1.)
    result = logits.new_zeros(())
    for i,halo in enumerate((0.,halo_weight)):
        weight = torch.where(y>0,positive_weight,
                             torch.where(y==0,background_weight,torch.where(y==-1,halo,0.)))
        s = logits[:,i]
        p = s.sigmoid()
        p_true = torch.where(y>0,p,1-p)
        ce = F.binary_cross_entropy_with_logits(s,positive,reduction="none")
        focal = (ce*(1-p_true).square()*weight).sum()/weight.sum().clamp_min(1)
        f1 = 2*(p*positive*weight).sum()/((p+positive)*weight).sum().clamp_min(1)
        result = result+focal+.22*(1-f1)
    return result/2


FAMILIES = {"A":CausalUNet2DT, "B":SubpixelMSSTFv2}
