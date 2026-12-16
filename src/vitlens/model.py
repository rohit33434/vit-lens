"""Minimal ViT whose tensor boundaries are deliberately explicit."""
import torch
from torch import nn

class PatchEmbed(nn.Module):
    def __init__(self, image_size=32, patch=4, dim=128):
        super().__init__(); self.proj=nn.Conv2d(3,dim,patch,patch); self.count=(image_size//patch)**2
    def forward(self,x): return self.proj(x).flatten(2).transpose(1,2)

class VisionTransformer(nn.Module):
    def __init__(self, image_size=32, patch=4, dim=128, depth=4, heads=4, classes=10):
        super().__init__(); self.patch=PatchEmbed(image_size,patch,dim); n=self.patch.count+1
        self.cls=nn.Parameter(torch.zeros(1,1,dim)); self.pos=nn.Parameter(torch.randn(1,n,dim)*.02)
        layer=nn.TransformerEncoderLayer(dim,heads,dim*4,batch_first=True,norm_first=True)
        self.encoder=nn.TransformerEncoder(layer,depth); self.head=nn.Linear(dim,classes)
    def forward(self,x):
        x=self.patch(x); cls=self.cls.expand(x.size(0),-1,-1); return self.head(self.encoder(torch.cat((cls,x),1)+self.pos)[:,0])

if __name__=="__main__": print(VisionTransformer()(torch.randn(2,3,32,32)).shape)
