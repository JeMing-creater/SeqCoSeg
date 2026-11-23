from torch import nn


class SpatialAdapter(nn.Module):
    def __init__(self,model,permutation=False):super().__init__();self.network=model;self.permutation=permutation
    def forward(self,image):
        x=image.permute(0,1,4,3,2).contiguous() if self.permutation else image
        y=self.network(x)
        return y.permute(0,1,4,3,2).contiguous() if self.permutation else y
