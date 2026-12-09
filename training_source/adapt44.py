import math
import torch
from torch import nn
from torch.nn import functional as F

class LoRALinear(nn.Module):
    def __init__(self,base,rank=8,alpha=16):
        super().__init__();self.base=base;self.in_features=base.in_features;self.out_features=base.out_features;self.scale=alpha/rank
        self.lora_A=nn.Parameter(torch.empty(rank,base.in_features,device=base.weight.device,dtype=torch.float32))
        self.lora_B=nn.Parameter(torch.zeros(base.out_features,rank,device=base.weight.device,dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A,a=math.sqrt(5))
    @property
    def weight(self):return self.base.weight
    @property
    def bias(self):return self.base.bias
    def forward(self,x):return self.base(x)+F.linear(F.linear(x,self.lora_A),self.lora_B)*self.scale

def inject(model,rank,alpha):
    for p in model.parameters():p.requires_grad_(False)
    targets=[]
    for name,layer in list(model.named_modules()):
        if type(layer) is nn.Linear:
            parent,_,leaf=name.rpartition('.')
            setattr(model.get_submodule(parent) if parent else model,leaf,LoRALinear(layer,rank,alpha));targets.append(name)
    assert targets
    return targets

def configure(model,condition,C):
    for p in model.parameters():p.requires_grad_(False)
    for name,p in model.named_parameters():
        if 'lora_' in name:p.requires_grad_(True)
    model.transformer.text_embed.text_embed.weight.requires_grad_(True)
    if condition=='full_text':
        for name,p in model.transformer.text_embed.text_blocks.named_parameters():p.requires_grad_('lora_' not in name)
    elif condition!='baseline_lora':raise ValueError(condition)
    trainable={n:p for n,p in model.named_parameters() if p.requires_grad}
    groups=[{'params':[p for n,p in trainable.items() if 'lora_' in n],'lr':C['lora_lr']},
            {'params':[model.transformer.text_embed.text_embed.weight],'lr':C['embedding_lr']}]
    if condition=='full_text':groups.append({'params':[p for n,p in trainable.items() if n.startswith('transformer.text_embed.text_blocks.') and 'lora_' not in n],'lr':C['full_text_lr']})
    groups=[g for g in groups if g['params']]
    assert len({id(p) for g in groups for p in g['params']})==len(trainable)
    return trainable,groups
