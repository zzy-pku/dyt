import torch
import torch.nn as nn
from timm.layers import LayerNorm2d


class IdentityNorm(nn.Module):
    def __init__(self, *args, **kwargs):
        super().__init__()

    def forward(self, x):
        return x

    def extra_repr(self):
        return "Identity LayerNorm"


def convert_ln_to_identity(module):
    module_output = module

    # 将 LayerNorm 替换成 IdentityNorm
    if isinstance(module, (nn.LayerNorm, LayerNorm2d)):
        module_output = IdentityNorm()

    # 递归遍历所有子模块
    for name, child in module.named_children():
        module_output.add_module(name, convert_ln_to_identity(child))

    del module
    return module_output


def convert_norm1_to_identity(module):
    for name, child in module.named_children():
        if name == "norm1" and isinstance(child, (nn.LayerNorm, LayerNorm2d)):
            setattr(module, name, nn.Identity())
        else:
            convert_norm1_to_identity(child)

    return module


def convert_norm2_to_identity(module):
    for name, child in module.named_children():
        if name == "norm2" and isinstance(child, (nn.LayerNorm, LayerNorm2d)):
            setattr(module, name, nn.Identity())
        else:
            convert_norm2_to_identity(child)

    return module