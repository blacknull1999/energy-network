import os, torch
from torch.utils.cpp_extension import load
_here = os.path.dirname(os.path.abspath(__file__))
_ext = load(name='liquid_scan', sources=[os.path.join(_here, 'csrc', 'scan.cpp')],
            extra_cflags=['-O3', '-fopenmp', '-march=native'], extra_ldflags=['-fopenmp'], verbose=False)
class _Scan(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a, b):
        h = _ext.fwd(a, b); ctx.save_for_backward(a, h); return h
    @staticmethod
    def backward(ctx, g):
        a, h = ctx.saved_tensors
        ga, gb = _ext.bwd(a, h, g)
        return ga, gb
def scan_ab(a, b):
    return _Scan.apply(a.float(), b.float())
