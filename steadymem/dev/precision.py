"""Precision modes for dev runs.

fp32      : fp32 weights, strict fp32 matmuls (reference; matches the torch-fp32 protocol path)
tf32      : fp32 weights, TF32 tensor-core matmuls, all elementwise gate math in fp32
bf16g32   : bf16 autocast, but KDA gate projections (f_proj, b_proj) forced to fp32
"""
import contextlib
import torch


def setup(model, mode):
    torch.backends.cuda.matmul.allow_tf32 = mode == 'tf32'
    torch.backends.cudnn.allow_tf32 = mode == 'tf32'
    if mode == 'bf16g32':
        for layer in model.model.layers:
            attn = layer.attn
            for name in ('f_proj', 'b_proj'):
                mod = getattr(attn, name, None)
                if mod is None or getattr(mod, '_fp32_wrapped', False):
                    continue
                original = mod.forward
                def forward(x, _orig=original):
                    with torch.autocast('cuda', enabled=False):
                        return _orig(x.float())
                mod.forward = forward
                mod._fp32_wrapped = True
    return model


def autocast(mode):
    if mode == 'bf16g32':
        return torch.autocast('cuda', dtype=torch.bfloat16)
    return contextlib.nullcontext()
