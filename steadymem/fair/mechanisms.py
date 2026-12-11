"""New mechanisms on ComplexKimiDeltaAttention (sigmoid gate, no negative eigenvalues).

Both act only on the two scalar streams KDA already has, so the Triton kernels,
caches and decoding paths are reused unchanged:

  log alpha'_t = f_t * log alpha_t        (per head, broadcast over key channels)
  beta'_t      = s_t * beta_t

SW (selective write / freeze):  s_t = sigmoid(w_h . x_t + b_h), f_t = s_t.
    s_t -> 0 freezes the state for that token: no decay, no write -- the one
    fixed-weight intervention that recovered memory in phase 1 (E2 "both").
MT (multi-timescale slow heads): f_t = c_h, constant per head, c_h = eps_h / |lower_bound|
    for slow heads (max per-token log-decay eps_h), 1 for the others.
SW+MT: f_t = s_t * c_h.

The layer computes g = lower_bound * sigmoid(A * (z + dt_bias)) from z = f_proj(x)
and beta = sigmoid(b) from b = b_proj(x). We wrap f_proj / b_proj so that they
return the pre-activations that make those formulas produce the scaled values:
    z' = logit(f * sigmoid(A (z + dt))) / A - dt,   b' = logit(s * sigmoid(b)).
This is exact up to fp32 rounding (clamped away from 0/1 by 1e-7).
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

EPS = 1e-7


def _logit(p):
    p = p.clamp(EPS, 1 - EPS)
    return torch.log(p) - torch.log1p(-p)


class SelectGate(nn.Module):
    """s_t per value head. Initialised so s ~= sigmoid(init_bias) (near-identity)."""

    def __init__(self, hidden_size, num_heads, init_bias=6.0):
        super().__init__()
        self.proj = nn.Linear(hidden_size, num_heads, bias=True)
        nn.init.zeros_(self.proj.weight)
        nn.init.constant_(self.proj.bias, init_bias)
        self.proj.bias._no_weight_decay = True

    def forward(self, x):
        return torch.sigmoid(self.proj(x).float())          # [..., H]


class ScaledDecay(nn.Module):
    """Wraps f_proj: returns z' with compute_gate(z') = f * compute_gate(z)."""

    def __init__(self, f_proj, layer, select=None, head_scale=None):
        super().__init__()
        self.inner = f_proj
        self.select = select
        self._layer = [layer]                                # avoid registering the parent as a child
        if head_scale is not None:
            self.register_buffer('head_scale', head_scale.float(), persistent=True)
        else:
            self.head_scale = None

    def forward(self, x):
        layer = self._layer[0]
        z = self.inner(x).float()
        H, K = layer.num_v_heads, layer.head_k_dim
        zz = z.unflatten(-1, (H, K))
        A = layer.A_log.float().exp().view(H, 1)
        dt = layer.dt_bias.float().view(H, K)
        u = A * (zz + dt)
        f = torch.ones(zz.shape[:-1], device=z.device, dtype=torch.float32)
        if self.select is not None:
            f = f * self.select(x)
        if self.head_scale is not None:
            f = f * self.head_scale
        p = f.unsqueeze(-1) * torch.sigmoid(u)
        z2 = _logit(p) / A - dt
        return z2.flatten(-2)


class ScaledBeta(nn.Module):
    """Wraps b_proj: returns b' with sigmoid(b') = s * sigmoid(b)."""

    def __init__(self, b_proj, select):
        super().__init__()
        self.inner = b_proj
        self.select = select

    def forward(self, x):
        b = self.inner(x).float()
        return _logit(self.select(x) * torch.sigmoid(b))


def slow_head_scale(num_heads, slow_frac=0.25, eps=(1e-2, 1e-3, 1e-4), lower_bound=-5.0):
    """c_h: 1 for fast heads; eps_h/|lower_bound| for the last slow_frac of heads, cycling eps."""
    n_slow = max(1, int(round(num_heads * slow_frac)))
    c = torch.ones(num_heads)
    for j, h in enumerate(range(num_heads - n_slow, num_heads)):
        c[h] = eps[j % len(eps)] / abs(lower_bound)
    return c


def install(model, mechanism, slow_frac=0.25, select_init_bias=6.0):
    """Install 'sw', 'mt' or 'swmt' on every ComplexKimiDeltaAttention layer of model."""
    assert mechanism in ('sw', 'mt', 'swmt'), mechanism
    n = 0
    for module in model.modules():
        if type(module).__name__ != 'ComplexKimiDeltaAttention':
            continue
        if module.gate != 'sigmoid' or module.allow_neg_eigval:
            raise ValueError('mechanisms are defined for the sigmoid-gate, positive-eigenvalue KDA layer')
        ref = module.b_proj.weight
        select = SelectGate(module.hidden_size, module.num_v_heads, select_init_bias).to(ref.device) if 'sw' in mechanism else None
        scale = slow_head_scale(module.num_v_heads, slow_frac, lower_bound=module.lower_bound) if 'mt' in mechanism else None
        if select is not None:
            module.select_gate = select
            module.b_proj = ScaledBeta(module.b_proj, select)
        module.f_proj = ScaledDecay(module.f_proj, module, select, scale).to(ref.device)
        n += 1
    if n == 0:
        raise ValueError('no ComplexKimiDeltaAttention layers found')
    model.config.steadymem_mechanism = {'name': mechanism, 'slow_frac': slow_frac, 'select_init_bias': select_init_bias}
    return n
