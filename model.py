"""ALIF-100M-MoE, copied from the training notebooks."""
import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

@dataclass
class Cfg:
    vocab_size: int = 48000
    hidden_size: int = 512
    num_hidden_layers: int = 12
    num_attention_heads: int = 8
    num_key_value_heads: int = 2
    max_position_embeddings: int = 8192
    sliding_window: int = 4096
    global_layers: tuple = (3, 7, 11)          # 3 global, baaki 9 local(sliding window)
    rope_theta: float = 500000.0
    rms_norm_eps: float = 1e-5
    num_shared_experts: int = 1                # hamesha active
    num_routed_experts: int = 6                # inme se top-2 chalte hain
    num_experts_per_tok: int = 2
    expert_intermediate_size: int = 512
    router_aux_loss_coef: float = 0.01
    initializer_range: float = 0.02
    tie_word_embeddings: bool = True


class RMSNorm(nn.Module):
    def __init__(self, d, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        dt = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return (self.weight * x).to(dt)


def apply_rope(x, cos, sin):
    # x: (B, H, T, D) ; cos/sin: (T, D/2)
    d = x.shape[-1] // 2
    x1, x2 = x[..., :d], x[..., d:]
    cos = cos.to(x.dtype)[None, None]
    sin = sin.to(x.dtype)[None, None]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


_MASKS = {}
def sliding_mask(T, W, device):
    key = (T, W, str(device))
    m = _MASKS.get(key)
    if m is None:
        i = torch.arange(T, device=device)[:, None]
        j = torch.arange(T, device=device)[None, :]
        m = (j <= i) & ((i - j) < W)
        _MASKS[key] = m
    return m


class Attention(nn.Module):
    def __init__(self, c, is_global):
        super().__init__()
        self.nh, self.nkv = c.num_attention_heads, c.num_key_value_heads
        self.hd = c.hidden_size // self.nh
        self.is_global, self.window = is_global, c.sliding_window
        self.q = nn.Linear(c.hidden_size, self.nh * self.hd, bias=False)
        self.k = nn.Linear(c.hidden_size, self.nkv * self.hd, bias=False)
        self.v = nn.Linear(c.hidden_size, self.nkv * self.hd, bias=False)
        self.o = nn.Linear(self.nh * self.hd, c.hidden_size, bias=False)

    def forward(self, x, cos, sin):
        B, T, _ = x.shape
        q = self.q(x).view(B, T, self.nh, self.hd).transpose(1, 2)
        k = self.k(x).view(B, T, self.nkv, self.hd).transpose(1, 2)
        v = self.v(x).view(B, T, self.nkv, self.hd).transpose(1, 2)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        rep = self.nh // self.nkv
        k = k.repeat_interleave(rep, dim=1)
        v = v.repeat_interleave(rep, dim=1)
        if self.is_global or T <= self.window:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=sliding_mask(T, self.window, x.device))
        return self.o(y.transpose(1, 2).reshape(B, T, self.nh * self.hd))


class Expert(nn.Module):  # SwiGLU
    def __init__(self, h, i):
        super().__init__()
        self.gate = nn.Linear(h, i, bias=False)
        self.up = nn.Linear(h, i, bias=False)
        self.down = nn.Linear(i, h, bias=False)

    def forward(self, x):
        return self.down(F.silu(self.gate(x)) * self.up(x))


class MoE(nn.Module):
    """1 shared expert (always on) + top-k of 6 routed experts."""
    def __init__(self, c):
        super().__init__()
        self.E, self.k = c.num_routed_experts, c.num_experts_per_tok
        self.shared = nn.ModuleList([Expert(c.hidden_size, c.expert_intermediate_size) for _ in range(c.num_shared_experts)])
        self.experts = nn.ModuleList([Expert(c.hidden_size, c.expert_intermediate_size) for _ in range(self.E)])
        self.router = nn.Linear(c.hidden_size, self.E, bias=False)

    def forward(self, x):
        B, T, H = x.shape
        xf = x.reshape(-1, H)
        N, E, k = xf.shape[0], self.E, self.k
        with torch.autocast(device_type=xf.device.type, enabled=False):      # router fp32 me
            logits = F.linear(xf.float(), self.router.weight.float())
        probs = logits.softmax(-1)
        topv, topi = probs.topk(k, dim=-1)
        topv = topv / topv.sum(-1, keepdim=True)

        out = self.shared[0](xf)
        for s in self.shared[1:]:
            out = out + s(xf)

        flat_e = topi.reshape(-1)
        order = torch.sort(flat_e, stable=True).indices
        tok_idx = order // k
        counts_t = torch.bincount(flat_e, minlength=E)
        counts = counts_t.tolist()
        xs = xf[tok_idx]
        outs, s = [], 0
        for e, c in enumerate(counts):
            if c:
                outs.append(self.experts[e](xs[s:s + c]))
                s += c
        ys = torch.cat(outs, 0)
        w = topv.reshape(-1)[order].unsqueeze(-1).to(ys.dtype)
        routed = torch.zeros(N, H, dtype=ys.dtype, device=xf.device).index_add_(0, tok_idx, ys * w)

        aux = E * ((counts_t.float() / (N * k)) * probs.mean(0)).sum()       # Switch-style balance loss
        return (out + routed).view(B, T, H), aux


class Block(nn.Module):
    def __init__(self, c, layer_id):
        super().__init__()
        self.ln1 = RMSNorm(c.hidden_size, c.rms_norm_eps)
        self.attn = Attention(c, layer_id in c.global_layers)
        self.ln2 = RMSNorm(c.hidden_size, c.rms_norm_eps)
        self.moe = MoE(c)

    def forward(self, x, cos, sin):
        x = x + self.attn(self.ln1(x), cos, sin)
        m, aux = self.moe(self.ln2(x))
        return x + m, aux


class ALIF(nn.Module):
    def __init__(self, c: Cfg):
        super().__init__()
        self.c = c
        self.embed = nn.Embedding(c.vocab_size, c.hidden_size)
        self.layers = nn.ModuleList([Block(c, i) for i in range(c.num_hidden_layers)])
        self.norm = RMSNorm(c.hidden_size, c.rms_norm_eps)
        self.lm_head = nn.Linear(c.hidden_size, c.vocab_size, bias=False)
        if c.tie_word_embeddings:
            self.lm_head.weight = self.embed.weight
        hd = c.hidden_size // c.num_attention_heads
        inv = 1.0 / (c.rope_theta ** (torch.arange(0, hd, 2).float() / hd))
        freqs = torch.outer(torch.arange(c.max_position_embeddings).float(), inv)
        self.register_buffer("cos", freqs.cos(), persistent=False)
        self.register_buffer("sin", freqs.sin(), persistent=False)
        std = c.initializer_range
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, 0.0, std)
        for n, p in self.named_parameters():
            if n.endswith("attn.o.weight") or n.endswith(".down.weight"):
                nn.init.normal_(p, 0.0, std / math.sqrt(2 * c.num_hidden_layers))

    def forward(self, ids, labels=None, grad_ckpt=False):
        from torch.utils.checkpoint import checkpoint
        T = ids.shape[1]
        cos, sin = self.cos[:T], self.sin[:T]
        x = self.embed(ids)
        aux_sum = 0.0
        for blk in self.layers:
            if grad_ckpt and self.training:
                x, aux = checkpoint(blk, x, cos, sin, use_reentrant=False)
            else:
                x, aux = blk(x, cos, sin)
            aux_sum = aux_sum + aux
        logits = self.lm_head(self.norm(x))
        if labels is None:
            return logits
        ce = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), labels.reshape(-1))
        aux = aux_sum / len(self.layers)
        return ce + self.c.router_aux_loss_coef * aux, ce, aux
