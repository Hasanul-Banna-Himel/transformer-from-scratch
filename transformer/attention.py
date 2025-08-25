import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class ScaledDotProductAttention(nn.Module):
    def __init__(self, dropout=0.0):
        super().__init__()
        self.dropout = nn.Dropout(dropout)

    def forward(self, q, k, v, mask=None):
        # q,k,v: (B, h, T, d)
        d_k = q.size(-1)
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(d_k)  # (B,h,T,T)
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float("-inf"))
        attn = F.softmax(scores, dim=-1)
        attn = self.dropout(attn)
        out = attn @ v
        return out, attn


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, n_heads, dropout=0.1):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.d_head = d_model // n_heads

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)

        self.attention = ScaledDotProductAttention(dropout)
        self.dropout = nn.Dropout(dropout)

    def _split_heads(self, x):
        # x: (B, T, C) -> (B, h, T, d)
        B, T, C = x.shape
        x = x.view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        return x

    def _combine_heads(self, x):
        # x: (B, h, T, d) -> (B, T, C)
        B, h, T, d = x.shape
        x = x.transpose(1, 2).contiguous().view(B, T, h * d)
        return x

    def forward(self, x_q, x_kv, mask=None):
        # x_q: (B, T_q, C), x_kv: (B, T_kv, C)
        q = self.q_proj(x_q)
        k = self.k_proj(x_kv)
        v = self.v_proj(x_kv)

        q = self._split_heads(q)
        k = self._split_heads(k)
        v = self._split_heads(v)

        # mask shape must be (B, 1, T_q, T_kv) or broadcastable
        out, attn = self.attention(q, k, v, mask)
        out = self._combine_heads(out)
        out = self.out_proj(out)
        out = self.dropout(out)
        return out, attn
