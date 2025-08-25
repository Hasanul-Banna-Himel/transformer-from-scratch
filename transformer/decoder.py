import torch.nn as nn
from .attention import MultiHeadAttention
from .feedforward import FeedForward


class DecoderLayer(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout=0.1):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.ln1 = nn.LayerNorm(d_model)

        self.cross_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.ln2 = nn.LayerNorm(d_model)

        self.ff = FeedForward(d_model, d_ff, dropout)
        self.ln3 = nn.LayerNorm(d_model)

    def forward(self, x, enc_out, tgt_mask=None, memory_mask=None):
        # masked self-attention
        self_att_out, _ = self.self_attn(x, x, mask=tgt_mask)
        x = x + self_att_out
        x = self.ln1(x)

        # cross-attention
        cross_out, _ = self.cross_attn(x, enc_out, mask=memory_mask)
        x = x + cross_out
        x = self.ln2(x)

        ff = self.ff(x)
        x = x + ff
        x = self.ln3(x)
        return x


class Decoder(nn.Module):
    def __init__(self, n_layers, d_model, n_heads, d_ff, dropout=0.1):
        super().__init__()
        self.layers = nn.ModuleList([
            DecoderLayer(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)
        ])

    def forward(self, x, enc_out, tgt_mask=None, memory_mask=None):
        for layer in self.layers:
            x = layer(x, enc_out, tgt_mask, memory_mask)
        return x
