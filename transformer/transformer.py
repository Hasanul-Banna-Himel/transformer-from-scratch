import torch
import torch.nn as nn
from .embeddings import TokenPosEmbedding
from .encoder import Encoder
from .decoder import Decoder


class Transformer(nn.Module):
    def __init__(self,
                 src_vocab_size,
                 tgt_vocab_size,
                 max_len=128,
                 d_model=256,
                 n_heads=8,
                 n_enc_layers=3,
                 n_dec_layers=3,
                 d_ff=512,
                 dropout=0.1):
        super().__init__()
        self.src_embed = TokenPosEmbedding(src_vocab_size, d_model, max_len, dropout)
        self.tgt_embed = TokenPosEmbedding(tgt_vocab_size, d_model, max_len, dropout)

        self.encoder = Encoder(n_enc_layers, d_model, n_heads, d_ff, dropout)
        self.decoder = Decoder(n_dec_layers, d_model, n_heads, d_ff, dropout)

        self.output_proj = nn.Linear(d_model, tgt_vocab_size)

    def make_src_mask(self, src_ids, pad_id):
        # src_ids: (B, S)
        src_mask = (src_ids != pad_id).unsqueeze(1).unsqueeze(2)  # (B,1,1,S)
        return src_mask  # broadcastable to (B,1,T_q,S)

    def make_tgt_mask(self, tgt_ids, pad_id):
        # tgt_ids: (B, T)
        B, T = tgt_ids.shape
        pad_mask = (tgt_ids != pad_id).unsqueeze(1).unsqueeze(2)  # (B,1,1,T)
        # causal mask
        causal = torch.tril(torch.ones((T, T), dtype=torch.bool, device=tgt_ids.device))
        causal = causal.unsqueeze(0).unsqueeze(1)  # (1,1,T,T)
        return pad_mask & causal  # broadcastable to (B,1,T,T)

    def forward(self, src_ids, tgt_ids, src_pad_id, tgt_pad_id):
        # src_ids: (B, S), tgt_ids: (B, T)
        src_mask = self.make_src_mask(src_ids, src_pad_id)  # (B,1,1,S)
        tgt_mask = self.make_tgt_mask(tgt_ids, tgt_pad_id)  # (B,1,T,T)
        memory_mask = src_mask  # (B,1,1,S) which is broadcastable

        src_x = self.src_embed(src_ids)
        enc = self.encoder(src_x, src_mask)

        tgt_x = self.tgt_embed(tgt_ids)
        dec = self.decoder(tgt_x, enc, tgt_mask=tgt_mask, memory_mask=memory_mask)

        logits = self.output_proj(dec)  # (B, T, V_tgt)
        return logits

    @torch.no_grad()
    def greedy_decode(self, src_ids, src_pad_id, tgt_sos_id, tgt_eos_id, max_len=50, device=None):
        device = src_ids.device if device is None else device
        B = src_ids.size(0)
        src_mask = self.make_src_mask(src_ids, src_pad_id)

        src_x = self.src_embed(src_ids)
        memory = self.encoder(src_x, src_mask)

        ys = torch.full((B, 1), tgt_sos_id, dtype=torch.long, device=device)
        for i in range(max_len):
            tgt_x = self.tgt_embed(ys)
            tgt_mask = self.make_tgt_mask(ys, src_pad_id)  # pad id used but not same; ok because sos/eos not pad
            out = self.decoder(tgt_x, memory, tgt_mask=tgt_mask, memory_mask=src_mask)
            logits = self.output_proj(out)  # (B, T, V)
            next_tok = logits[:, -1, :].argmax(dim=-1, keepdim=True)  # (B,1)
            ys = torch.cat([ys, next_tok], dim=1)
            if (next_tok == tgt_eos_id).all():
                break
        return ys  # (B, T_out)
