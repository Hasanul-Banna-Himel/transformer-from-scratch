import argparse
import torch
from .transformer import Transformer
from .tokenizer import SimpleTokenizer


def load_checkpoint(path, device):
    ckpt = torch.load(path, map_location=device)
    config = ckpt["config"]
    model = Transformer(**config).to(device)
    model.load_state_dict(ckpt["model_state"])
    src_stoi = ckpt["src_stoi"]
    tgt_stoi = ckpt["tgt_stoi"]
    # rebuild tokenizers
    src_tok = SimpleTokenizer()
    src_tok.stoi = src_stoi
    src_tok.itos = {i: t for t, i in src_stoi.items()}
    tgt_tok = SimpleTokenizer()
    tgt_tok.stoi = tgt_stoi
    tgt_tok.itos = {i: t for t, i in tgt_stoi.items()}
    return model, src_tok, tgt_tok


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("--prompt", type=str, default="hello world")
    p.add_argument("--max_len", type=int, default=20)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, src_tok, tgt_tok = load_checkpoint(args.checkpoint, device)
    model.eval()

    src_ids = torch.tensor([src_tok.encode(args.prompt, True, True)], dtype=torch.long, device=device)
    out_ids = model.greedy_decode(src_ids, src_pad_id=src_tok.stoi[src_tok.pad],
                                  tgt_sos_id=tgt_tok.stoi[tgt_tok.sos],
                                  tgt_eos_id=tgt_tok.stoi[tgt_tok.eos],
                                  max_len=args.max_len, device=device)
    print("SRC :", args.prompt)
    print("OUT :", tgt_tok.decode(out_ids[0].cpu().tolist()))

if __name__ == "__main__":
    main()
