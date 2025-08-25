import os
import math
import argparse
from tqdm import trange, tqdm

import torch
import torch.nn as nn
import torch.optim as optim

from .tokenizer import SimpleTokenizer
from .utils import make_piglatin_dataset, build_vocab_from_text
from .transformer import Transformer


def collate_batch(batch_src, batch_tgt, src_tok: SimpleTokenizer, tgt_tok: SimpleTokenizer, device):
    src_ids = [torch.tensor(src_tok.encode(s, add_sos=True, add_eos=True), dtype=torch.long) for s in batch_src]
    tgt_ids = [torch.tensor(tgt_tok.encode(t, add_sos=True, add_eos=True), dtype=torch.long) for t in batch_tgt]
    # pad
    src_max = max(len(x) for x in src_ids)
    tgt_max = max(len(x) for x in tgt_ids)
    src_batch = torch.full((len(src_ids), src_max), src_tok.stoi[src_tok.pad], dtype=torch.long)
    tgt_batch = torch.full((len(tgt_ids), tgt_max), tgt_tok.stoi[tgt_tok.pad], dtype=torch.long)
    for i, x in enumerate(src_ids):
        src_batch[i, :len(x)] = x
    for i, y in enumerate(tgt_ids):
        tgt_batch[i, :len(y)] = y
    return src_batch.to(device), tgt_batch.to(device)


def train_loop(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    # sample seed sentences
    seed_sentences = [
        "hello world this is a small dataset",
        "i love deep learning and transformers",
        "this repo demonstrates transformer from scratch",
        "how are you doing today",
        "make a pig latin sentence",
    ]
    examples = make_piglatin_dataset(seed_sentences, n=args.n_examples, max_len=args.max_len)

    src_texts = [s for s, t in examples]
    tgt_texts = [t for s, t in examples]

    # build tokenizers
    src_vocab = build_vocab_from_text(src_texts, max_vocab=args.max_vocab)
    tgt_vocab = build_vocab_from_text(tgt_texts, max_vocab=args.max_vocab)

    src_tok = SimpleTokenizer()
    src_tok.build_vocab(src_texts, max_vocab=args.max_vocab)
    tgt_tok = SimpleTokenizer()
    tgt_tok.build_vocab(tgt_texts, max_vocab=args.max_vocab)

    # model
    model = Transformer(
        src_vocab_size=len(src_tok.stoi),
        tgt_vocab_size=len(tgt_tok.stoi),
        max_len=args.max_len + 5,
        d_model=args.d_model,
        n_heads=args.n_heads,
        n_enc_layers=args.n_enc_layers,
        n_dec_layers=args.n_dec_layers,
        d_ff=args.d_ff,
        dropout=args.dropout
    ).to(device)

    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    criterion = nn.CrossEntropyLoss(ignore_index=tgt_tok.stoi[tgt_tok.pad])

    steps_per_epoch = math.ceil(len(examples) / args.batch_size)
    global_step = 0

    for epoch in range(args.epochs):
        model.train()
        pbar = trange(steps_per_epoch, desc=f"Epoch {epoch+1}/{args.epochs}")
        for step in pbar:
            global_step += 1
            batch = examples[step*args.batch_size:(step+1)*args.batch_size]
            if not batch:
                break
            batch_src = [b[0] for b in batch]
            batch_tgt = [b[1] for b in batch]

            src_batch, tgt_batch = collate_batch(batch_src, batch_tgt, src_tok, tgt_tok, device)
            # input to model: target input excludes last token for teacher forcing, prediction compares to shift-left
            tgt_input = tgt_batch[:, :-1]
            tgt_labels = tgt_batch[:, 1:]

            logits = model(src_batch, tgt_input, src_pad_id=src_tok.stoi[src_tok.pad], tgt_pad_id=tgt_tok.stoi[tgt_tok.pad])
            loss = criterion(logits.view(-1, logits.size(-1)), tgt_labels.view(-1))

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            pbar.set_postfix(loss=f"{loss.item():.4f}")

        # save checkpoint
        ckpt_dir = args.checkpoint_dir
        os.makedirs(ckpt_dir, exist_ok=True)
        path = os.path.join(ckpt_dir, f"transformer_toy_epoch{epoch+1}.pt")
        torch.save({
            "model_state": model.state_dict(),
            "src_stoi": src_tok.stoi,
            "tgt_stoi": tgt_tok.stoi,
            "config": {
                "src_vocab_size": len(src_tok.stoi),
                "tgt_vocab_size": len(tgt_tok.stoi),
                "max_len": args.max_len + 5,
                "d_model": args.d_model,
                "n_heads": args.n_heads,
                "n_enc_layers": args.n_enc_layers,
                "n_dec_layers": args.n_dec_layers,
                "d_ff": args.d_ff,
                "dropout": args.dropout
            }
        }, path)
        print("Saved checkpoint:", path)

    print("Training finished.")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n_examples", type=int, default=500)
    p.add_argument("--max_len", type=int, default=6)
    p.add_argument("--max_vocab", type=int, default=2000)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--lr", type=float, default=3e-4)

    p.add_argument("--d_model", type=int, default=128)
    p.add_argument("--n_heads", type=int, default=4)
    p.add_argument("--n_enc_layers", type=int, default=2)
    p.add_argument("--n_dec_layers", type=int, default=2)
    p.add_argument("--d_ff", type=int, default=256)
    p.add_argument("--dropout", type=float, default=0.1)

    p.add_argument("--checkpoint_dir", type=str, default="checkpoints")
    args = p.parse_args()

    train_loop(args)


if __name__ == "__main__":
    main()
