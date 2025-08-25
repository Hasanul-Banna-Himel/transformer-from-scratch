# Transformer From Scratch

Educational repository implementing a full encoder–decoder Transformer (Attention Is All You Need) in small, understandable PyTorch modules.

Features:
- Simple whitespace tokenizer + vocab
- Word & learned positional embeddings
- Scaled dot-product attention + multi-head attention
- Encoder block, Decoder block, full Transformer
- Toy English → Pig Latin dataset for training and demonstration
- Training & inference scripts

Quickstart:
```bash
pip install -r requirements.txt
python -m transformer.training --epochs 5
python -m transformer.inference --checkpoint checkpoints/transformer_toy.pt --prompt "hello world"
