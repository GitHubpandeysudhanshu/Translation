"""
Builds vocab from train.csv and saves it to disk for later inference.

Usage:
python -m src.save_vocab --train_csv /Users/sudhanshu/Desktop/Translation/data/iitb_train.csv --out checkpoints/vocab.pt
"""
import argparse
import os
import torch
from .dataloader import TranslationDataset

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--train_csv", required=True)
    p.add_argument("--out", default="checkpoints/vocab.pt")
    return p.parse_args()

if __name__ == "__main__":
    args = parse_args()
    ds = TranslationDataset(args.train_csv, build_vocab=True)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    torch.save({
        "src_token2idx": ds.src_vocab.token2idx,
        "tgt_token2idx": ds.tgt_vocab.token2idx
    }, args.out)
    print(f"Saved vocab to {args.out}")
