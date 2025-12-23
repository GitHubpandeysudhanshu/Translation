# debug.py
"""
Comprehensive PAD + collapse debug script for seq2seq translation.
Place at repo root (same level as src/). Run with:
    python debug.py
or, if it's inside a package, run accordingly.
"""
import os
import random
import collections
import argparse
import textwrap
import numpy as np

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.utils import load_config, set_seed
from src.dataloader import TranslationDataset, collate_fn
from src.models import Encoder, Decoder, Seq2Seq
from src.dataloader import SPECIALS as DS_SPECIALS  # if present

# ----------------- Utilities -----------------

def safe_token2idx(vocab):
    """Return a dict-like mapping for token->idx robustly."""
    if hasattr(vocab, 'token2idx'):
        return vocab.token2idx
    if hasattr(vocab, 'token_to_idx'):
        return vocab.token_to_idx
    if hasattr(vocab, 'stoi'):
        return vocab.stoi
    raise RuntimeError("Vocab does not expose token2idx / token_to_idx / stoi")

def safe_idx2token(vocab, idx):
    """Robust mapping idx -> token."""
    try:
        if hasattr(vocab, 'idx2token'):
            return vocab.idx2token[idx]
    except Exception:
        pass
    try:
        if hasattr(vocab, 'itos'):
            return vocab.itos[idx]
    except Exception:
        pass
    try:
        if hasattr(vocab, 'idx_to_token') and callable(vocab.idx_to_token):
            return vocab.idx_to_token(idx)
    except Exception:
        pass
    return f"<IDX_{idx}>"

def find_special_idx(vocab, candidates=('<pad>','<PAD>','PAD','pad','<padding>','<sos>','<eos>')):
    """Find first matching candidate in vocab mapping. Returns dict of found indices (or None)."""
    mapping = safe_token2idx(vocab)
    found = {}
    for cand in candidates:
        found[cand] = mapping.get(cand, None)
    return found

def print_header(msg):
    print("\n" + "="*80)
    print(msg)
    print("="*80 + "\n")

# ----------------- Diagnostics functions -----------------

def build_model_from_cfg(cfg, train_ds, device):
    enc = Encoder(len(train_ds.src_vocab.token2idx),
                  cfg['model']['embedding_dim'],
                  cfg['model']['hidden_dim'],
                  n_layers=cfg['model']['num_layers'],
                  rnn_type=cfg['model']['rnn_type'],
                  dropout=cfg['model']['dropout'])
    dec = Decoder(len(train_ds.tgt_vocab.token2idx),
                  cfg['model']['embedding_dim'],
                  cfg['model']['hidden_dim'],
                  n_layers=cfg['model']['num_layers'],
                  rnn_type=cfg['model']['rnn_type'],
                  dropout=cfg['model']['dropout'])
    model = Seq2Seq(enc, dec, device).to(device)
    return model

def inspect_vocab(train_ds):
    print_header("VOCAB / SPECIAL TOKENS")
    tmap = safe_token2idx(train_ds.tgt_vocab)
    smap = find_special_idx(train_ds.tgt_vocab, candidates=('<pad>','<PAD>','PAD','pad','<sos>','<SOS>','<eos>','<EOS>'))
    print("Sample keys in tgt token2idx (first 30):", list(tmap.keys())[:30])
    print("Detected candidates (token -> idx):")
    for k,v in smap.items():
        print(f"  {k}: {v}")
    # Also show the explicit SPECIALS in your dataloader if present
    try:
        print("DS_SPECIALS:", DS_SPECIALS)
    except Exception:
        pass

def check_criterion_and_pad(train_ds, criterion):
    print_header("PAD CHECKS")
    tmap = safe_token2idx(train_ds.tgt_vocab)
    # try common names
    pad_candidates = ['<pad>','<PAD>','PAD','pad','<padding>']
    chosen = None
    for p in pad_candidates:
        if p in tmap:
            chosen = (p, int(tmap[p]))
            break
    print("Chosen pad candidate from vocab:", chosen)
    print("criterion.ignore_index:", getattr(criterion, 'ignore_index', None))
    if chosen is None:
        print("WARNING: no pad token found in vocabulary mapping by common names.")
    else:
        if getattr(criterion, 'ignore_index', None) != chosen[1]:
            print("WARNING: criterion.ignore_index does NOT match detected pad idx. That means PAD might not be ignored in loss!")
        else:
            print("OK: criterion.ignore_index matches pad idx.")
    return chosen[1] if chosen is not None else None

def batch_pad_stats(train_loader, pad_idx, device):
    print_header("BATCH PAD STATISTICS (single-batch sample)")
    src, trg, src_lens, tgt_lens = next(iter(train_loader))
    print("Raw batch shapes src, trg:", src.shape, trg.shape)
    print("Sample target lengths (tgt_lens) first 8:", tgt_lens[:8])
    # counts
    total_positions = trg.numel()
    pad_count_full = (trg == pad_idx).sum().item() if pad_idx is not None else None
    print("Pad count in trg full:", pad_count_full, "/", total_positions)
    # pad after slice (:,1:)
    shifted = trg[:,1:]
    total_shifted = shifted.numel()
    pad_count_shifted = (shifted == pad_idx).sum().item() if pad_idx is not None else None
    print("Pad count in trg[:,1:]:", pad_count_shifted, "/", total_shifted)
    # show examples (ids) for human inspection
    print("Example target id rows (first 4):")
    print(trg[:4].tolist())
    print("Example target id rows after slice [:,1:] (first 4):")
    print(shifted[:4].tolist())
    return src, trg, src_lens, tgt_lens

def top_tokens_in_trg_flat(trg, train_ds, top_k=20):
    print_header("TOP TOKENS IN trg_flat (numeric and decoded)")
    # trg is the batched tensor
    try:
        pad_idx = safe_token2idx(train_ds.tgt_vocab).get('<pad', None)
    except Exception:
        pad_idx = None
    trg_flat = trg[:,1:].reshape(-1).cpu().numpy()
    cnt = collections.Counter(trg_flat)
    most = cnt.most_common(top_k)
    print("Top ids in trg_flat (id, count):")
    for idx, c in most:
        print(" ", idx, c, safe_idx2token(train_ds.tgt_vocab, int(idx)))
    return most

def inspect_model_outputs(model, src, trg, train_ds, device, top_k=20):
    print_header("MODEL OUTPUT LOGITS / ARGMAX / ENTROPY ON THE SAMPLE BATCH")
    model.eval()
    with torch.no_grad():
        src_b = src.to(device)
        trg_b = trg.to(device)
        outputs = model(src_b, trg_b, teacher_forcing_ratio=0.0)  # (B, T, V)
        print("Outputs shape:", outputs.shape)
        logits = outputs[:,1:,:]  # what you feed to loss
        B,T,V = logits.shape
        flat_argmax = logits.argmax(dim=-1).cpu().numpy().reshape(-1)
        cnt = collections.Counter(flat_argmax)
        print("Top predicted ids (argmax) and counts top 20:")
        for idx,c in cnt.most_common(top_k):
            print(" ", idx, c, safe_idx2token(train_ds.tgt_vocab, int(idx)))
        # entropy
        probs = torch.softmax(logits, dim=-1)
        entropy = -(probs * torch.log(probs + 1e-12)).sum(dim=-1)  # (B, T)
        print("Entropy stats (min, mean, max):", float(entropy.min()), float(entropy.mean()), float(entropy.max()))
        # topk probs for first sample first few timesteps
        tk = torch.topk(probs[0, : min(8, T), :], k=min(5, V), dim=-1)
        print("Top-k ids (first sample, first up to 8 timesteps):")
        for i in range(tk.indices.size(0)):
            ids = tk.indices[i].cpu().tolist()
            vals = tk.values[i].cpu().tolist()
            print(f" t={i}: ids={ids} vals={[f'{v:.5f}' for v in vals]}")
    return outputs

def compare_loss_include_exclude_pad(outputs, trg, pad_idx, device):
    print_header("COMPARE LOSS: INCLUDING PAD vs IGNORING PAD (same batch)")
    out_flat = outputs[:,1:,:].reshape(-1, outputs.size(-1))
    trg_flat = trg[:,1:].reshape(-1).to(device)
    crit_include = nn.CrossEntropyLoss(ignore_index=-1)  # -1 won't match typical pad idx like 0
    crit_ignore = nn.CrossEntropyLoss(ignore_index=pad_idx) if pad_idx is not None else None
    # move to same device
    out_flat = out_flat.to(device)
    l_inc = crit_include(out_flat, trg_flat).item()
    l_ign = crit_ignore(out_flat, trg_flat).item() if crit_ignore is not None else None
    print("Loss (include pad):", l_inc)
    print("Loss (ignore pad):", l_ign, "(None means pad_idx was not detected)")
    return l_inc, l_ign

def check_optimizer_and_grads(model, optimizer):
    print_header("OPTIMIZER / GRAD CHECK")
    total_model_params = sum(p.numel() for p in model.parameters())
    total_opt_params = sum(p.numel() for g in optimizer.param_groups for p in g['params'])
    print("Total model params:", total_model_params)
    print("Total params in optimizer:", total_opt_params)
    if total_opt_params == 0:
        print("WARNING: optimizer has zero params")
    # forward/backward small pass to inspect grads (use a tiny subset)
    # We'll not run backward here to avoid changing state; do overfit below if needed.

def overfit_one_batch(model, optimizer, crit, src, trg, device, steps=50, tf=0.5):
    print_header("OVERFIT-ONE-BATCH (quick test) - running few steps")
    model.train()
    src_b = src.to(device)
    trg_b = trg.to(device)
    for i in range(1, steps+1):
        optimizer.zero_grad()
        outputs = model(src_b, trg_b, teacher_forcing_ratio=tf)
        out_dim = outputs.size(-1)
        out_flat = outputs[:,1:,:].reshape(-1, out_dim)
        trg_flat = trg_b[:,1:].reshape(-1)
        loss = crit(out_flat, trg_flat)
        loss.backward()
        optimizer.step()
        if i == 1 or i % 10 == 0 or i == steps:
            # grad norms
            total_grad_norm = 0.0
            cnt = 0
            for p in model.parameters():
                if p.grad is not None:
                    total_grad_norm += float(p.grad.data.norm().item())
                    cnt += 1
            avg_grad_norm = total_grad_norm / cnt if cnt>0 else 0.0
            print(f" step {i:03d} loss {loss.item():.6f} avg_grad_norm {avg_grad_norm:.6f}")
    print("Overfit run finished. (If loss did not decrease, there's a deeper problem)")

def quick_decode_few(model, train_ds, src, device, n=6):
    print_header("QUICK GREEDY DECODE (first few dataset samples)")
    model.eval()
    # We will use model.encoder and model.decoder directly (greedy)
    with torch.no_grad():
        # decode first n pairs from dataset directly (text -> ids)
        count = 0
        for i in range(len(train_ds.pairs)):
            s_text, t_text = train_ds.pairs[i]
            s_tokens = [tok for tok in s_text.strip().split() if tok]
            if len(s_tokens) == 0:
                continue
            # convert using token2idx robustly
            t2i = safe_token2idx(train_ds.src_vocab)
            ids = [t2i.get(tok, t2i.get('<unk>', 1)) for tok in s_tokens]
            src_tensor = torch.tensor(ids, dtype=torch.long).unsqueeze(0).to(device)  # (1, L)
            # encode and greedy decode
            enc_outs, hidden = model.encoder(src_tensor)
            # find sos idx for target vocab robustly
            tgt_map = safe_token2idx(train_ds.tgt_vocab)
            sos = tgt_map.get('<sos>') or tgt_map.get('<SOS>') or tgt_map.get('SOS') or tgt_map.get('<start>') or 1
            cur = torch.tensor([sos], dtype=torch.long, device=device)
            out_tokens = []
            for _ in range(50):
                logits, hidden = model.decoder(cur, hidden)
                top1 = logits.argmax(dim=-1).item()
                tok = safe_idx2token(train_ds.tgt_vocab, top1)
                if tok in ('<eos>','<EOS>','</s>'): break
                if tok in ('<pad>','<PAD>'): break
                out_tokens.append(tok)
                cur = torch.tensor([top1], dtype=torch.long, device=device)
            print("SRC:", s_text)
            print("REF:", t_text)
            print("PRED:", " ".join(out_tokens))
            print("---")
            count += 1
            if count >= n: break

# ----------------- Main -----------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--overfit", action="store_true", help="Run overfit small-batch test at end")
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg.get('seed', 42))
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print("Using device:", device)

    # load datasets
    train_ds = TranslationDataset(cfg['data']['train_csv'], build_vocab=True)
    val_ds = TranslationDataset(cfg['data']['val_csv'], vocab_src=train_ds.src_vocab, vocab_tgt=train_ds.tgt_vocab)

    print_header("DATA and MODEL BUILD")
    print("Train size:", len(train_ds.pairs), "Val size:", len(val_ds.pairs))
    print("src_vocab size:", len(train_ds.src_vocab.token2idx))
    print("tgt_vocab size:", len(train_ds.tgt_vocab.token2idx))

    train_loader = DataLoader(train_ds, batch_size=cfg['training']['batch_size'], shuffle=True, collate_fn=collate_fn)

    # build model
    model = build_model_from_cfg(cfg, train_ds, device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg['training'].get('lr', 1e-3))

    # robust pad detection
    tmap = safe_token2idx(train_ds.tgt_vocab)
    pad_idx = None
    for cand in ['<pad>','<PAD>','PAD','pad','<padding>']:
        if cand in tmap:
            pad_idx = int(tmap[cand]); break
    if pad_idx is None:
        print("WARNING: PAD not found in target vocab by common names. Listing sample keys:")
        print(list(tmap.keys())[:100])
    else:
        print("Detected pad_idx:", pad_idx)

    # criterion: create with pad_idx if found, otherwise fall back to ignore_index=-1 (no ignoring)
    if pad_idx is not None:
        criterion = nn.CrossEntropyLoss(ignore_index=pad_idx)
    else:
        criterion = nn.CrossEntropyLoss(ignore_index=-1)  # -1 will not match any valid index

    # run checks
    inspect_vocab(train_ds)
    detected_pad = check_criterion_and_pad(train_ds, criterion)
    src, trg, src_lens, tgt_lens = batch_pad_stats(train_loader, pad_idx, device)
    top_tokens_in_trg_flat(trg, train_ds, top_k=30)
    outputs = inspect_model_outputs(model, src, trg, train_ds, device, top_k=30)
    compare_loss_include_exclude_pad(outputs, trg, pad_idx, device)
    check_optimizer_and_grads(model, optimizer)

    # optionally overfit one batch
    if args.overfit:
        overfit_one_batch(model, optimizer, criterion, src, trg, device, steps=100, tf=0.5)

    # quick decode a few samples
    quick_decode_few(model, train_ds, src, device, n=6)

    print_header("DEBUG COMPLETE - REVIEW OUTPUT ABOVE")
    print("If you want, paste the printed sections here (pad counts, top ids in trg_flat, top predicted ids, loss include/ignore values) and I'll interpret them exactly.")

if __name__ == "__main__":
    main()
