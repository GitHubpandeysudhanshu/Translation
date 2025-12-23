#!/usr/bin/env python3
"""
Train script. Usage:
python -m src.train_teacher_forcing --config /inwdata2a/sudhanshu/.venv/lib128/configs/default.yaml
"""
import argparse
import os
import random
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from .dataloader import TranslationDataset, collate_fn, Vocab, SPECIALS
from .models import Encoder, Decoder, Seq2Seq
from .utils import set_seed, load_config, save_checkpoint
from .logger import TrainingLogger
from .tokenization import SPVocab  # SentencePiece-backed vocab wrapper

# ----------------- small robust helpers -----------------

def safe_token2idx(vocab):
    """Return a token->idx mapping; robust to different attribute names."""
    if hasattr(vocab, 'token2idx'):
        return vocab.token2idx
    if hasattr(vocab, 'token_to_idx'):
        return vocab.token_to_idx
    if hasattr(vocab, 'stoi'):
        return vocab.stoi
    raise RuntimeError("Vocab has no token2idx/token_to_idx/stoi mapping")

def safe_idx2token(vocab, idx):
    """Return token string for index robustly."""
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

def find_pad_idx(vocab, candidates=('<pad>','<PAD>','PAD','pad','<padding>')):
    """Find pad index robustly; raise if not found."""
    m = safe_token2idx(vocab)
    if SPECIALS['PAD'] in m:
        return int(m[SPECIALS['PAD']])
    for c in candidates:
        if c in m:
            return int(m[c])
    raise KeyError("PAD token not found in vocab. Checked: " + ", ".join([SPECIALS['PAD'], *candidates]))

# ----------------- model builder -----------------

def build_model(cfg, src_vocab_size, tgt_vocab_size, device):
    enc = Encoder(
        src_vocab_size,
        cfg['model']['embedding_dim'],
        cfg['model']['hidden_dim'],
        n_layers=cfg['model']['num_layers'],
        rnn_type=cfg['model']['rnn_type'],
        dropout=cfg['model']['dropout']
    )
    dec = Decoder(
        tgt_vocab_size,
        cfg['model']['embedding_dim'],
        cfg['model']['hidden_dim'],
        n_layers=cfg['model']['num_layers'],
        rnn_type=cfg['model']['rnn_type'],
        dropout=cfg['model']['dropout'],
        attention=cfg['model'].get('attention', 'none')
    )
    model = Seq2Seq(enc, dec, device).to(device)
    return model

# ----------------- train / eval -----------------

def train_epoch(model, dataloader, optimizer, criterion, device, teacher_forcing, grad_clip, pad_idx, log_every=200):
    model.train()
    epoch_loss = 0.0
    for batch_i, (src, trg, src_lens, tgt_lens) in enumerate(tqdm(dataloader, desc='train'), 1):
        src = src.to(device)
        trg = trg.to(device)
        src_lens = src_lens.to(device)

        optimizer.zero_grad()
        outputs = model(src, trg, src_lens=src_lens, teacher_forcing_ratio=teacher_forcing)
        # outputs: (batch, trg_len, vocab)
        out_dim = outputs.size(-1)
        outputs_flat = outputs[:, 1:].reshape(-1, out_dim)  # skip t=0 (SOS)
        trg_flat = trg[:, 1:].reshape(-1)

        # debug logging: pad counts in loss inputs
        if batch_i % log_every == 0 or batch_i == 1:
            pad_count = (trg[:,1:] == pad_idx).sum().item()
            total = trg[:,1:].numel()
            print(f"[train] batch {batch_i} pad_count_in_trg_shifted: {pad_count}/{total}")

        loss = criterion(outputs_flat, trg_flat)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        epoch_loss += loss.item()
    return epoch_loss / len(dataloader)

def eval_epoch(model, dataloader, criterion, device, pad_idx=None, teacher_forcing_ratio=0.0):
    """
    Evaluate and return average cross-entropy per non-pad token.
    teacher_forcing_ratio: 0.0 for pure autoregressive, 1.0 for full teacher-forcing, etc.
    """
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    with torch.no_grad():
        for src, trg, src_lens, tgt_lens in tqdm(dataloader, desc=f'eval (tf={teacher_forcing_ratio})'):
            src = src.to(device)
            trg = trg.to(device)
            src_lens = src_lens.to(device)

            outputs = model(src, trg, src_lens=src_lens, teacher_forcing_ratio=teacher_forcing_ratio)
            out_dim = outputs.size(-1)

            outputs_flat = outputs[:, 1:, :].reshape(-1, out_dim)  # skip SOS
            trg_flat = trg[:, 1:].reshape(-1)

            # compute per-token loss (reduction='none') so we can ignore pad tokens robustly
            loss_per_token = F.cross_entropy(outputs_flat, trg_flat, ignore_index=pad_idx, reduction='none')
            nonpad_mask = (trg_flat != pad_idx)
            effective_loss_sum = loss_per_token[nonpad_mask].sum().item()
            n_nonpad = nonpad_mask.sum().item()

            total_loss += effective_loss_sum
            total_tokens += n_nonpad

    if total_tokens == 0:
        return float('nan')
    return total_loss / total_tokens

# ----------------- greedy decode (attention-aware, SP detokenization) -----------------

def greedy_sample(encoder, decoder, src_tensor, tgt_vocab, device, max_len=50, stop_on_pad=False, debug=False):
    """
    Greedy decode for a single source tensor (1D ids). Attention-aware.
    Returns detokenized string when using SentencePiece vocab; otherwise space-joined tokens.
    """
    encoder.eval()
    decoder.eval()

    t2i = safe_token2idx(tgt_vocab)
    sos = t2i[SPECIALS['SOS']]
    eos = t2i[SPECIALS['EOS']]
    pad_idx = t2i[SPECIALS['PAD']]

    # ensure batch shape
    src_batch = src_tensor.unsqueeze(0).to(device)  # (1, L)
    src_len = (src_batch != pad_idx).sum(dim=1).item() if src_batch.numel() > 0 else src_batch.size(1)
    src_lens = torch.tensor([src_len], device=device)  # (1,)
    src_mask = (src_batch != pad_idx).to(device)       # (1, L)

    with torch.no_grad():
        # encoder with lengths
        encoder_outputs, hidden = encoder(src_batch, src_lens)  # (1, L, H), hidden

        # start token
        cur = torch.tensor([sos], dtype=torch.long, device=device)  # (1,)
        out_ids = []

        for step in range(max_len):
            # pass encoder_outputs and mask for attention decoders
            pred, hidden = decoder(cur, hidden, encoder_outputs=encoder_outputs, src_mask=src_mask)  # pred: (1, V)

            # normalize shape to (1, V)
            if pred.dim() == 3 and pred.size(1) == 1:
                pred = pred.squeeze(1)
            elif pred.dim() == 1:
                pred = pred.unsqueeze(0)
            elif pred.dim() != 2:
                raise RuntimeError(f"Decoder returned logits with unexpected shape {pred.shape}")

            top1 = int(pred.argmax(1).item())
            if top1 == eos:
                break
            if top1 == pad_idx:
                if stop_on_pad:
                    break
                # else feed pad and continue
                cur = torch.tensor([top1], dtype=torch.long, device=device)
                continue

            # next
            out_ids.append(top1)
            cur = torch.tensor([top1], dtype=torch.long, device=device)

    # Detokenize if SPVocab, else map to strings and join
    if hasattr(tgt_vocab, "decode_pieces"):
        pieces = []
        for idx in out_ids:
            t = safe_idx2token(tgt_vocab, idx)
            if t in (SPECIALS['EOS'], SPECIALS['PAD']):
                break
            if t == SPECIALS['SOS']:
                continue
            pieces.append(t)
        pred_text = tgt_vocab.decode_pieces(pieces).strip()
        return pred_text

    # baseline token join
    words = []
    for idx in out_ids:
        t = safe_idx2token(tgt_vocab, idx)
        if t in (SPECIALS['EOS'], SPECIALS['PAD']):
            break
        if t == SPECIALS['SOS']:
            continue
        words.append(t)
    return " ".join(words)

def eval_greedy(model, dataloader, tgt_vocab, device, max_len=50, n_samples_for_log=5):
    """
    Greedy decode each sample in dataloader (batch size respected), compute:
     - average token accuracy across all non-pad predictions (crude)
     - returns a few (pred_text, ref_text) samples for logging
    NOTE: This is potentially costly if val set is large; consider running on a subset.
    """
    model.eval()
    t2i = safe_token2idx(tgt_vocab)
    pad_idx = t2i[SPECIALS['PAD']]

    correct = 0
    total = 0
    samples = []
    with torch.no_grad():
        for src, trg, src_lens, tgt_lens in tqdm(dataloader, desc='greedy-eval'):
            # iterate batch -> decode each sequence with greedy_sample
            for b in range(src.size(0)):
                src_seq = src[b]
                pred_text = greedy_sample(model.encoder, model.decoder, src_seq, tgt_vocab, device, max_len=max_len)
                # build reference string:
                if hasattr(tgt_vocab, "decode_pieces"):
                    ref_pieces = [safe_idx2token(tgt_vocab, int(x)) for x in trg[b].tolist()]
                    ref_pieces = [p for p in ref_pieces if p not in (SPECIALS['PAD'], SPECIALS['SOS'], SPECIALS['EOS'])]
                    ref_text = tgt_vocab.decode_pieces(ref_pieces).strip()
                else:
                    ref_tokens = [safe_idx2token(tgt_vocab, int(x)) for x in trg[b].tolist()]
                    ref_tokens = [t for t in ref_tokens if t not in (SPECIALS['PAD'], SPECIALS['SOS'], SPECIALS['EOS'])]
                    ref_text = " ".join(ref_tokens)

                # crude token-accuracy on whitespace tokens (works if not SP vocab)
                pred_tokens = pred_text.strip().split()
                ref_tokens = ref_text.strip().split()
                for i in range(min(len(pred_tokens), len(ref_tokens))):
                    total += 1
                    if pred_tokens[i] == ref_tokens[i]:
                        correct += 1

                # store a few examples
                if len(samples) < n_samples_for_log:
                    samples.append((pred_text, ref_text))

    avg_token_acc = (correct / total) if total > 0 else 0.0
    return avg_token_acc, samples

# ----------------- main -----------------

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True)
    return ap.parse_args()

if __name__ == '__main__':
    args = parse_args()
    cfg = load_config(args.config)
    set_seed(cfg.get('seed', 42))

    # device
    if cfg.get('device', 'auto') == 'cpu':
        device = torch.device('cpu')
    else:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Choose tokenization mode based on YAML
    use_sp = cfg.get('vocab', {}).get('tokenization', 'whitespace') == 'sentencepiece'
    if use_sp:
        sp_src_model = cfg['vocab']['sp_src_model']
        sp_tgt_model = cfg['vocab']['sp_tgt_model']
        # Build SP vocabs and datasets (no building from counts)
        src_vocab = SPVocab(sp_src_model, max_size=cfg['vocab'].get('src_vocab_size'))
        tgt_vocab = SPVocab(sp_tgt_model, max_size=cfg['vocab'].get('tgt_vocab_size'))

        train_ds = TranslationDataset(cfg['data']['train_csv'],
                                      vocab_src=src_vocab, vocab_tgt=tgt_vocab,
                                      build_vocab=False,
                                      use_sentencepiece=True,
                                      sp_src_model=sp_src_model,
                                      sp_tgt_model=sp_tgt_model)
        val_ds = TranslationDataset(cfg['data']['val_csv'],
                                    vocab_src=src_vocab, vocab_tgt=tgt_vocab,
                                    build_vocab=False,
                                    use_sentencepiece=True,
                                    sp_src_model=sp_src_model,
                                    sp_tgt_model=sp_tgt_model)
        test_ds = TranslationDataset(cfg['data']['test_csv'],
                                     vocab_src=src_vocab, vocab_tgt=tgt_vocab,
                                     build_vocab=False,
                                     use_sentencepiece=True,
                                     sp_src_model=sp_src_model,
                                     sp_tgt_model=sp_tgt_model)
    else:
        # Whitespace baseline
        train_ds = TranslationDataset(cfg['data']['train_csv'], build_vocab=True)
        val_ds = TranslationDataset(cfg['data']['val_csv'], vocab_src=train_ds.src_vocab, vocab_tgt=train_ds.tgt_vocab)
        test_ds = TranslationDataset(cfg['data']['test_csv'], vocab_src=train_ds.src_vocab, vocab_tgt=train_ds.tgt_vocab)
        src_vocab = train_ds.src_vocab
        tgt_vocab = train_ds.tgt_vocab

    train_loader = DataLoader(train_ds, batch_size=cfg['training']['batch_size'], shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_ds, batch_size=cfg['training']['batch_size'], shuffle=False, collate_fn=collate_fn)

    model = build_model(cfg, len(src_vocab.token2idx), len(tgt_vocab.token2idx), device)

    optimizer = torch.optim.Adam(model.parameters(), lr=cfg['training']['lr'])

    # pad index and loss
    pad_idx = find_pad_idx(tgt_vocab)
    print("Using pad_idx =", pad_idx)
    criterion = nn.CrossEntropyLoss(ignore_index=pad_idx)

    # logger
    logger = TrainingLogger(output_dir=os.path.dirname(cfg['training'].get('save_path', 'checkpoints/best.pt')) or "checkpoints", prefix="run")

    best_val = float('inf')
    save_path = cfg['training'].get('save_path', 'checkpoints/best.pt')
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    # Training loop
    total_epochs = cfg['training']['epochs']
    # teacher-forcing schedule config (optional)
    tf_start = cfg['training'].get('teacher_forcing', 1.0)
    tf_end = cfg['training'].get('tf_end', tf_start)  # if not set, keep constant
    use_tf_linear_decay = cfg['training'].get('tf_linear_decay', False)

    for epoch in range(1, total_epochs + 1):
        # compute teacher forcing ratio for this epoch (linear decay if configured)
        if use_tf_linear_decay and total_epochs > 1:
            tf_ratio = tf_start + (tf_end - tf_start) * ((epoch - 1) / max(1, total_epochs - 1))
            tf_ratio = float(tf_ratio)
        else:
            tf_ratio = float(tf_start)

        print(f"Epoch {epoch}/{total_epochs} | teacher_forcing={tf_ratio:.4f}")
        train_loss = train_epoch(model, train_loader, optimizer, criterion, device,
                                 teacher_forcing=tf_ratio,
                                 grad_clip=cfg['training']['grad_clip'],
                                 pad_idx=pad_idx,
                                 log_every=cfg['training'].get('log_every', 200))

        # teacher-forced validation loss (same regime as training, we use this to decide saving)
        val_loss_tf = eval_epoch(model, val_loader, criterion, device, pad_idx, teacher_forcing_ratio=1.0)

        # autoregressive validation loss (no teacher forcing) -- useful to monitor exposure bias
        val_loss_no = eval_epoch(model, val_loader, criterion, device, pad_idx, teacher_forcing_ratio=0.0)

        # optionally run greedy decode metric (WARNING: slow on large val sets)
        if cfg['training'].get('run_greedy_eval', False):
            greedy_acc, greedy_samples = eval_greedy(model, val_loader, tgt_vocab, device,
                                                     max_len=cfg['training'].get('max_decode_len', 50),
                                                     n_samples_for_log=cfg['training'].get('n_greedy_samples', 3))
        else:
            greedy_acc, greedy_samples = None, []

        current_lr = optimizer.param_groups[0]['lr'] if len(optimizer.param_groups) > 0 else None

        # log
        print(f"Train loss: {train_loss:.4f} | Val loss (TF): {val_loss_tf:.4f} | Val loss (no TF): {val_loss_no:.4f} | LR: {current_lr}")
        if greedy_acc is not None:
            print(f"Greedy token-accuracy (subset): {greedy_acc:.4f}")

        # sample a few validation examples to save as sanity checks (you already do this)
        sample_pairs = []
        n_samples = min(3, len(val_ds.pairs))
        if n_samples > 0:
            idxs = random.sample(range(len(val_ds.pairs)), n_samples)
            for i in idxs:
                s_text, t_text = val_ds.pairs[i]
                # convert source text to ids (tokenization depends on vocab type)
                if hasattr(src_vocab, "encode_pieces"):
                    s_ids = [ src_vocab.token_to_idx(p) for p in src_vocab.encode_pieces(s_text) ]
                else:
                    smap = safe_token2idx(src_vocab)
                    s_ids = [ smap.get(tok, smap.get(SPECIALS['UNK'], 3)) for tok in s_text.strip().split() if tok ]
                if len(s_ids) == 0:
                    continue
                s_tensor = torch.tensor(s_ids, dtype=torch.long)
                pred = greedy_sample(model.encoder, model.decoder, s_tensor, tgt_vocab, device,
                                     max_len=cfg['training'].get('max_decode_len', 50))
                sample_pairs.append((s_text, t_text, pred))

        # log epoch metrics + TF validation as the 'val_loss' for legacy logger
        logger.log_epoch(epoch, train_loss, val_loss_tf, lr=current_lr, samples=sample_pairs)

        # print greedy samples if available
        if greedy_samples:
            print("Greedy samples (pred ||| ref):")
            for p, r in greedy_samples:
                print(f" P: {p}\n R: {r}\n---")

        # Save using teacher-forced validation loss (per your request)
        if val_loss_tf < best_val:
            best_val = val_loss_tf
            save_checkpoint({'epoch': epoch, 'model_state': model.state_dict(), 'optim_state': optimizer.state_dict()}, save_path)
            print(f"Saved best model to {save_path}")

    logger.save()
    print('Training finished')
