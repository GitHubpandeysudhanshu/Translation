"""
Test / inference script.

Loads:
 - model checkpoint (state_dict)
 - vocab file (checkpoints/vocab.pt) OR supply --train_csv to rebuild vocab
 - optionally SentencePiece models via YAML (vocab.tokenization: sentencepiece)

Runs greedy decoding on test.csv and:
 - computes cross-entropy loss on test references (same scheme as training)
 - computes corpus BLEU (nltk) with smoothing and prints it
 - writes predictions to predictions.csv with columns: src,ref,pred

Usage examples:
# if you previously saved vocab:
python -m src.test --config /inwdata2a/sudhanshu/.venv/lib128/configs/default.yaml --ckpt checkpoints/best.pt --vocab checkpoints/vocab.pt

# using SentencePiece via YAML:
python -m src.test --config /inwdata2a/sudhanshu/.venv/lib128/configs/default.yaml --ckpt /inwdata2a/sudhanshu/.venv/lib128/checkpoints3/spm_bahdanau_best.pt --train_csv /inwdata2a/sudhanshu/.venv/lib128/data/processed/iitb_train_clean.csv

Notes:
 - This uses greedy decoding (argmax) and stops on <eos> or after max_len.
 - Attention-aware: passes encoder_outputs and src_mask when attention is enabled.
 - SentencePiece-aware: detokenizes output via sp.decode to remove ▁ markers.
"""
import argparse
import csv
import os
import unicodedata
import re

import torch
import torch.nn as nn
from tqdm import tqdm
from nltk.translate.bleu_score import corpus_bleu, SmoothingFunction

from .utils import load_config
from .dataloader import TranslationDataset, Vocab, SPECIALS
from .models import Encoder, Decoder, Seq2Seq
from .tokenization import SPVocab


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True, help="path to config.yaml")
    p.add_argument("--ckpt", required=True, help="model checkpoint path")
    p.add_argument("--vocab", required=False, help="vocab file saved by save_vocab.py (optional if --train_csv provided)")
    p.add_argument("--train_csv", required=False, help="train csv to rebuild vocab if vocab file missing")
    p.add_argument("--out_csv", default="predictions.csv", help="where to write predictions")
    p.add_argument("--max_len", type=int, default=100, help="max decoding length")
    return p.parse_args()


def build_model_from_cfg(cfg, src_vocab_size, tgt_vocab_size, device):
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


def load_vocab(vocab_path=None, train_csv=None, cfg=None):
    """
    Load vocab:
    - If cfg.vocab.tokenization == 'sentencepiece', construct SPVocab from model paths in YAML.
    - Else, load saved vocab or rebuild from train_csv.
    """
    use_sp = cfg and cfg.get('vocab', {}).get('tokenization', 'whitespace') == 'sentencepiece'
    if use_sp:
        sp_src_model = cfg['vocab']['sp_src_model']
        sp_tgt_model = cfg['vocab']['sp_tgt_model']
        src_vocab = SPVocab(sp_src_model, max_size=cfg['vocab'].get('src_vocab_size'))
        tgt_vocab = SPVocab(sp_tgt_model, max_size=cfg['vocab'].get('tgt_vocab_size'))
        return src_vocab, tgt_vocab

    # Whitespace path
    if vocab_path and os.path.exists(vocab_path):
        d = torch.load(vocab_path, map_location='cpu')
        src_vocab = Vocab()
        tgt_vocab = Vocab()
        if 'src_token2idx' in d and 'tgt_token2idx' in d:
            src_vocab.token2idx = d['src_token2idx']
            src_vocab.idx2token = {i: t for t, i in src_vocab.token2idx.items()}
            tgt_vocab.token2idx = d['tgt_token2idx']
            tgt_vocab.idx2token = {i: t for t, i in tgt_vocab.token2idx.items()}
            return src_vocab, tgt_vocab
        else:
            raise RuntimeError("Vocab file doesn't contain expected keys 'src_token2idx'/'tgt_token2idx'.")
    elif train_csv:
        ds = TranslationDataset(train_csv, build_vocab=True)
        return ds.src_vocab, ds.tgt_vocab
    else:
        raise RuntimeError("No vocab found. Provide --vocab or --train_csv to rebuild vocab, or set SentencePiece in YAML.")


def id_to_token(vocab, idx):
    """
    Robust mapping from index -> token string.
    Works for both baseline Vocab and SPVocab.
    """
    if idx is None:
        return SPECIALS['UNK']
    if hasattr(vocab, 'idx2token') and isinstance(getattr(vocab, 'idx2token'), dict):
        return vocab.idx2token.get(idx, SPECIALS['UNK'])
    if hasattr(vocab, 'idx_to_token') and callable(getattr(vocab, 'idx_to_token')):
        try:
            return vocab.idx_to_token(idx)
        except Exception:
            return SPECIALS['UNK']
    if hasattr(vocab, 'idx_to_token') and isinstance(getattr(vocab, 'idx_to_token'), dict):
        return vocab.idx_to_token.get(idx, SPECIALS['UNK'])
    return SPECIALS['UNK']


def greedy_decode(encoder, decoder, src_tensor, src_vocab, tgt_vocab, device, max_len=100):
    """
    Greedy decode for a single source tensor (1D ids). Attention-aware.
    Returns detokenized string when using SentencePiece; otherwise list of word tokens.
    """
    encoder.eval()
    decoder.eval()

    # pad index from tgt vocab
    pad_idx = tgt_vocab.token2idx.get(SPECIALS['PAD'], 0)

    # batchify
    src_batch = src_tensor.unsqueeze(0).to(device)  # (1, L)
    src_len = src_batch.size(1)
    src_lens = torch.tensor([src_len], device=device)  # (1,)
    src_mask = (src_batch != pad_idx).to(device)       # (1, L)

    with torch.no_grad():
        # encoder with lengths
        encoder_outputs, hidden = encoder(src_batch, src_lens)  # (1, L, H), hidden

        # start token
        sos_idx = tgt_vocab.token2idx[SPECIALS['SOS']]
        eos_idx = tgt_vocab.token2idx[SPECIALS['EOS']]
        input_tok = torch.tensor([sos_idx], dtype=torch.long, device=device)  # (1,)

        out_ids = []
        for _ in range(max_len):
            pred, hidden = decoder(input_tok, hidden, encoder_outputs=encoder_outputs, src_mask=src_mask)  # (1, V)
            top1 = int(pred.argmax(1).item())
            out_ids.append(top1)
            input_tok = torch.tensor([top1], dtype=torch.long, device=device)
            if top1 == eos_idx:
                break

    # If SentencePiece vocab, detokenize pieces to a plain string
    if hasattr(tgt_vocab, "decode_pieces"):
        pieces = []
        for idx in out_ids:
            t = id_to_token(tgt_vocab, idx)
            if t in (SPECIALS['EOS'], SPECIALS['PAD']):
                break
            if t == SPECIALS['SOS']:
                continue
            pieces.append(t)
        detok_str = tgt_vocab.decode_pieces(pieces).strip()
        return detok_str  # return plain text string

    # baseline: return list of tokens
    words = []
    for idx in out_ids:
        t = id_to_token(tgt_vocab, idx)
        if t in (SPECIALS['EOS'], SPECIALS['PAD']):
            break
        if t == SPECIALS['SOS']:
            continue
        words.append(t)
    return words


def normalize_tokens(ws):
    """Normalize token list: NFC, collapse spaces via join/split."""
    s = " ".join(ws)
    s = unicodedata.normalize('NFC', s)
    s = re.sub(r'\s+', ' ', s).strip()
    return s.split()


def main():
    args = parse_args()
    cfg = load_config(args.config)

    # device
    if cfg.get('device', 'auto') == 'cpu':
        device = torch.device('cpu')
    else:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # load vocab (SentencePiece-aware if configured in YAML)
    src_vocab, tgt_vocab = load_vocab(args.vocab, args.train_csv, cfg=cfg)

    # prepare test dataset (ensure it uses the same vocabs and tokenization mode)
    use_sp = cfg.get('vocab', {}).get('tokenization', 'whitespace') == 'sentencepiece'
    test_ds = TranslationDataset(
        cfg['data']['test_csv'],
        vocab_src=src_vocab,
        vocab_tgt=tgt_vocab,
        build_vocab=False if use_sp else False,
        use_sentencepiece=use_sp,
        sp_src_model=cfg['vocab']['sp_src_model'] if use_sp else None,
        sp_tgt_model=cfg['vocab']['sp_tgt_model'] if use_sp else None
    )

    # build model and load checkpoint
    model = build_model_from_cfg(cfg, len(src_vocab.token2idx), len(tgt_vocab.token2idx), device)
    enc = model.encoder
    dec = model.decoder

    ckpt = torch.load(args.ckpt, map_location=device)
    state = ckpt.get('model_state', ckpt)
    model.load_state_dict(state)
    model.to(device)
    model.eval()

    # criterion for computing loss (same as training)
    pad_idx = tgt_vocab.token2idx[SPECIALS['PAD']]
    criterion = nn.CrossEntropyLoss(ignore_index=pad_idx)

    # iterate test set, decode, compute loss and BLEU
    refs = []
    hyps = []
    total_loss = 0.0
    n_examples = 0

    os.makedirs(os.path.dirname(args.out_csv) or ".", exist_ok=True)
    with open(args.out_csv, "w", newline="", encoding="utf-8") as out_f:
        writer = csv.writer(out_f)
        writer.writerow(["src", "ref", "pred"])

        for src_text, tgt_text in tqdm(test_ds.pairs, desc="testing"):
            # tokenise using same scheme as training
            if use_sp and hasattr(src_vocab, "encode_pieces"):
                src_ids = [src_vocab.token_to_idx(p) for p in src_vocab.encode_pieces(src_text)]
                tgt_ids_body = [tgt_vocab.token_to_idx(p) for p in tgt_vocab.encode_pieces(tgt_text)]
            else:
                src_ids = [src_vocab.token_to_idx(tok) for tok in src_text.strip().split() if tok]
                tgt_ids_body = [tgt_vocab.token_to_idx(tok) for tok in tgt_text.strip().split() if tok]

            trg_ids = [tgt_vocab.token_to_idx(SPECIALS['SOS'])] + tgt_ids_body + [tgt_vocab.token_to_idx(SPECIALS['EOS'])]

            if len(src_ids) == 0 or len(trg_ids) == 0:
                continue

            src_tensor = torch.tensor(src_ids, dtype=torch.long)
            trg_tensor = torch.tensor(trg_ids, dtype=torch.long)

            # greedy decode
            pred_output = greedy_decode(enc, dec, src_tensor, src_vocab, tgt_vocab, device, max_len=args.max_len)

            # pred_output is string if SentencePiece; else list of tokens
            if isinstance(pred_output, str):
                pred_sentence = unicodedata.normalize('NFC', pred_output.strip())
                hyp_tok_list = normalize_tokens(pred_sentence.split())
            else:
                pred_sentence = " ".join(pred_output).strip()
                hyp_tok_list = normalize_tokens(pred_output if len(pred_output) > 0 else [""])

            # compute loss: run model.forward with the reference trg and compute CE
            with torch.no_grad():
                # create batch dims
                src_b = src_tensor.unsqueeze(0).to(device)
                trg_b = trg_tensor.unsqueeze(0).to(device)
                src_lens = torch.tensor([src_b.size(1)], device=device)
                outputs = model(src_b, trg_b, src_lens=src_lens, teacher_forcing_ratio=0.0)  # (1, Lt, V)
                out_dim = outputs.size(-1)
                outputs_flat = outputs[:, 1:].reshape(-1, out_dim)  # skip SOS
                trg_flat = trg_b[:, 1:].reshape(-1)
                loss = criterion(outputs_flat, trg_flat).item()

            total_loss += loss
            n_examples += 1

            # BLEU refs/hyps (refs remain whitespace tokens; normalize for fairness)
            ref_tok_list = normalize_tokens([t for t in tgt_text.strip().split() if t])
            refs.append([ref_tok_list])
            hyps.append(hyp_tok_list if len(hyp_tok_list) > 0 else [""])

            writer.writerow([src_text, tgt_text, pred_sentence])

    avg_loss = total_loss / max(1, n_examples)
    try:
        smoothie = SmoothingFunction().method4
        bleu = corpus_bleu(refs, hyps, smoothing_function=smoothie) * 100.0
    except Exception as e:
        print("BLEU computation failed:", e)
        bleu = 0.0

    print(f"Test examples: {n_examples}")
    print(f"Avg CE loss: {avg_loss:.4f}")
    print(f"Corpus BLEU: {bleu:.2f}")
    print(f"Predictions written to {args.out_csv}")


if __name__ == "__main__":
    main()