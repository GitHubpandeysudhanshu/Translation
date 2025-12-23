"""
Test / inference script.

Loads:
 - model checkpoint (state_dict)
 - vocab file (checkpoints/vocab.pt) OR supply --train_csv to rebuild vocab

Runs greedy decoding on test.csv and:
 - computes cross-entropy loss on test references (same scheme as training)
 - computes corpus BLEU (nltk) and prints it
 - writes predictions to predictions.csv with columns: src,ref,pred

Usage examples:
# if you previously saved vocab:
python -m src.test --config /Users/sudhanshu/Desktop/Translation/configs/default.yaml --ckpt checkpoints/best.pt --vocab checkpoints/vocab.pt

# if you didn't save vocab but still have train.csv:
python -m src.test --config /Users/sudhanshu/Desktop/Translation/configs/default.yaml --ckpt checkpoints/best.pt --train_csv /Users/sudhanshu/Desktop/Translation/data/iitb_train.csv

Notes:
 - This uses greedy decoding (argmax) and stops on <eos> or after max_len.
"""
import argparse
import csv
import os
import torch
import torch.nn as nn
from tqdm import tqdm
from nltk.translate.bleu_score import corpus_bleu

from .utils import load_config
from .dataloader import TranslationDataset, Vocab, SPECIALS
from .models import Encoder, Decoder, Seq2Seq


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
    enc = Encoder(src_vocab_size,
                  cfg['model']['embedding_dim'],
                  cfg['model']['hidden_dim'],
                  n_layers=cfg['model']['num_layers'],
                  rnn_type=cfg['model']['rnn_type'],
                  dropout=cfg['model']['dropout'])
    dec = Decoder(tgt_vocab_size,
                  cfg['model']['embedding_dim'],
                  cfg['model']['hidden_dim'],
                  n_layers=cfg['model']['num_layers'],
                  rnn_type=cfg['model']['rnn_type'],
                  dropout=cfg['model']['dropout'])
    model = Seq2Seq(enc, dec, device).to(device)
    return model


def load_vocab(vocab_path=None, train_csv=None):
    """
    Loads saved vocab (dict with token->idx). Returns two Vocab-like objects
    that have token_to_idx and idx2token / idx_to_token available.
    """
    if vocab_path and os.path.exists(vocab_path):
        d = torch.load(vocab_path, map_location='cpu')
        src_vocab = Vocab()
        tgt_vocab = Vocab()
        # d expected to contain 'src_token2idx' and 'tgt_token2idx'
        if 'src_token2idx' in d and 'tgt_token2idx' in d:
            src_vocab.token2idx = d['src_token2idx']
            # create reverse map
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
        raise RuntimeError("No vocab found. Provide --vocab or --train_csv to rebuild vocab.")


def id_to_token(vocab, idx):
    """
    Robust mapping from index -> token string.
    Accepts Vocab objects that either:
     - have attribute 'idx2token' (dict idx -> token), or
     - have a callable method 'idx_to_token(idx)'.
    """
    if idx is None:
        return SPECIALS['UNK']
    # prefer dict attribute
    if hasattr(vocab, 'idx2token') and isinstance(getattr(vocab, 'idx2token'), dict):
        return vocab.idx2token.get(idx, SPECIALS['UNK'])
    # fallback to callable method
    if hasattr(vocab, 'idx_to_token') and callable(getattr(vocab, 'idx_to_token')):
        try:
            return vocab.idx_to_token(idx)
        except Exception:
            return SPECIALS['UNK']
    # as last resort, try attribute name idx_to_token (some older code might set this)
    if hasattr(vocab, 'idx_to_token') and isinstance(getattr(vocab, 'idx_to_token'), dict):
        return vocab.idx_to_token.get(idx, SPECIALS['UNK'])
    return SPECIALS['UNK']


def greedy_decode(encoder, decoder, src_tensor, src_vocab, tgt_vocab, device, max_len=100):
    """
    src_tensor: 1D tensor of token ids (torch.LongTensor)
    returns: list of token strings (words)
    """
    encoder.eval()
    decoder.eval()
    src_tensor = src_tensor.unsqueeze(0).to(device)  # (1, src_len)
    with torch.no_grad():
        enc_outs, hidden = encoder(src_tensor)
        input_tok = torch.tensor([tgt_vocab.token2idx[SPECIALS['SOS']]], dtype=torch.long, device=device)  # (1,)
        tokens = []
        for _ in range(max_len):
            pred, hidden = decoder(input_tok, hidden)  # pred: (1, vocab)
            top1 = pred.argmax(1).item()
            tokens.append(top1)
            input_tok = torch.tensor([top1], dtype=torch.long, device=device)
            if top1 == tgt_vocab.token2idx[SPECIALS['EOS']]:
                break
    # map ids to token strings
    words = []
    for idx in tokens:
        t = id_to_token(tgt_vocab, idx)
        if t in (SPECIALS['EOS'], SPECIALS['PAD']):
            break
        if t == SPECIALS['SOS']:
            continue
        words.append(t)
    return words


def ids_to_sentence(ids_list, vocab):
    words = []
    for idx in ids_list:
        t = id_to_token(vocab, idx)
        if t in (SPECIALS['EOS'], SPECIALS['PAD']):
            break
        if t == SPECIALS['SOS']:
            continue
        words.append(t)
    return " ".join(words)


def main():
    args = parse_args()
    cfg = load_config(args.config)

    # device
    if cfg.get('device', 'auto') == 'cpu':
        device = torch.device('cpu')
    else:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # load or rebuild vocab
    src_vocab, tgt_vocab = load_vocab(args.vocab, args.train_csv)

    # prepare test dataset (ensure it uses the same vocabs)
    test_ds = TranslationDataset(cfg['data']['test_csv'], vocab_src=src_vocab, vocab_tgt=tgt_vocab)

    # build model and load checkpoint
    model = build_model_from_cfg(cfg, len(src_vocab.token2idx), len(tgt_vocab.token2idx), device)
    enc = model.encoder
    dec = model.decoder

    ckpt = torch.load(args.ckpt, map_location=device)
    # ckpt might store 'model_state' or the state dict directly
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
    out_f = open(args.out_csv, "w", newline="", encoding="utf-8")
    writer = csv.writer(out_f)
    writer.writerow(["src", "ref", "pred"])

    # test_ds.pairs is list of (src_text, tgt_text)
    for src_text, tgt_text in tqdm(test_ds.pairs, desc="testing"):
        # tokenise & convert to ids using vocabs (same tokenization as training: whitespace)
        src_ids = [src_vocab.token_to_idx(tok) for tok in src_text.strip().split() if tok]
        trg_ids = [tgt_vocab.token_to_idx(SPECIALS['SOS'])] + [tgt_vocab.token_to_idx(tok) for tok in tgt_text.strip().split() if tok] + [tgt_vocab.token_to_idx(SPECIALS['EOS'])]

        if len(src_ids) == 0 or len(trg_ids) == 0:
            continue

        src_tensor = torch.tensor(src_ids, dtype=torch.long)
        trg_tensor = torch.tensor(trg_ids, dtype=torch.long)

        # greedy decode
        pred_tokens = greedy_decode(enc, dec, src_tensor, src_vocab, tgt_vocab, device, max_len=args.max_len)
        pred_sentence = " ".join(pred_tokens).strip()

        # compute loss: run model.forward with the reference trg (same as training) and compute CE
        with torch.no_grad():
            # create batch dims
            src_b = src_tensor.unsqueeze(0).to(device)
            trg_b = trg_tensor.unsqueeze(0).to(device)
            outputs = model(src_b, trg_b, teacher_forcing_ratio=0.0)  # (1, trg_len, vocab)
            out_dim = outputs.size(-1)
            outputs_flat = outputs[:, 1:].reshape(-1, out_dim)  # skip SOS
            trg_flat = trg_b[:, 1:].reshape(-1)
            loss = criterion(outputs_flat, trg_flat).item()

        total_loss += loss
        n_examples += 1

        # prepare BLEU references/hypotheses
        ref_tok_list = [t for t in tgt_text.strip().split() if t]
        hyp_tok_list = pred_tokens if len(pred_tokens) > 0 else [""]  # ensure not empty

        refs.append([ref_tok_list])  # corpus_bleu expects list of references per sentence
        hyps.append(hyp_tok_list)

        writer.writerow([src_text, tgt_text, pred_sentence])

    out_f.close()

    avg_loss = total_loss / max(1, n_examples)
    try:
        bleu = corpus_bleu(refs, hyps) * 100.0
    except Exception as e:
        print("BLEU computation failed:", e)
        bleu = 0.0

    print(f"Test examples: {n_examples}")
    print(f"Avg CE loss: {avg_loss:.4f}")
    print(f"Corpus BLEU: {bleu:.2f}")

    print(f"Predictions written to {args.out_csv}")


if __name__ == "__main__":
    main()
