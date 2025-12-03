"""
Train script. Usage:
python -m src.train --config /Users/sudhanshu/Desktop/Translation/configs/default.yaml
"""
import argparse
import os

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from .dataloader import TranslationDataset, collate_fn, Vocab, SPECIALS
from .models import Encoder, Decoder, Seq2Seq
from .utils import set_seed, load_config, save_checkpoint


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True)
    return ap.parse_args()


def build_model(cfg, src_vocab_size, tgt_vocab_size, device):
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


def train_epoch(model, dataloader, optimizer, criterion, device, teacher_forcing, grad_clip):
    model.train()
    epoch_loss = 0.0
    for src, trg, src_lens, tgt_lens in tqdm(dataloader, desc='train'):
        src = src.to(device)
        trg = trg.to(device)
        optimizer.zero_grad()
        outputs = model(src, trg, teacher_forcing_ratio=teacher_forcing)
        # outputs: (batch, trg_len, vocab)
        out_dim = outputs.size(-1)
        outputs_flat = outputs[:, 1:].reshape(-1, out_dim)  # skip t=0 (SOS)
        trg_flat = trg[:, 1:].reshape(-1)
        loss = criterion(outputs_flat, trg_flat)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        epoch_loss += loss.item()
    return epoch_loss / len(dataloader)


def eval_epoch(model, dataloader, criterion, device):
    model.eval()
    epoch_loss = 0.0
    with torch.no_grad():
        for src, trg, src_lens, tgt_lens in tqdm(dataloader, desc='eval'):
            src = src.to(device)
            trg = trg.to(device)
            outputs = model(src, trg, teacher_forcing_ratio=0.0)
            out_dim = outputs.size(-1)
            outputs_flat = outputs[:, 1:].reshape(-1, out_dim)
            trg_flat = trg[:, 1:].reshape(-1)
            loss = criterion(outputs_flat, trg_flat)
            epoch_loss += loss.item()
    return epoch_loss / len(dataloader)


if __name__ == '__main__':
    args = parse_args()
    cfg = load_config(args.config)
    set_seed(cfg.get('seed', 42))

    # device
    if cfg.get('device', 'auto') == 'cpu':
        device = torch.device('cpu')
    else:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # datasets (build vocab from train)
    train_ds = TranslationDataset(cfg['data']['train_csv'], build_vocab=True)
    val_ds = TranslationDataset(cfg['data']['val_csv'], vocab_src=train_ds.src_vocab, vocab_tgt=train_ds.tgt_vocab)
    test_ds = TranslationDataset(cfg['data']['test_csv'], vocab_src=train_ds.src_vocab, vocab_tgt=train_ds.tgt_vocab)

    train_loader = DataLoader(train_ds, batch_size=cfg['training']['batch_size'], shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_ds, batch_size=cfg['training']['batch_size'], shuffle=False, collate_fn=collate_fn)

    model = build_model(cfg, len(train_ds.src_vocab), len(train_ds.tgt_vocab), device)

    optimizer = torch.optim.Adam(model.parameters(), lr=cfg['training']['lr'])
    pad_idx = train_ds.tgt_vocab.token2idx[SPECIALS['PAD']]
    criterion = nn.CrossEntropyLoss(ignore_index=pad_idx)

    best_val = float('inf')
    save_path = cfg['training'].get('save_path', 'checkpoints/best.pt')
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    for epoch in range(1, cfg['training']['epochs'] + 1):
        print(f"Epoch {epoch}/{cfg['training']['epochs']}")
        train_loss = train_epoch(model, train_loader, optimizer, criterion, device,
                                 cfg['training']['teacher_forcing'], cfg['training']['grad_clip'])
        val_loss = eval_epoch(model, val_loader, criterion, device)
        print(f"Train loss: {train_loss:.4f} | Val loss: {val_loss:.4f}")
        if val_loss < best_val:
            best_val = val_loss
            save_checkpoint({'epoch': epoch, 'model_state': model.state_dict(), 'optim_state': optimizer.state_dict()}, save_path)
            print(f"Saved best model to {save_path}")

    print('Training finished')
