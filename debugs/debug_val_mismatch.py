# debug_val_mismatch.py
from src.utils import load_config
from src.dataloader import TranslationDataset, collate_fn, SPECIALS, simple_tokenize
from src.models import Encoder, Decoder, Seq2Seq
from torch.utils.data import DataLoader
import torch
import torch.nn as nn
from nltk.translate.bleu_score import corpus_bleu
from tqdm import tqdm

cfg = load_config("configs/default.yaml")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

train_ds = TranslationDataset(cfg['data']['train_csv'], build_vocab=True)
val_ds = TranslationDataset(cfg['data']['val_csv'], vocab_src=train_ds.src_vocab, vocab_tgt=train_ds.tgt_vocab)
val_loader = DataLoader(val_ds, batch_size=cfg['training']['batch_size'], collate_fn=collate_fn)

model = Seq2Seq(Encoder(len(train_ds.src_vocab.token2idx), cfg['model']['embedding_dim'],
                        cfg['model']['hidden_dim'], n_layers=cfg['model']['num_layers'],
                        rnn_type=cfg['model']['rnn_type'], dropout=cfg['model']['dropout']),
                Decoder(len(train_ds.tgt_vocab.token2idx), cfg['model']['embedding_dim'],
                        cfg['model']['hidden_dim'], n_layers=cfg['model']['num_layers'],
                        rnn_type=cfg['model']['rnn_type'], dropout=cfg['model']['dropout']),
                device).to(device)

# load best checkpoint if exists
import os
ckpt_path = "checkpoints/best.pt"
if os.path.exists(ckpt_path):
    ckpt = torch.load(ckpt_path, map_location=device)
    state = ckpt.get('model_state', ckpt)
    model.load_state_dict(state)
    print("Loaded checkpoint:", ckpt_path)
else:
    print("No checkpoint found; using random initial weights (diagnostic still valid).")

pad_idx = train_ds.tgt_vocab.token2idx[SPECIALS['PAD']]
criterion = nn.CrossEntropyLoss(ignore_index=pad_idx)

# compute TF val loss (teacher_forcing same as training)
def eval_tf(model, loader, criterion, device, tf_ratio):
    model.eval()
    s=0.0; n=0
    with torch.no_grad():
        for src, trg, *_ in tqdm(loader, desc="val_tf"):
            src=src.to(device); trg=trg.to(device)
            outputs = model(src, trg, teacher_forcing_ratio=tf_ratio)
            out_dim = outputs.size(-1)
            outputs_flat = outputs[:,1:,:].reshape(-1, out_dim)
            trg_flat = trg[:,1:].reshape(-1)
            loss = criterion(outputs_flat, trg_flat)
            s += loss.item(); n+=1
    return s/max(1,n)

# compute autoregressive val loss by decoding autoregressively for the batch
def eval_ar(model, loader, criterion, device):
    from tqdm import tqdm
    model.eval()
    s=0.0; n=0
    with torch.no_grad():
        for src, trg, *_ in tqdm(loader, desc="val_ar"):
            src=src.to(device); trg=trg.to(device)
            batch_size = src.size(0)
            # run encoder
            enc_outs, hidden = model.encoder(src)
            # initial input: SOS for each sample (we can use trg[:,0] as SOS)
            input_tok = trg[:,0].to(device)
            logits_seq = []
            for t in range(1, trg.size(1)):
                pred, hidden = model.decoder(input_tok, hidden)
                logits_seq.append(pred.unsqueeze(1))
                input_tok = pred.argmax(1)
            logits = torch.cat(logits_seq, dim=1)  # (batch, trg_len-1, vocab)
            out_dim = logits.size(-1)
            logits_flat = logits.reshape(-1, out_dim)
            trg_flat = trg[:,1:].reshape(-1)
            loss = criterion(logits_flat, trg_flat)
            s += loss.item(); n+=1
    return s/max(1,n)

# compute BLEU (greedy decode via encoder+decoder per sample)
def compute_val_bleu(model, val_ds, device):
    from nltk.translate.bleu_score import corpus_bleu
    refs=[]; hyps=[]
    model.eval()
    for s,t in tqdm(val_ds.pairs, desc="val_bleu"):
        # tokenize same as dataset (whitespace)
        src_ids = [train_ds.src_vocab.token_to_idx(tok) for tok in simple_tokenize(s)]
        if len(src_ids)==0: continue
        src_tensor = torch.tensor(src_ids, dtype=torch.long).to(device)
        # greedy decode single sample
        enc_outs, hidden = model.encoder(src_tensor.unsqueeze(0))
        input_tok = torch.tensor([train_ds.tgt_vocab.token2idx[SPECIALS['SOS']]], dtype=torch.long).to(device)
        pred_tokens=[]
        for _ in range(cfg['training'].get('max_decode_len', 50)):
            pred, hidden = model.decoder(input_tok, hidden)
            top1 = pred.argmax(1).item()
            if top1 == train_ds.tgt_vocab.token2idx[SPECIALS['EOS']]:
                break
            pred_tok = train_ds.tgt_vocab.idx2token.get(top1, SPECIALS['UNK'])
            if pred_tok == SPECIALS['SOS']: continue
            pred_tokens.append(pred_tok)
            input_tok = torch.tensor([top1], dtype=torch.long).to(device)
        ref_tok_list = [tok for tok in simple_tokenize(t)]
        hyp_tok_list = pred_tokens if len(pred_tokens)>0 else [""]
        refs.append([ref_tok_list])
        hyps.append(hyp_tok_list)
    bleu = corpus_bleu(refs, hyps) * 100.0 if len(refs)>0 else 0.0
    return bleu

print("Computing val_tf_loss ...")
val_tf = eval_tf(model, val_loader, criterion, device, cfg['training']['teacher_forcing'])
print("TF val loss:", val_tf)
print("Computing val_ar_loss ...")
val_ar = eval_ar(model, val_loader, criterion, device)
print("AR val loss:", val_ar)
print("Computing validation BLEU (greedy) ...")
bleu = compute_val_bleu(model, val_ds, device)
print("Val BLEU (greedy):", bleu)
