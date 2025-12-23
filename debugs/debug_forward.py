# debug_forward.py
import torch
from src.utils import load_config
from src.dataloader import TranslationDataset, collate_fn
from torch.utils.data import DataLoader
from src.models import Encoder, Decoder, Seq2Seq
import torch.nn as nn



SPECIALS = {
    'PAD': '<pad>',
    'SOS': '<sos>',
    'EOS': '<eos>',
    'UNK': '<unk>'
}



cfg = load_config("configs/default.yaml")
ds = TranslationDataset(cfg['data']['train_csv'], build_vocab=True)
loader = DataLoader(ds, batch_size=2, collate_fn=collate_fn, shuffle=False)
src_b, tgt_b, src_lens, tgt_lens = next(iter(loader))

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = Seq2Seq(Encoder(len(ds.src_vocab.token2idx), cfg['model']['embedding_dim'], cfg['model']['hidden_dim'],
                        n_layers=cfg['model']['num_layers'], rnn_type=cfg['model']['rnn_type']),
                Decoder(len(ds.tgt_vocab.token2idx), cfg['model']['embedding_dim'], cfg['model']['hidden_dim'],
                        n_layers=cfg['model']['num_layers'], rnn_type=cfg['model']['rnn_type']),
                device).to(device)
model.eval()
src_b = src_b.to(device)
tgt_b = tgt_b.to(device)

with torch.no_grad():
    outputs = model(src_b, tgt_b, teacher_forcing_ratio=0.0)
print("outputs.shape:", outputs.shape)   # expect (B, trg_len, vocab)
print("sample logits [0,1,:5]:", outputs[0,1,:5])  # first sample, time 1, first 5 logits

# Compute CE on this batch (skip SOS)
pad_idx = ds.tgt_vocab.token2idx[SPECIALS['PAD']]
crit = nn.CrossEntropyLoss(ignore_index=pad_idx)
out_dim = outputs.size(-1)
outputs_flat = outputs[:,1:,:].reshape(-1, out_dim)
tgt_flat = tgt_b[:,1:].reshape(-1)
loss = crit(outputs_flat, tgt_flat)
print("CE loss:", loss.item())
