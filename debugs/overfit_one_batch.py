# overfit_one_batch.py
import torch, time
from src.utils import load_config
from src.dataloader import TranslationDataset, collate_fn
from torch.utils.data import DataLoader
from src.models import Encoder, Decoder, Seq2Seq
import torch.nn as nn

cfg = load_config("configs/default.yaml")
ds = TranslationDataset(cfg['data']['train_csv'], build_vocab=True)
loader = DataLoader(ds, batch_size=4, collate_fn=collate_fn, shuffle=True)
src_b, tgt_b, _, _ = next(iter(loader))
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = Seq2Seq(Encoder(len(ds.src_vocab.token2idx), cfg['model']['embedding_dim'], cfg['model']['hidden_dim'],
                        n_layers=cfg['model']['num_layers'], rnn_type=cfg['model']['rnn_type']),
                Decoder(len(ds.tgt_vocab.token2idx), cfg['model']['embedding_dim'], cfg['model']['hidden_dim'],
                        n_layers=cfg['model']['num_layers'], rnn_type=cfg['model']['rnn_type']),
                device).to(device)
opt = torch.optim.Adam(model.parameters(), lr=1e-3)
pad_idx = ds.tgt_vocab.token2idx['<pad>']
crit = nn.CrossEntropyLoss(ignore_index=pad_idx)

model.train()
src_b = src_b.to(device); tgt_b = tgt_b.to(device)

print("Starting overfit test (100 steps) on one batch...")
for i in range(1, 101):
    opt.zero_grad()
    out = model(src_b, tgt_b, teacher_forcing_ratio=0.5)
    out_dim = out.size(-1)
    out_flat = out[:,1:,:].reshape(-1, out_dim)
    tgt_flat = tgt_b[:,1:].reshape(-1)
    loss = crit(out_flat, tgt_flat)
    loss.backward()
    opt.step()
    if i % 10 == 0 or i==1:
        print(f"step {i:03d} loss {loss.item():.4f}")
