import torch
from src.models import Encoder, Decoder, Seq2Seq

batch_size = 4
src_len = 7
trg_len = 9
src_vocab_size = 12000
tgt_vocab_size = 16000
emb_dim = 256
hid_dim = 512
n_layers = 2
device = torch.device('cpu')

enc = Encoder(src_vocab_size, emb_dim, hid_dim, n_layers=n_layers, rnn_type='lstm', dropout=0.0)
dec = Decoder(tgt_vocab_size, emb_dim, hid_dim, n_layers=n_layers, rnn_type='lstm', dropout=0.0)
model = Seq2Seq(enc, dec, device)

# fake batch of token ids
src = torch.randint(0, src_vocab_size, (batch_size, src_len), dtype=torch.long)
trg = torch.randint(0, tgt_vocab_size, (batch_size, trg_len), dtype=torch.long)

print("INPUT src shape:", src.shape)
print("INPUT trg shape:", trg.shape)

# run encoder manually to inspect
embedded = enc.embedding(src)
print("embedded shape:", embedded.shape)               # (B, T_src, emb_dim)
enc_outs, hidden = enc.rnn(embedded)
print("encoder outputs shape:", enc_outs.shape)        # (B, T_src, hid_dim)
if isinstance(hidden, tuple):
    h_n, c_n = hidden
    print("h_n shape:", h_n.shape)                     # (n_layers, B, hid_dim)
    print("c_n shape:", c_n.shape)

# run decoder one step
input_token = trg[:, 0]   # SOS (fake)
input_token = input_token.unsqueeze(1)  # but decoder will unsqueeze internally
embedded_dec = dec.embedding(input_token)
print("decoder embedded (1 step) shape:", embedded_dec.shape)  # (B, 1, emb_dim)
out, hid2 = dec.rnn(embedded_dec, hidden)
print("decoder rnn output shape:", out.shape)                  # (B, 1, hid_dim)
pred = dec.fc_out(out.squeeze(1))
print("pred logits shape:", pred.shape)                       # (B, vocab_tgt_size)

# run full forward (seq2seq)
out_full = model(src, trg, teacher_forcing_ratio=0.0)
print("Full forward outputs shape:", out_full.shape)          # (B, T_trg, vocab_tgt_size)
