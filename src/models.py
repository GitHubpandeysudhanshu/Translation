"""
Encoder/Decoder and Seq2Seq wrapper supporting RNN/LSTM/GRU,
with optional Luong (dot/general) or Bahdanau (additive) attention.

Switch attention via YAML:
model:
  rnn_type: lstm
  attention: none | luong-dot | luong-general | bahdanau
"""
import torch
import torch.nn as nn
import torch.nn.utils.rnn as rnn_utils
from typing import Optional


# ----------------- Attention modules -----------------

class LuongDotAttention(nn.Module):
    """
    Luong dot-product attention.
    score(h_t, h_s) = h_t^T h_s
    """
    def __init__(self):
        super().__init__()

    def forward(self, decoder_hidden: torch.Tensor, encoder_outputs: torch.Tensor, mask: Optional[torch.Tensor] = None):
        # decoder_hidden: (num_layers, B, H) or (B, H)
        if decoder_hidden.dim() == 3:
            h_t = decoder_hidden[-1]  # (B, H)
        else:
            h_t = decoder_hidden      # (B, H)

        scores = torch.bmm(encoder_outputs, h_t.unsqueeze(2)).squeeze(2)  # (B, L)
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float('-inf'))
        attn_weights = torch.softmax(scores, dim=-1)  # (B, L)
        context = torch.bmm(attn_weights.unsqueeze(1), encoder_outputs).squeeze(1)  # (B, H)
        return context, attn_weights


class LuongGeneralAttention(nn.Module):
    """
    Luong general attention.
    score(h_t, h_s) = (W_a h_t)^T h_s
    """
    def __init__(self, hidden_dim: int):
        super().__init__()
        self.Wa = nn.Linear(hidden_dim, hidden_dim, bias=False)

    def forward(self, decoder_hidden: torch.Tensor, encoder_outputs: torch.Tensor, mask: Optional[torch.Tensor] = None):
        if decoder_hidden.dim() == 3:
            h_t = decoder_hidden[-1]  # (B, H)
        else:
            h_t = decoder_hidden      # (B, H)

        h_t_proj = self.Wa(h_t)  # (B, H)
        scores = torch.bmm(encoder_outputs, h_t_proj.unsqueeze(2)).squeeze(2)  # (B, L)
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float('-inf'))
        attn_weights = torch.softmax(scores, dim=-1)  # (B, L)
        context = torch.bmm(attn_weights.unsqueeze(1), encoder_outputs).squeeze(1)  # (B, H)
        return context, attn_weights


class BahdanauAttention(nn.Module):
    """
    Bahdanau additive attention (a.k.a. concat attention).
    score(h_t, h_s) = v_a^T tanh(W_h h_s + W_t h_t)
    """
    def __init__(self, hidden_dim: int, attn_dim: Optional[int] = None):
        super().__init__()
        attn_dim = attn_dim or hidden_dim
        self.W_h = nn.Linear(hidden_dim, attn_dim, bias=False)  # encoder side
        self.W_t = nn.Linear(hidden_dim, attn_dim, bias=False)  # decoder side
        self.v_a = nn.Linear(attn_dim, 1, bias=False)

    def forward(self, decoder_hidden: torch.Tensor, encoder_outputs: torch.Tensor, mask: Optional[torch.Tensor] = None):
        # decoder_hidden: (num_layers, B, H) or (B, H)
        if decoder_hidden.dim() == 3:
            h_t = decoder_hidden[-1]  # (B, H)
        else:
            h_t = decoder_hidden      # (B, H)

        # Transform encoder outputs: (B, L, attn_dim)
        Wh_hs = self.W_h(encoder_outputs)
        # Transform decoder hidden and broadcast: (B, 1, attn_dim) -> (B, L, attn_dim)
        Wt_ht = self.W_t(h_t).unsqueeze(1).expand_as(Wh_hs)
        # Additive score and projection: (B, L, attn_dim) -> (B, L, 1) -> (B, L)
        energies = torch.tanh(Wh_hs + Wt_ht)
        scores = self.v_a(energies).squeeze(-1)  # (B, L)

        if mask is not None:
            scores = scores.masked_fill(mask == 0, float('-inf'))

        attn_weights = torch.softmax(scores, dim=-1)  # (B, L)
        context = torch.bmm(attn_weights.unsqueeze(1), encoder_outputs).squeeze(1)  # (B, H)
        return context, attn_weights


# ----------------- Encoder -----------------

class Encoder(nn.Module):
    def __init__(self, vocab_size, emb_dim, hid_dim, n_layers=1, rnn_type='lstm', dropout=0.1):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.rnn_type = rnn_type.lower()
        rnn_cls = {'rnn': nn.RNN, 'lstm': nn.LSTM, 'gru': nn.GRU}[self.rnn_type]
        self.rnn = rnn_cls(
            emb_dim,
            hid_dim,
            num_layers=n_layers,
            dropout=dropout if n_layers > 1 else 0.0,
            batch_first=True
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, src, src_lens=None):
        embedded = self.dropout(self.embedding(src))  # (B, L, E)
        if src_lens is not None:
            packed = rnn_utils.pack_padded_sequence(
                embedded, src_lens.cpu(), batch_first=True, enforce_sorted=False    # just to efficiently handle padding
            )
            outputs, hidden = self.rnn(packed)
            outputs, _ = rnn_utils.pad_packed_sequence(outputs, batch_first=True)  # (B, L, H)
        else:
            outputs, hidden = self.rnn(embedded)  # (B, L, H)
        return outputs, hidden


# ----------------- Decoder (with optional attention) -----------------

class Decoder(nn.Module):
    def __init__(self, vocab_size, emb_dim, hid_dim, n_layers=1, rnn_type='lstm', dropout=0.1, attention: str = 'none'):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.rnn_type = rnn_type.lower()
        rnn_cls = {'rnn': nn.RNN, 'lstm': nn.LSTM, 'gru': nn.GRU}[self.rnn_type]
        self.rnn = rnn_cls(
            emb_dim,
            hid_dim,
            num_layers=n_layers,
            dropout=dropout if n_layers > 1 else 0.0,
            batch_first=True
        )

        # Attention selection
        self.attention_type = (attention or 'none').lower()
        if self.attention_type == 'luong-dot':
            self.attn = LuongDotAttention()
            out_in_dim = hid_dim + hid_dim
        elif self.attention_type == 'luong-general':
            self.attn = LuongGeneralAttention(hid_dim)
            out_in_dim = hid_dim + hid_dim
        elif self.attention_type == 'bahdanau':
            self.attn = BahdanauAttention(hid_dim)
            out_in_dim = hid_dim + hid_dim
        else:
            self.attn = None
            out_in_dim = hid_dim

        self.fc_out = nn.Linear(out_in_dim, vocab_size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, input_token, hidden, encoder_outputs=None, src_mask=None):
        """
        input_token: (B,) next input id
        hidden: RNN hidden; for LSTM it's tuple (h, c)
        encoder_outputs: (B, L, H) optional, required if attention is used
        src_mask: (B, L) 1 for valid tokens, 0 for PAD (optional)
        Returns: (logits: (B, V), hidden)
        """
        input_token = input_token.unsqueeze(1)                # (B, 1)
        embedded = self.dropout(self.embedding(input_token))  # (B, 1, E)
        output, hidden = self.rnn(embedded, hidden)           # output: (B, 1, H)
        dec_h = output.squeeze(1)                             # (B, H)

        if self.attn is not None and encoder_outputs is not None:
            core_hidden = hidden[0] if isinstance(hidden, tuple) else hidden  # (num_layers, B, H) or (B, H)
            context, attn_w = self.attn(core_hidden, encoder_outputs, mask=src_mask)  # (B, H)
            dec_h = torch.cat([dec_h, context], dim=-1)       # (B, 2H)

        pred = self.fc_out(dec_h)                             # (B, V)
        return pred, hidden


# ----------------- Seq2Seq wrapper -----------------

class Seq2Seq(nn.Module):
    def __init__(self, encoder: Encoder, decoder: Decoder, device):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.device = device

    def forward(self, src, trg, src_lens=None, teacher_forcing_ratio=0.5):
        """
        src: (B, Ls)
        trg: (B, Lt)
        src_lens: (B,) lengths tensor true length of each src sequence in the batch
        teacher_forcing_ratio: probability to use teacher forcing
        """
        B = src.size(0)
        Lt = trg.size(1)
        V = self.decoder.fc_out.out_features

        outputs = torch.zeros(B, Lt, V, device=self.device)

        # Encoder
        encoder_outputs, hidden = self.encoder(src, src_lens)  # (B, Ls, H)

        # Attention mask: 1 for real tokens, 0 for PAD (PAD assumed idx 0)
        src_mask = (src != 0).to(self.device) if src_lens is not None else None

        # initial token is SOS at trg[:, 0]
        input_token = trg[:, 0]

        for t in range(1, Lt):
            pred, hidden = self.decoder(
                input_token,
                hidden,
                encoder_outputs=encoder_outputs,
                src_mask=src_mask
            )
            outputs[:, t] = pred
            teacher_force = torch.rand(1).item() < teacher_forcing_ratio
            top1 = pred.argmax(1)
            input_token = trg[:, t] if teacher_force else top1

        return outputs