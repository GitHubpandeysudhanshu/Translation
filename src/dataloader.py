"""
Dataset, Vocab and collate functions for reading CSVs with columns `src,tgt`.
"""
from typing import List
import pandas as pd
import torch
from torch.utils.data import Dataset

SPECIALS = {
    'PAD': '<pad>',
    'SOS': '<sos>',
    'EOS': '<eos>',
    'UNK': '<unk>'
}


class Vocab:
    def __init__(self, min_freq=1, max_size=None):
        self.token2idx = {}
        self.idx2token = {}
        self.freqs = {}
        self.min_freq = min_freq
        self.max_size = max_size
        # Keep track of specials in freqs so build() can ignore them properly
        for t in [SPECIALS['PAD'], SPECIALS['SOS'], SPECIALS['EOS'], SPECIALS['UNK']]:
            # ensure they exist in freqs with high freq so they survive min_freq filter
            self.freqs[t] = 10**9

    def add_token(self, token):
        self.freqs[token] = self.freqs.get(token, 0) + 1

    def build(self):
        # sort by freq (desc), tie-breaker token lexicographic
        items = [(tok, f) for tok, f in self.freqs.items() if f >= self.min_freq and tok not in {SPECIALS['PAD'], SPECIALS['SOS'], SPECIALS['EOS'], SPECIALS['UNK']}]
        items.sort(key=lambda x: (-x[1], x[0]))
        # seed token2idx with specials
        self.token2idx = {
            SPECIALS['PAD']: 0,
            SPECIALS['SOS']: 1,
            SPECIALS['EOS']: 2,
            SPECIALS['UNK']: 3
        }
        idx = 4
        for tok, f in items:
            if self.max_size and idx >= self.max_size:
                break
            self.token2idx[tok] = idx
            idx += 1
        self.idx2token = {i: t for t, i in self.token2idx.items()}

    def __len__(self):
        return len(self.token2idx)

    def token_to_idx(self, token):
        return self.token2idx.get(token, self.token2idx[SPECIALS['UNK']])

    def idx_to_token(self, idx):
        return self.idx2token.get(idx, SPECIALS['UNK'])


def simple_tokenize(text: str) -> List[str]:
    # very simple whitespace tokenizer; keep punctuation attached to tokens
    return [t for t in text.strip().split() if t]


class TranslationDataset(Dataset):
    def __init__(self, csv_path, src_field='src', tgt_field='tgt', vocab_src: Vocab = None, vocab_tgt: Vocab = None, build_vocab=False):
        df = pd.read_csv(csv_path)
        self.pairs = []
        for _, r in df.iterrows():
            s = str(r[src_field]).strip()
            t = str(r[tgt_field]).strip()
            if not s or not t:
                continue
            self.pairs.append((s, t))

        self.src_vocab = vocab_src
        self.tgt_vocab = vocab_tgt
        if build_vocab:
            self._build_vocabs()

    def _build_vocabs(self):
        vs = Vocab()
        vt = Vocab()
        for s, t in self.pairs:
            for tok in simple_tokenize(s):
                vs.add_token(tok)
            for tok in simple_tokenize(t):
                vt.add_token(tok)
        vs.build()
        vt.build()
        self.src_vocab = vs
        self.tgt_vocab = vt

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        s, t = self.pairs[idx]
        s_tok = [self.src_vocab.token_to_idx(tok) for tok in simple_tokenize(s)]
        t_tok = [self.tgt_vocab.token_to_idx(SPECIALS['SOS'])] + [self.tgt_vocab.token_to_idx(tok) for tok in simple_tokenize(t)] + [self.tgt_vocab.token_to_idx(SPECIALS['EOS'])]
        return torch.tensor(s_tok, dtype=torch.long), torch.tensor(t_tok, dtype=torch.long)


def collate_fn(batch):
    # batch: list of (src_tensor, tgt_tensor)
    srcs, tgts = zip(*batch)
    src_lens = [s.size(0) for s in srcs]
    tgt_lens = [t.size(0) for t in tgts]
    max_src = max(src_lens)
    max_tgt = max(tgt_lens)

    padded_src = torch.zeros(len(batch), max_src, dtype=torch.long)
    padded_tgt = torch.zeros(len(batch), max_tgt, dtype=torch.long)

    for i, s in enumerate(srcs):
        padded_src[i, : s.size(0)] = s
    for i, t in enumerate(tgts):
        padded_tgt[i, : t.size(0)] = t

    return padded_src, padded_tgt, torch.tensor(src_lens), torch.tensor(tgt_lens)
