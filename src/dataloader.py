"""
Dataset, Vocab and collate functions.

Now supports two tokenization modes:
- Whitespace tokens (original baseline)
- SentencePiece subwords via SPVocab (when configured)

CSV columns expected: `src,tgt`
"""
from typing import List, Optional, Tuple
import pandas as pd
import torch
from torch.utils.data import Dataset

from .tokenization import SPVocab  # SentencePiece-backed vocab wrapper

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
        items = [(tok, f) for tok, f in self.freqs.items()
                 if f >= self.min_freq and tok not in {SPECIALS['PAD'], SPECIALS['SOS'], SPECIALS['EOS'], SPECIALS['UNK']}]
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
    def __init__(self,
                 csv_path: str,
                 src_field: str = 'src',
                 tgt_field: str = 'tgt',
                 vocab_src: Optional[object] = None,
                 vocab_tgt: Optional[object] = None,
                 build_vocab: bool = False,
                 use_sentencepiece: bool = False,
                 sp_src_model: Optional[str] = None,
                 sp_tgt_model: Optional[str] = None,
                 sp_max_size: Optional[int] = None):
        """
        If use_sentencepiece=True, provide sp_src_model and sp_tgt_model (paths to .model files).
        In that case, SPVocab will be constructed for src and tgt and build_vocab is ignored.
        """
        df = pd.read_csv(csv_path)
        self.pairs: List[Tuple[str, str]] = []
        for _, r in df.iterrows():
            s = str(r[src_field]).strip()
            t = str(r[tgt_field]).strip()
            if not s or not t:
                continue
            self.pairs.append((s, t))

        self.use_sentencepiece = use_sentencepiece

        if self.use_sentencepiece:
            if not sp_src_model or not sp_tgt_model:
                raise RuntimeError("use_sentencepiece=True requires sp_src_model and sp_tgt_model paths.")
            # Build SPVocab wrappers (PAD=0, SOS=1, EOS=2, UNK=3)
            self.src_vocab = SPVocab(sp_src_model, max_size=sp_max_size)
            self.tgt_vocab = SPVocab(sp_tgt_model, max_size=sp_max_size)
        else:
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
        if self.use_sentencepiece and hasattr(self.src_vocab, "encode_pieces"):
            # SentencePiece path
            s_pieces = self.src_vocab.encode_pieces(s)  # list[str]
            t_pieces = self.tgt_vocab.encode_pieces(t)
            s_tok = [self.src_vocab.token_to_idx(p) for p in s_pieces]
            t_tok = [self.tgt_vocab.token_to_idx(SPECIALS['SOS'])] + \
                    [self.tgt_vocab.token_to_idx(p) for p in t_pieces] + \
                    [self.tgt_vocab.token_to_idx(SPECIALS['EOS'])]
        else:
            # Whitespace baseline path
            s_tok = [self.src_vocab.token_to_idx(tok) for tok in simple_tokenize(s)]
            t_tok = [self.tgt_vocab.token_to_idx(SPECIALS['SOS'])] + \
                    [self.tgt_vocab.token_to_idx(tok) for tok in simple_tokenize(t)] + \
                    [self.tgt_vocab.token_to_idx(SPECIALS['EOS'])]
        return torch.tensor(s_tok, dtype=torch.long), torch.tensor(t_tok, dtype=torch.long)


def collate_fn(batch):
    # batch: list of (src_tensor, tgt_tensor)
    srcs, tgts = zip(*batch)   # makes two tuples of tensors [src1, src2,...], [tgt1, tgt2,...]
    src_lens = [s.size(0) for s in srcs]
    tgt_lens = [t.size(0) for t in tgts]
    max_src = max(src_lens)
    max_tgt = max(tgt_lens)

    padded_src = torch.zeros(len(batch), max_src, dtype=torch.long)  # PAD=0
    padded_tgt = torch.zeros(len(batch), max_tgt, dtype=torch.long)  # PAD=0

    for i, s in enumerate(srcs):
        padded_src[i, : s.size(0)] = s
    for i, t in enumerate(tgts):
        padded_tgt[i, : t.size(0)] = t

    return padded_src, padded_tgt, torch.tensor(src_lens), torch.tensor(tgt_lens)