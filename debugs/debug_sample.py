# debug_sample.py
import torch
from src.dataloader import TranslationDataset, simple_tokenize, collate_fn, SPECIALS
from torch.utils.data import DataLoader
from src.models import Encoder, Decoder, Seq2Seq
from src.utils import load_config

cfg = load_config("configs/default.yaml")
ds = TranslationDataset(cfg['data']['train_csv'], build_vocab=True)
print("Num samples:", len(ds))
print("Sample raw pair [0]:")
print("SRC:", ds.pairs[0][0])
print("TGT:", ds.pairs[0][1])

# tokens
src_toks = simple_tokenize(ds.pairs[0][0])
tgt_toks = simple_tokenize(ds.pairs[0][1])
print("Tokenized src:", src_toks)
print("Tokenized tgt:", tgt_toks)

# ids
src_ids = [ds.src_vocab.token_to_idx(t) for t in src_toks]
tgt_ids = [ds.tgt_vocab.token_to_idx(t) for t in tgt_toks]
print("SRC ids:", src_ids)
print("TGT ids:", tgt_ids)

# __getitem__ output
s_tensor, t_tensor = ds[0]
print("__getitem__ src tensor:", s_tensor, s_tensor.shape)
print("__getitem__ tgt tensor:", t_tensor, t_tensor.shape)

# quick batch
loader = DataLoader(ds, batch_size=4, collate_fn=collate_fn, shuffle=False)
src_b, tgt_b, src_lens, tgt_lens = next(iter(loader))
print("\nBatch shapes:", src_b.shape, tgt_b.shape)
print("src_lens:", src_lens)
print("tgt_lens:", tgt_lens)
print("First batch, first sample tokens (ids):", src_b[0], tgt_b[0])
