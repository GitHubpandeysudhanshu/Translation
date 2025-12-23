from src.dataloader import TranslationDataset, simple_tokenize, SPECIALS

ds = TranslationDataset("/inwdata2a/sudhanshu/.venv/lib128/data/iitb_train.csv", build_vocab=True)

print("Total samples:", len(ds))

# Print the first raw pair
print("\nRaw Pair:")
print("SRC:", ds.pairs[0][0])
print("TGT:", ds.pairs[0][1])

# Print its tokenization
src_tokens = simple_tokenize(ds.pairs[0][0])
tgt_tokens = simple_tokenize(ds.pairs[0][1])

print("\nTokenized:")
print("SRC:", src_tokens)
print("TGT:", tgt_tokens)

# Print vocabulary indices
print("\nIDs:")
print("SRC IDs:", [ds.src_vocab.token_to_idx(t) for t in src_tokens])
print("TGT IDs:", [ds.tgt_vocab.token_to_idx(t) for t in tgt_tokens])

# Print full __getitem__ output
src_tensor, tgt_tensor = ds[0]
print("\n__getitem__ returns:")
print("SRC tensor:", src_tensor)
print("TGT tensor:", tgt_tensor)
