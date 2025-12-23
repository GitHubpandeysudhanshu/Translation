"""
SentencePiece-based subword tokenization utilities for MT.

Features:
- Train separate SentencePiece models for src and tgt from a CSV (columns: src,tgt)
- Load processors and build Vocab-like wrappers compatible with existing code
- Encode/decode helpers

Integration approach:
- Keep PAD/SOS/EOS/UNK indices consistent with your current pipeline:
  PAD=0, SOS=1, EOS=2, UNK=3
- Map SentencePiece pieces to indices starting from 4
- During dataset __getitem__, use SentencePiece to segment text into pieces (strings),
  then map each piece string via the SPVocab.token_to_idx()

Run:
python -m src.tokenization --train_csv /inwdata2a/sudhanshu/.venv/lib128/data/iitb_train.csv --out_dir /inwdata2a/sudhanshu/.venv/lib128/spm --src_vocab_size 8000 --tgt_vocab_size 8000 --model_type bpe  

Requires: pip install sentencepiece
"""
import os
import csv
from typing import List, Tuple, Optional

import sentencepiece as spm


# Match your project's SPECIALS
SPECIALS = {
    'PAD': '<pad>',
    'SOS': '<sos>',
    'EOS': '<eos>',
    'UNK': '<unk>',
}


def _write_corpus_from_csv(csv_path: str, field: str, out_txt: str) -> int:
    """Extract one column to a plain text file, one sentence per line."""
    count = 0
    with open(csv_path, "r", encoding="utf-8") as f_in, open(out_txt, "w", encoding="utf-8") as f_out:
        reader = csv.DictReader(f_in)
        if field not in reader.fieldnames:
            raise RuntimeError(f"CSV {csv_path} missing field '{field}'. Found: {reader.fieldnames}")
        for row in reader:
            text = str(row[field]).strip()
            if not text:
                continue
            f_out.write(text + "\n")
            count += 1
    return count


def train_sentencepiece_from_csv(train_csv: str,
                                 src_field: str = "src",
                                 tgt_field: str = "tgt",
                                 out_dir: str = "spm",
                                 src_vocab_size: int = 8000,
                                 tgt_vocab_size: int = 8000,
                                 model_type: str = "bpe",        # options: bpe, unigram, char, word
                                 character_coverage: float = 0.9995,
                                 user_defined_symbols: Optional[List[str]] = None) -> Tuple[str, str]:
    """
    Train two SentencePiece models (src and tgt) from a single train CSV.

    Returns: (src_model_path, tgt_model_path)
    """
    os.makedirs(out_dir, exist_ok=True)
    src_txt = os.path.join(out_dir, "src_corpus.txt")
    tgt_txt = os.path.join(out_dir, "tgt_corpus.txt")
    n_src = _write_corpus_from_csv(train_csv, src_field, src_txt)
    n_tgt = _write_corpus_from_csv(train_csv, tgt_field, tgt_txt)
    print(f"[SPM] wrote {n_src} src lines to {src_txt}, {n_tgt} tgt lines to {tgt_txt}")

    # Ensure specials exist in the model vocabulary (as pieces)
    # We will still map PAD/SOS/EOS/UNK to indices 0..3 in our own Vocab,
    # but including them as SentencePiece pieces helps decoding consistency.
    if user_defined_symbols is None:
        user_defined_symbols = [SPECIALS['PAD'], SPECIALS['SOS'], SPECIALS['EOS']]

    # Train src
    src_prefix = os.path.join(out_dir, "spm_src")
    spm.SentencePieceTrainer.train(
        input=src_txt,
        model_prefix=src_prefix,
        vocab_size=src_vocab_size,
        model_type=model_type,
        character_coverage=character_coverage,
        user_defined_symbols=",".join(user_defined_symbols)
    )
    # Train tgt
    tgt_prefix = os.path.join(out_dir, "spm_tgt")
    spm.SentencePieceTrainer.train(
        input=tgt_txt,
        model_prefix=tgt_prefix,
        vocab_size=tgt_vocab_size,
        model_type=model_type,
        character_coverage=character_coverage,
        user_defined_symbols=",".join(user_defined_symbols)
    )

    src_model = src_prefix + ".model"
    tgt_model = tgt_prefix + ".model"
    print(f"[SPM] trained src model: {src_model}")
    print(f"[SPM] trained tgt model: {tgt_model}")
    return src_model, tgt_model


class SPVocab:
    """
    Vocab-like wrapper built from a SentencePiece model.

    - Preserves your project's special indices:
      PAD=0, SOS=1, EOS=2, UNK=3
    - Adds SentencePiece pieces starting from index 4
    - Provides token2idx dict and idx2token dict, plus token_to_idx / idx_to_token helpers
    """
    def __init__(self, sp_model_path: str, max_size: Optional[int] = None):
        self.sp_model_path = sp_model_path
        self.sp = spm.SentencePieceProcessor()
        self.sp.load(sp_model_path)

        self.token2idx = {
            SPECIALS['PAD']: 0,
            SPECIALS['SOS']: 1,
            SPECIALS['EOS']: 2,
            SPECIALS['UNK']: 3,
        }
        idx = 4

        piece_size = self.sp.get_piece_size()
        for i in range(piece_size):
            piece = self.sp.id_to_piece(i)
            # skip specials (if present in sp model) to avoid duplicate mapping
            if piece in (SPECIALS['PAD'], SPECIALS['SOS'], SPECIALS['EOS'], SPECIALS['UNK']):
                continue
            if max_size and idx >= max_size:
                break
            if piece not in self.token2idx:  # guard against duplicates
                self.token2idx[piece] = idx
                idx += 1

        self.idx2token = {i: t for t, i in self.token2idx.items()}

    def __len__(self):
        return len(self.token2idx)

    def token_to_idx(self, token: str) -> int:
        return self.token2idx.get(token, self.token2idx[SPECIALS['UNK']])

    def idx_to_token(self, idx: int) -> str:
        return self.idx2token.get(idx, SPECIALS['UNK'])

    # Convenience for encoding/decoding using piece strings
    def encode_pieces(self, text: str) -> List[str]:
        return self.sp.encode(text, out_type=str)

    def decode_pieces(self, pieces: List[str]) -> str:
        # SentencePiece can decode from piece strings
        try:
            return self.sp.decode(pieces)
        except Exception:
            # fallback: join with space (not ideal; use sp.decode when possible)
            return " ".join(pieces)


def load_sp_tokenizers(src_model_path: str, tgt_model_path: str) -> Tuple[spm.SentencePieceProcessor, spm.SentencePieceProcessor]:
    """Load and return SentencePieceProcessor instances for src and tgt."""
    sp_src = spm.SentencePieceProcessor()
    sp_src.load(src_model_path)
    sp_tgt = spm.SentencePieceProcessor()
    sp_tgt.load(tgt_model_path)
    return sp_src, sp_tgt


# ----------------- CLI -----------------

def _parse_args():
    import argparse
    ap = argparse.ArgumentParser(description="Train SentencePiece models from a CSV (src,tgt).")
    ap.add_argument("--train_csv", required=True, help="Path to training CSV with columns src,tgt")
    ap.add_argument("--src_field", default="src")
    ap.add_argument("--tgt_field", default="tgt")
    ap.add_argument("--out_dir", default="spm")
    ap.add_argument("--src_vocab_size", type=int, default=8000)
    ap.add_argument("--tgt_vocab_size", type=int, default=8000)
    ap.add_argument("--model_type", choices=["bpe", "unigram", "char", "word"], default="bpe")
    ap.add_argument("--character_coverage", type=float, default=0.9995)
    return ap.parse_args()


def _main():
    args = _parse_args()
    train_sentencepiece_from_csv(
        train_csv=args.train_csv,
        src_field=args.src_field,
        tgt_field=args.tgt_field,
        out_dir=args.out_dir,
        src_vocab_size=args.src_vocab_size,
        tgt_vocab_size=args.tgt_vocab_size,
        model_type=args.model_type,
        character_coverage=args.character_coverage,
    )


if __name__ == "__main__":
    _main()