# src/preprocess.py
"""
Preprocessing entrypoint for English->Hindi translation project.

Usage (from project root):
    python src/preprocess.py --config "/path/to/configs/default.yaml"

or as a module (if src is a package):
    python -m src.preprocess --config "/path/to/configs/default.yaml"

Behavior:
  - Loads YAML config via src.utils.load_config(path)
  - Reads train/val/test CSV(s) (expects columns 'src','tgt')
  - Runs cleaning + filtering pipeline
  - Saves cleaned CSVs to a processed output location
"""

import argparse
import os
import re
import sys
import unicodedata
from collections import OrderedDict
from typing import Any, Dict, Iterable, List, Tuple, Union

# import load_config from your utils module (you implemented earlier)
from .utils import load_config

# Optional pandas support
try:
    import pandas as pd  # type: ignore
    _HAS_PANDAS = True
except Exception:
    pd = None  # type: ignore
    _HAS_PANDAS = False

# -----------------------
# Type aliases
# -----------------------
Pair = Tuple[str, str]
DataInput = Union["pd.DataFrame", Iterable[Pair]]  # quoted pd.DataFrame for type hints without pandas

# -----------------------
# CLI
# -----------------------
def pass_arguments() -> argparse.Namespace:
    """
    Parse command-line arguments and return argparse.Namespace.

    Input: None (reads from sys.argv)
    Output: argparse.Namespace with attribute 'config' (path to YAML)
    """
    ap = argparse.ArgumentParser(description="Eng to Hindi Translation Model - preprocessing")
    ap.add_argument("--config", required=True, help="path to config.yaml file")
    return ap.parse_args()


# -----------------------
# 1) clean_text
# -----------------------
def clean_text(text: str, cfg: Dict[str, Any]) -> str:
    """
    Clean a single text string according to flags in cfg.

    Responsibilities:
      - Handle None input
      - Unicode normalize (default NFKC)
      - Remove newline/tab/carriage returns
      - Remove control/invisible characters
      - Normalize punctuation (quotes, dashes)
      - Collapse whitespace and strip

    Args:
      text: input string
      cfg: dictionary containing flags:
           - unicode_normalization (str, default "NFKC")
           - collapse_spaces (bool, default True)
           - strip (bool, default True)
           - normalize_punctuation (bool, default True)

    Returns:
      cleaned string
    """
    if text is None:
        return ""

    s = str(text)

    # Unicode normalization
    norm_mode = cfg.get("unicode_normalization", "NFKC")
    if norm_mode:
        try:
            s = unicodedata.normalize(norm_mode, s)
        except Exception:
            # ignore normalization errors
            pass

    # Replace newline/tab/carriage returns with single space
    s = re.sub(r"[\r\n\t]+", " ", s)

    # Remove control/invisible characters (categories starting with 'C')
    s = "".join(ch for ch in s if unicodedata.category(ch)[0] != "C")

    # Basic punctuation normalization
    if cfg.get("normalize_punctuation", True):
        # normalize various quotation marks to straight double-quote
        s = re.sub(r"[“”«»„‟`’‘]", '"', s)
        # normalize different dashes to simple hyphen
        s = re.sub(r"[—–−]", "-", s)
        # collapse multiple hyphens
        s = re.sub(r"-{2,}", "-", s)

    # Collapse multiple whitespace into single space
    if cfg.get("collapse_spaces", True):
        s = re.sub(r"\s{2,}", " ", s)

    # Trim
    if cfg.get("strip", True):
        s = s.strip()

    return s


# -----------------------
# 2) filter_length
# -----------------------
def filter_length(src: str, tgt: str, cfg: Dict[str, Any]) -> bool:
    """
    Check min/max token length for src and tgt.

    Uses a simple whitespace split for token counts.
    Config keys:
      - min_src_len, min_tgt_len
      - max_src_len, max_tgt_len
    """
    def _tok_count(s: str) -> int:
        return 0 if not s else len(s.split())

    src_len = _tok_count(src)
    tgt_len = _tok_count(tgt)

    min_src = int(cfg.get("min_src_len", 1))
    min_tgt = int(cfg.get("min_tgt_len", 1))
    max_src = int(cfg.get("max_src_len", 200))
    max_tgt = int(cfg.get("max_tgt_len", 200))

    if src_len < min_src or tgt_len < min_tgt:
        return False
    if src_len > max_src or tgt_len > max_tgt:
        return False
    return True


# -----------------------
# 3) filter_ratio
# -----------------------
def filter_ratio(src: str, tgt: str, cfg: Dict[str, Any]) -> bool:
    """
    Filter based on length ratio between src and tgt.
    Config key:
      - max_length_ratio (float), default 2.0
    """
    def _tok_count(s: str) -> int:
        return 0 if not s else len(s.split())

    src_len = _tok_count(src)
    tgt_len = _tok_count(tgt)

    if src_len == 0 or tgt_len == 0:
        return False

    ratio = max(src_len / tgt_len, tgt_len / src_len)
    max_ratio = float(cfg.get("max_length_ratio", 2.0))
    return ratio <= max_ratio


# -----------------------
# 4) sentence_ok
# -----------------------
def sentence_ok(src: str, tgt: str, cfg: Dict[str, Any]) -> bool:
    """
    Decide whether to keep the pair. Wraps several checks:
      - non-empty
      - filter_length
      - filter_ratio
      - placeholder for language checks
    """
    if not src or not tgt:
        return False

    if not filter_length(src, tgt, cfg):
        return False

    if not filter_ratio(src, tgt, cfg):
        return False

    # Placeholder for optional checks like language detection (disabled by default)
    if cfg.get("lang_check", False):
        # implement and call a languageID function here if you enable it
        pass

    return True


# -----------------------
# 5) run_pipeline
# -----------------------
def run_pipeline(
    data: DataInput,
    cfg: Dict[str, Any],
    drop_duplicates: bool = True
) -> Union["pd.DataFrame", List[Pair]]:
    """
    Run cleaning + filtering on dataset.

    Args:
      data: pandas.DataFrame with columns 'src','tgt' or an iterable of (src,tgt) pairs
      cfg: preprocessing config dictionary
      drop_duplicates: whether to drop exact duplicate pairs

    Returns:
      DataFrame (if input was DataFrame and pandas available) or list of pairs
      and attaches stats either in df.attrs or as attribute on returned list.
    """
    input_is_df = (_HAS_PANDAS and isinstance(data, pd.DataFrame))

    # Create iterator of pairs
    if input_is_df:
        if not {"src", "tgt"}.issubset(set(data.columns)):
            raise ValueError("Input DataFrame must contain 'src' and 'tgt' columns")
        it = ((row["src"], row["tgt"]) for _, row in data.iterrows())
    else:
        it = data

    kept: List[Pair] = []
    stats = {"total": 0, "kept": 0, "filtered_empty": 0, "filtered_length": 0, "filtered_ratio": 0}

    for src_raw, tgt_raw in it:
        stats["total"] += 1

        src_clean = clean_text(src_raw, cfg)
        tgt_clean = clean_text(tgt_raw, cfg)

        if not src_clean or not tgt_clean:
            stats["filtered_empty"] += 1
            continue

        if not sentence_ok(src_clean, tgt_clean, cfg):
            # capture reason
            if not filter_length(src_clean, tgt_clean, cfg):
                stats["filtered_length"] += 1
            elif not filter_ratio(src_clean, tgt_clean, cfg):
                stats["filtered_ratio"] += 1
            continue

        kept.append((src_clean, tgt_clean))
        stats["kept"] += 1

    # deduplicate while preserving order
    if drop_duplicates:
        kept = list(OrderedDict.fromkeys(kept))

    # Return same type as input
    if input_is_df:
        df_out = pd.DataFrame(kept, columns=["src", "tgt"])
        df_out.attrs["preprocess_stats"] = stats
        return df_out
    else:
        try:
            setattr(kept, "preprocess_stats", stats)  # type: ignore
        except Exception:
            pass
        return kept


# -----------------------
# Helper to read CSV with pandas fallback
# -----------------------
def read_csv_flexible(path: str):
    """
    Attempt to read CSV into DataFrame. If pandas is not available, implement a simple CSV reader.
    We expect a header with 'src' and 'tgt' columns.
    """
    if _HAS_PANDAS:
        # infer encoding errors replaced to avoid crashes
        return pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8")
    else:
        # Minimal fallback: return list of tuples
        import csv
        pairs = []
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            rdr = csv.DictReader(f)
            if not {"src", "tgt"}.issubset(set(rdr.fieldnames or [])):
                raise ValueError("CSV must contain 'src' and 'tgt' columns")
            for row in rdr:
                pairs.append((row.get("src", ""), row.get("tgt", "")))
        return pairs


# -----------------------
# Main: orchestrate config -> preprocessing -> save
# -----------------------
def main():
    args = pass_arguments()
    cfg_all = load_config(args.config)  # expects a dict

    # Grab preprocess config section or empty defaults
    preprocess_cfg = cfg_all.get("preprocessing", {}) if isinstance(cfg_all, dict) else {}

    # Determine input CSV paths from config; try common locations
    # 1) try training.data_path.train_data_path (you used this earlier)
    train_path = None
    val_path = None
    test_path = None

    if isinstance(cfg_all, dict):
        # safe navigation helpers
        training = cfg_all.get("training", {})
        if isinstance(training, dict):
            data_path = training.get("data_path", {})
            if isinstance(data_path, dict):
                train_path = data_path.get("train_data_path")
                val_path = data_path.get("val_data_path")
                test_path = data_path.get("test_data_path")

        # also check top-level 'paths' key (common)
        paths = cfg_all.get("paths", {})
        if isinstance(paths, dict):
            train_path = train_path or paths.get("train")
            val_path = val_path or paths.get("val")
            test_path = test_path or paths.get("test")

    # Fallback: check for explicit preprocess keys
    train_path = train_path or preprocess_cfg.get("train_input")
    val_path = val_path or preprocess_cfg.get("val_input")
    test_path = test_path or preprocess_cfg.get("test_input")

    if not train_path:
        print("ERROR: cannot find training input path in config. Expected keys: training.data_path.train_data_path or paths.train or preprocessing.train_input")
        sys.exit(2)

    # Expand user paths
    train_path = os.path.expanduser(train_path)
    val_path = os.path.expanduser(val_path) if val_path else None
    test_path = os.path.expanduser(test_path) if test_path else None

    # Determine output directory
    out_dir = preprocess_cfg.get("output_dir")
    if not out_dir:
        out_dir = os.path.join(os.path.dirname(train_path), "processed")
    out_dir = os.path.expanduser(out_dir)
    os.makedirs(out_dir, exist_ok=True)

    # Read, process, and save training file
    print(f"Loading train CSV: {train_path}")
    train_data = read_csv_flexible(train_path)
    print("Running preprocessing pipeline on train set...")
    train_clean = run_pipeline(train_data, preprocess_cfg, drop_duplicates=preprocess_cfg.get("drop_duplicates", True))

    # Save output
    train_out = os.path.join(out_dir, os.path.splitext(os.path.basename(train_path))[0] + ".clean.csv")
    if _HAS_PANDAS and isinstance(train_clean, pd.DataFrame):
        train_clean.to_csv(train_out, index=False)
        stats = train_clean.attrs.get("preprocess_stats", {})
    else:
        # train_clean is a list of tuples
        import csv
        with open(train_out, "w", encoding="utf-8", newline="") as wf:
            w = csv.writer(wf)
            w.writerow(["src", "tgt"])
            for s, t in train_clean:
                w.writerow([s, t])
        stats = getattr(train_clean, "preprocess_stats", {})

    print(f"Saved cleaned training data to: {train_out}")
    print("Preprocessing stats:", stats)

    # Optionally process val/test if provided
    def _maybe_process(path, label):
        if not path:
            return
        print(f"\nProcessing {label} set: {path}")
        data = read_csv_flexible(path)
        cleaned = run_pipeline(data, preprocess_cfg, drop_duplicates=preprocess_cfg.get("drop_duplicates", True))
        out_path = os.path.join(out_dir, os.path.splitext(os.path.basename(path))[0] + ".clean.csv")
        if _HAS_PANDAS and isinstance(cleaned, pd.DataFrame):
            cleaned.to_csv(out_path, index=False)
            st = cleaned.attrs.get("preprocess_stats", {})
        else:
            import csv
            with open(out_path, "w", encoding="utf-8", newline="") as wf:
                w = csv.writer(wf)
                w.writerow(["src", "tgt"])
                for s, t in cleaned:
                    w.writerow([s, t])
            st = getattr(cleaned, "preprocess_stats", {})
        print(f"Saved cleaned {label} data to: {out_path}")
        print(f"{label} preprocessing stats:", st)

    _maybe_process(val_path, "val")
    _maybe_process(test_path, "test")


if __name__ == "__main__":
    main()
