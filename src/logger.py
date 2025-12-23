"""
Simple training logger:
- Saves per-epoch metrics to CSV and JSON
- Plots loss curves to PNG
- Optionally saves example decoded outputs per epoch

Usage:
from .logger import TrainingLogger
logger = TrainingLogger(output_dir='checkpoints', prefix='run1')
logger.log_epoch(epoch, train_loss, val_loss, lr=current_lr, samples=[(src, ref, pred), ...])
logger.save()  # optional final flush (CSV/JSON/PNG)
"""

import os
import csv
import json
from typing import List, Tuple, Optional
import matplotlib.pyplot as plt

class TrainingLogger:
    def __init__(self, output_dir: str = "checkpoints", prefix: str = "train"):
        self.output_dir = output_dir
        self.prefix = prefix
        os.makedirs(self.output_dir, exist_ok=True)
        self.csv_path = os.path.join(self.output_dir, f"{self.prefix}_train_log.csv")
        self.json_path = os.path.join(self.output_dir, f"{self.prefix}_train_log.json")
        self.plot_path = os.path.join(self.output_dir, f"{self.prefix}_loss_plot.png")
        self.example_path = os.path.join(self.output_dir, f"{self.prefix}_examples_epoch.txt")
        # internal store
        self.records = []  # list of dicts: {epoch, train_loss, val_loss, lr}
        # initialize csv with header if not exists
        if not os.path.exists(self.csv_path):
            with open(self.csv_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(["epoch", "train_loss", "val_loss", "lr"])

    def log_epoch(self, epoch: int, train_loss: float, val_loss: float, lr: Optional[float] = None, samples: Optional[List[Tuple[str,str,str]]] = None):
        rec = {
            "epoch": int(epoch),
            "train_loss": float(train_loss),
            "val_loss": float(val_loss),
            "lr": float(lr) if lr is not None else None
        }
        self.records.append(rec)
        # append to CSV
        with open(self.csv_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([rec["epoch"], rec["train_loss"], rec["val_loss"], rec["lr"]])
        # append examples (optional) - keep a rolling log
        if samples:
            with open(self.example_path, "a", encoding="utf-8") as f:
                f.write(f"=== Epoch {epoch} ===\n")
                for src, ref, pred in samples:
                    f.write("SRC: " + str(src).replace("\n"," ") + "\n")
                    f.write("REF: " + str(ref).replace("\n"," ") + "\n")
                    f.write("PRED: " + str(pred).replace("\n"," ") + "\n")
                    f.write("---\n")
        # update json and plot after each epoch for convenience
        self._write_json()
        self._plot()

    def _write_json(self):
        try:
            with open(self.json_path, "w", encoding="utf-8") as f:
                json.dump(self.records, f, ensure_ascii=False, indent=2)
        except Exception as e:
            print("Failed to write logger json:", e)

    def _plot(self):
        if len(self.records) == 0:
            return
        epochs = [r["epoch"] for r in self.records]
        train = [r["train_loss"] for r in self.records]
        val = [r["val_loss"] for r in self.records]
        plt.figure()
        plt.plot(epochs, train, marker="o", label="train_loss")
        plt.plot(epochs, val, marker="o", label="val_loss")
        plt.xlabel("epoch")
        plt.ylabel("loss")
        plt.title("Train / Val Loss")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        try:
            plt.savefig(self.plot_path)
        except Exception as e:
            print("Failed to save loss plot:", e)
        finally:
            plt.close()

    def save(self):
        # final flush (already done in log_epoch)
        self._write_json()
        self._plot()
