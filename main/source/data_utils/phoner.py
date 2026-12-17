import json
import os
from collections import Counter

import torch
from torch.utils.data import Dataset

MAX_LEN = 512 


def read_jsonl(path: str) -> list:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


class Vocab:
    pad_token, unk_token = "<pad>", "<unk>"

    def __init__(self, path: str, min_freq: int = 1):
        data = read_jsonl(os.path.join(path, "train_syllable.json"))

        counter = Counter()
        for item in data:
            counter.update(self.normalize(w) for w in item["words"])

        tags = {tag for item in data for tag in item["tags"]}

        self.itos = [self.pad_token, self.unk_token] + sorted(w for w, c in counter.items() if c >= min_freq)
        self.stoi = {w: i for i, w in enumerate(self.itos)}
        self.pad_idx, self.unk_idx = 0, 1

        self.i2l = [self.pad_token] + sorted(tags)
        self.l2i = {l: i for i, l in enumerate(self.i2l)}

    @staticmethod
    def normalize(word: str) -> str:
        return word.lower()

    @property
    def n_tokens(self) -> int:
        return len(self.itos)

    @property
    def n_labels(self) -> int:
        return len(self.i2l)

    def encode_sentence(self, words: list) -> torch.Tensor:
        return torch.tensor(
            [self.stoi.get(self.normalize(w), self.unk_idx) for w in words[:MAX_LEN]], dtype=torch.long
        )

    def encode_tags(self, tags: list) -> torch.Tensor:
        return torch.tensor([self.l2i[t] for t in tags[:MAX_LEN]], dtype=torch.long)

    def decode_tags(self, ids) -> list:
        return [self.i2l[i] for i in ids]


class PhoNER(Dataset):
    def __init__(self, json_path: str, vocab: Vocab):
        self.vocab = vocab
        self.items = read_jsonl(json_path)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        item = self.items[idx]
        if not item["words"] or len(item["words"]) != len(item["tags"]):
            raise ValueError(f"Sample {idx}: words/tags must have equal, non-empty lengths")
        return {
            "input_ids": self.vocab.encode_sentence(item["words"]),
            "label": self.vocab.encode_tags(item["tags"]),
        }


def collate_fn(items: list) -> dict:
    pad = torch.nn.utils.rnn.pad_sequence
    return {
        "input_ids": pad([it["input_ids"] for it in items], batch_first=True, padding_value=0),
        "label": pad([it["label"] for it in items], batch_first=True, padding_value=0),
    }
