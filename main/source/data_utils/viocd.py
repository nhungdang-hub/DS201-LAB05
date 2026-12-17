import json
import os
from collections import Counter

import torch
from torch.utils.data import Dataset

MAX_LEN = 256 


class Vocab:
    pad_token, unk_token, bos_token, eos_token = "<pad>", "<unk>", "<s>", "</s>"

    def __init__(self, path: str, label_key: str = "domain", min_freq: int = 1):
        self.label_key = label_key
        with open(os.path.join(path, "train.json"), encoding="utf-8") as f:
            data = json.load(f)

        counter = Counter()
        labels = set()
        for item in data.values():
            counter.update(self.tokenize(item["review"]))
            labels.add(item[label_key])

        specials = [self.pad_token, self.unk_token, self.bos_token, self.eos_token]
        self.itos = specials + sorted(w for w, c in counter.items() if c >= min_freq)
        self.stoi = {w: i for i, w in enumerate(self.itos)}
        self.pad_idx, self.unk_idx, self.bos_idx, self.eos_idx = 0, 1, 2, 3

        self.i2l = sorted(labels)
        self.l2i = {l: i for i, l in enumerate(self.i2l)}

    @staticmethod
    def tokenize(sentence: str) -> list:
        return sentence.lower().split()

    @property
    def n_tokens(self) -> int:
        return len(self.itos)

    @property
    def n_labels(self) -> int:
        return len(self.i2l)

    def encode_sentence(self, sentence: str) -> torch.Tensor:
        ids = [self.stoi.get(w, self.unk_idx) for w in self.tokenize(sentence)][: MAX_LEN - 2]
        return torch.tensor([self.bos_idx] + ids + [self.eos_idx], dtype=torch.long)

    def encode_label(self, label: str) -> int:
        return self.l2i[label]


class UIT_ViOCD(Dataset):
    def __init__(self, json_path: str, vocab: Vocab):
        with open(json_path, encoding="utf-8") as f:
            data = json.load(f)
        self.vocab = vocab
        self.items = list(data.values())

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        item = self.items[idx]
        return {
            "input_ids": self.vocab.encode_sentence(item["review"]),
            "label": self.vocab.encode_label(item[self.vocab.label_key]),
        }


def collate_fn(items: list) -> dict:
    input_ids = torch.nn.utils.rnn.pad_sequence(
        [it["input_ids"] for it in items], batch_first=True, padding_value=0
    )
    labels = torch.tensor([it["label"] for it in items], dtype=torch.long)
    return {"input_ids": input_ids, "label": labels}
