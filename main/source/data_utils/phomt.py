import json
import os
from collections import Counter

import torch
from torch.utils.data import Dataset

MAX_LEN = 256


class Vocab:
    pad_token, bos_token, eos_token, unk_token = "<pad>", "<s>", "</s>", "<unk>"

    def __init__(self, path: str, src_language: str = "english", tgt_language: str = "vietnamese",
                 min_freq: int = 2, train_file: str = "small-train.json"):
        self.src_language = src_language
        self.tgt_language = tgt_language
        with open(os.path.join(path, train_file), encoding="utf-8") as f:
            data = json.load(f)

        counters = {src_language: Counter(), tgt_language: Counter()}
        for item in data:
            for lang in counters:
                counters[lang].update(self.tokenize(item[lang]))

        # hai ngôn ngữ dùng chung chỉ số cho token đặc biệt
        self.pad_idx, self.bos_idx, self.eos_idx, self.unk_idx = 0, 1, 2, 3
        specials = [self.pad_token, self.bos_token, self.eos_token, self.unk_token]
        self.itos = {}
        self.stoi = {}
        for lang, counter in counters.items():
            self.itos[lang] = specials + sorted(w for w, c in counter.items() if c >= min_freq)
            self.stoi[lang] = {w: i for i, w in enumerate(self.itos[lang])}

    @staticmethod
    def tokenize(sentence: str) -> list:
        # dữ liệu đã được tách token bằng khoảng trắng
        return sentence.lower().split()

    @property
    def total_src_tokens(self) -> int:
        return len(self.itos[self.src_language])

    @property
    def total_tgt_tokens(self) -> int:
        return len(self.itos[self.tgt_language])

    def encode_sentence(self, sentence: str, language: str) -> torch.Tensor:
        stoi = self.stoi[language]
        ids = [stoi.get(w, self.unk_idx) for w in self.tokenize(sentence)][: MAX_LEN - 2]
        return torch.tensor([self.bos_idx] + ids + [self.eos_idx], dtype=torch.long)

    def decode_sentence(self, ids: torch.Tensor, language: str) -> list:
        """(bs, len) -> list các câu; bỏ <s>, <pad>, dừng ở </s>."""
        itos = self.itos[language]
        sentences = []
        for row in ids.tolist():
            words = []
            for i in row:
                if i == self.eos_idx:
                    break
                if i in (self.pad_idx, self.bos_idx):
                    continue
                words.append(itos[i])
            sentences.append(" ".join(words))
        return sentences


class PhoMTDataset(Dataset):
    def __init__(self, json_path: str, vocab: Vocab):
        with open(json_path, encoding="utf-8") as f:
            self.items = json.load(f)
        self.vocab = vocab

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        item = self.items[idx]
        src, tgt = self.vocab.src_language, self.vocab.tgt_language
        return {
            src: self.vocab.encode_sentence(item[src], src),
            tgt: self.vocab.encode_sentence(item[tgt], tgt),
        }


def collate_fn(items: list) -> dict:
    pad = torch.nn.utils.rnn.pad_sequence
    return {
        key: pad([it[key] for it in items], batch_first=True, padding_value=0)
        for key in items[0]
    }
