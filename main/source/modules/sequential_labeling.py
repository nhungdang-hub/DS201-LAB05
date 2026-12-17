import torch
from torch import nn

from modules.transformer import TransformerEncoder, PositionalEncoding, generate_padding_mask


class TransformerModel(nn.Module):
    def __init__(self, d_model: int, head: int, n_layer: int, d_ff: int, dropout: float, vocab):
        super().__init__()

        self.vocab = vocab

        self.embedding = nn.Embedding(vocab.n_tokens, d_model, padding_idx=vocab.pad_idx)
        self.PE = PositionalEncoding(d_model, dropout)

        self.encoder = TransformerEncoder(d_model, head, n_layer, d_ff, dropout)

        self.dropout = nn.Dropout(dropout)
        self.lm_head = nn.Linear(d_model, vocab.n_labels)
        self.loss = nn.CrossEntropyLoss(ignore_index=vocab.pad_idx)

    def forward(self, input_ids: torch.Tensor, labels: torch.Tensor):
        attention_mask = generate_padding_mask(input_ids, self.vocab.pad_idx)

        input_embs = self.embedding(input_ids) * self.embedding.embedding_dim ** 0.5
        features = self.PE(input_embs)
        features = self.encoder(features, attention_mask)  # (bs, len, d_model)
        logits = self.lm_head(self.dropout(features))

        return logits, self.loss(logits.reshape(-1, self.vocab.n_labels), labels.reshape(-1))
