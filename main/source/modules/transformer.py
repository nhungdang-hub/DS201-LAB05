import torch
from torch import nn
from torch.nn import functional as F

import math


class ScaledDotProductAttention(nn.Module):

    def __init__(self, head: int, d_model: int, dropout: float = 0.0):
        super(ScaledDotProductAttention, self).__init__()
        assert d_model % head == 0, "d_model phải chia hết cho head"

        self.d_model = d_model
        self.d_q = d_model // head
        self.d_kv = d_model // head
        self.head = head

        self.fc_q = nn.Linear(d_model, head * self.d_q)
        self.fc_k = nn.Linear(d_model, head * self.d_kv)
        self.fc_v = nn.Linear(d_model, head * self.d_kv)
        self.fc_o = nn.Linear(head * self.d_kv, d_model)  # W^O
        self.dropout = nn.Dropout(dropout)

    def forward(
            self,
            queries: torch.Tensor,
            keys: torch.Tensor,
            values: torch.Tensor,
            attention_mask: torch.Tensor
        ):
        b_s, nq = queries.shape[:2]
        nk = keys.shape[1]

        q = self.fc_q(queries).view(b_s, nq, self.head, self.d_q).permute(0, 2, 1, 3)   # (b_s, h, nq, d_q)
        k = self.fc_k(keys).view(b_s, nk, self.head, self.d_kv).permute(0, 2, 3, 1)     # (b_s, h, d_kv, nk)
        v = self.fc_v(values).view(b_s, nk, self.head, self.d_kv).permute(0, 2, 1, 3)   # (b_s, h, nk, d_kv)

        att = torch.matmul(q, k) / math.sqrt(self.d_kv)  # (b_s, h, nq, nk)
        if attention_mask is not None:
            att = att.masked_fill(attention_mask, float("-inf"))
            # Fully masked queries must not produce NaNs or attend to padding.
            att = att.masked_fill(attention_mask.all(dim=-1, keepdim=True), 0.0)
        att = torch.softmax(att, dim=-1)
        if attention_mask is not None:
            att = att.masked_fill(attention_mask, 0.0)
        att = self.dropout(att)
        output = torch.matmul(att, v).permute(0, 2, 1, 3).reshape(b_s, nq, self.d_model)  # (bs, nq, d_model)

        return self.fc_o(output)


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout, max_len=512):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term[:d_model // 2])
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):
        if x.size(1) > self.pe.size(1):
            raise ValueError(f"Sequence length {x.size(1)} exceeds max_len={self.pe.size(1)}")
        x = x + self.pe[:, :x.size(1)]
        return self.dropout(x)


class FeedForward(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float):
        super().__init__()

        self.linear1 = nn.Linear(d_model, d_ff)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(d_ff, d_model)

    def forward(self, features: torch.Tensor):
        return self.linear2(self.dropout(F.relu(self.linear1(features))))


class TransformerEncoderLayer(nn.Module):
    def __init__(self, d_model: int, head: int, d_ff: int, dropout: float):
        super().__init__()

        self.self_attn = ScaledDotProductAttention(head, d_model, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)

        self.ffw = FeedForward(d_model, d_ff, dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, src: torch.Tensor, attention_mask: torch.Tensor):
        attn = self.self_attn(src, src, src, attention_mask=attention_mask)
        features = self.norm1(src + self.dropout1(attn))

        ff = self.ffw(features)
        features = self.norm2(features + self.dropout2(ff))

        return features


class TransformerEncoder(nn.Module):
    def __init__(self, d_model: int, head: int, n_layer: int, d_ff: int, dropout: float):
        super().__init__()

        self.layers = nn.ModuleList([
            TransformerEncoderLayer(d_model, head, d_ff, dropout) for _ in range(n_layer)
        ])

    def forward(self, inputs: torch.Tensor, attention_mask: torch.Tensor):
        outputs = inputs
        for layer in self.layers:
            outputs = layer(outputs, attention_mask)

        return outputs


class TransformerDecoderLayer(nn.Module):
    def __init__(self, d_model: int, head: int, d_ff: int, dropout: float):
        super().__init__()

        self.self_attn = ScaledDotProductAttention(head, d_model, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)

        self.cross_attn = ScaledDotProductAttention(head, d_model, dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout2 = nn.Dropout(dropout)

        self.ffw = FeedForward(d_model, d_ff, dropout)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout3 = nn.Dropout(dropout)

    def forward(
            self,
            dec_inputs: torch.Tensor,
            enc_states: torch.Tensor,
            dec_attention_mask: torch.Tensor,
            enc_attention_mask: torch.Tensor
        ):
        # masked self-attention trên chuỗi đích
        x = self.norm1(dec_inputs + self.dropout1(
            self.self_attn(dec_inputs, dec_inputs, dec_inputs, dec_attention_mask)
        ))
        # cross-attention: query từ decoder, key/value từ encoder
        x = self.norm2(x + self.dropout2(
            self.cross_attn(x, enc_states, enc_states, enc_attention_mask)
        ))
        x = self.norm3(x + self.dropout3(self.ffw(x)))

        return x


class TransformerDecoder(nn.Module):
    def __init__(self, d_model: int, head: int, n_layer: int, d_ff: int, dropout: float):
        super().__init__()

        self.layers = nn.ModuleList([
            TransformerDecoderLayer(d_model, head, d_ff, dropout) for _ in range(n_layer)
        ])

    def forward(
            self,
            inputs: torch.Tensor,
            enc_states: torch.Tensor,
            dec_attention_mask: torch.Tensor,
            enc_attention_mask: torch.Tensor
        ):
        outputs = inputs
        for layer in self.layers:
            outputs = layer(outputs, enc_states, dec_attention_mask, enc_attention_mask)

        return outputs


def generate_padding_mask(__seq: torch.Tensor, pad_value: int = 0) -> torch.Tensor:
    mask = __seq == pad_value  # (b_s, seq_len), True = padding

    return mask.unsqueeze(1).unsqueeze(1)  # (bs, 1, 1, seq_len)


def generate_sequential_mask(seq_len: int) -> torch.BoolTensor:

    attn_shape = (seq_len, seq_len)
    subsequent_mask = torch.triu(torch.ones(attn_shape), diagonal=1).bool()  # (seq_len, seq_len)

    return subsequent_mask.unsqueeze(0).unsqueeze(0)  # (1, 1, seq_len, seq_len)
