import torch
from torch import nn

from modules.transformer import TransformerEncoder, TransformerDecoder, PositionalEncoding, generate_padding_mask, generate_sequential_mask


class TransformerModel(nn.Module):
    def __init__(self, d_model: int, head: int, n_enc_layer: int, n_dec_layer: int, d_ff: int, dropout: float, vocab,
                 max_tgt_len: int = 256):
        super().__init__()

        self.max_tgt_len = max_tgt_len  
        self.vocab = vocab

        self.src_embedding = nn.Embedding(vocab.total_src_tokens, d_model, padding_idx=vocab.pad_idx)
        self.src_PE = PositionalEncoding(d_model, dropout)
        self.encoder = TransformerEncoder(d_model, head, n_enc_layer, d_ff, dropout)

        self.tgt_embedding = nn.Embedding(vocab.total_tgt_tokens, d_model, padding_idx=vocab.pad_idx)
        self.tgt_PE = PositionalEncoding(d_model, dropout)
        self.decoder = TransformerDecoder(d_model, head, n_dec_layer, d_ff, dropout)

        self.lm_head = nn.Linear(d_model, vocab.total_tgt_tokens)

        self.loss = nn.CrossEntropyLoss(ignore_index=vocab.pad_idx)

    def make_dec_mask(self, dec_ids: torch.Tensor) -> torch.Tensor:
        dec_padding_mask = generate_padding_mask(dec_ids, self.vocab.pad_idx)                 # (bs, 1, 1, len)
        dec_sequential_mask = generate_sequential_mask(dec_ids.shape[-1]).to(dec_ids.device)  # (1, 1, len, len)
        return torch.logical_or(dec_sequential_mask, dec_padding_mask)

    def forward(self, src_ids: torch.Tensor, tgt_ids: torch.Tensor):
        dec_inputs = tgt_ids[:, :-1]
        labels = tgt_ids[:, 1:]

        enc_padding_mask = generate_padding_mask(src_ids, self.vocab.pad_idx)
        enc_features = self.forward_encoder(src_ids, enc_padding_mask)
        dec_features = self.forward_decoder(
            dec_inputs, enc_features, enc_padding_mask, self.make_dec_mask(dec_inputs)
        )
        logits = self.lm_head(dec_features)

        return logits, self.loss(logits.reshape(-1, self.vocab.total_tgt_tokens), labels.reshape(-1))

    @torch.no_grad()
    def generate(self, src_ids: torch.Tensor) -> torch.Tensor:
        """Greedy decoding. Trả về (bs, len) bắt đầu bằng <s>."""
        enc_padding_mask = generate_padding_mask(src_ids, self.vocab.pad_idx)
        enc_features = self.forward_encoder(src_ids, enc_padding_mask)

        bs = src_ids.shape[0]
        tgt_ids = torch.full((bs, 1), self.vocab.bos_idx, dtype=torch.long, device=src_ids.device)
        finished = torch.zeros(bs, dtype=torch.bool, device=src_ids.device)
        max_len = self.max_tgt_len

        for _ in range(max_len - 1):
            dec_state = self.forward_decoder(
                tgt_ids, enc_features, enc_padding_mask, self.make_dec_mask(tgt_ids)
            )
            logits = self.lm_head(dec_state[:, -1])
            logits[:, [self.vocab.pad_idx, self.vocab.bos_idx]] = float("-inf")
            next_token = logits.argmax(dim=-1)  # (bs,)
            # câu đã sinh </s> thì chỉ nối thêm <pad>
            next_token = next_token.masked_fill(finished, self.vocab.pad_idx)
            tgt_ids = torch.cat([tgt_ids, next_token.unsqueeze(-1)], dim=-1)
            finished |= next_token == self.vocab.eos_idx
            if finished.all():
                break

        return tgt_ids

    def forward_encoder(self, input_ids: torch.Tensor, enc_padding_mask: torch.Tensor):
        input_embs = self.src_embedding(input_ids) * self.src_embedding.embedding_dim ** 0.5
        enc_features = self.src_PE(input_embs)
        enc_features = self.encoder(enc_features, enc_padding_mask)  # (bs, len, d_model)

        return enc_features

    def forward_decoder(
            self,
            input_ids: torch.Tensor,
            enc_states: torch.Tensor,
            enc_attention_mask: torch.Tensor,
            dec_attention_mask: torch.Tensor
        ):
        input_embs = self.tgt_embedding(input_ids) * self.tgt_embedding.embedding_dim ** 0.5
        dec_features = self.tgt_PE(input_embs)

        dec_features = self.decoder(dec_features, enc_states, dec_attention_mask, enc_attention_mask)  # (bs, len, d_model)

        return dec_features
