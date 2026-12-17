import math
import unittest
from types import SimpleNamespace

import torch

from modules.transformer import ScaledDotProductAttention, PositionalEncoding
from modules.classification import TransformerModel as Classifier
from modules.sequential_labeling import TransformerModel as Tagger
from modules.machine_translation import TransformerModel as Translator


VOCAB = SimpleNamespace(n_tokens=12, n_labels=4, pad_idx=0, bos_idx=1,
                        eos_idx=2, total_src_tokens=12, total_tgt_tokens=12)


class TransformerContracts(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        torch.set_num_threads(1)

    def models(self):
        return [Classifier(16, 2, 3, 32, 0.0, VOCAB),
                Tagger(16, 2, 3, 32, 0.0, VOCAB),
                Translator(16, 2, 3, 3, 32, 0.0, VOCAB, max_tgt_len=8)]

    def test_embeddings_are_scaled_before_adding_positions(self):
        for model in self.models():
            with self.subTest(model=type(model).__module__):
                embeddings = ([model.src_embedding, model.tgt_embedding]
                              if isinstance(model, Translator) else [model.embedding])
                encodings = ([model.src_PE, model.tgt_PE]
                             if isinstance(model, Translator) else [model.PE])
                observed = []
                for embedding, encoding in zip(embeddings, encodings):
                    with torch.no_grad():
                        embedding.weight.fill_(1)
                    encoding.register_forward_pre_hook(
                        lambda module, args: observed.append(args[0].detach()))
                model.eval()
                ids = torch.tensor([[1, 3, 2]])
                model(ids, ids if not isinstance(model, Classifier) else torch.tensor([1]))
                for inputs in observed:
                    torch.testing.assert_close(inputs, torch.full_like(inputs, 4.0))

    def test_attention_dropout_applies_to_probabilities(self):
        attention = ScaledDotProductAttention(1, 2, dropout=1.0)
        with torch.no_grad():
            attention.fc_o.bias.zero_()
        x = torch.ones(1, 2, 2)
        attention.train()
        torch.testing.assert_close(attention(x, x, x, None), torch.zeros_like(x))
        attention.eval()
        self.assertGreater(attention(x, x, x, None).abs().sum().item(), 0)

    def test_fully_masked_attention_has_no_value_leakage(self):
        attention = ScaledDotProductAttention(1, 2)
        with torch.no_grad():
            for projection in (attention.fc_q, attention.fc_k, attention.fc_v, attention.fc_o):
                projection.weight.copy_(torch.eye(2))
                projection.bias.zero_()
        x = torch.tensor([[[1., 2.], [3., 4.]]], requires_grad=True)
        result = attention(x, x, x, torch.ones(1, 1, 1, 2, dtype=torch.bool))
        torch.testing.assert_close(result, torch.zeros_like(x))
        result.sum().backward()
        self.assertTrue(torch.isfinite(x.grad).all())

    def test_attention_matches_hand_computed_uniform_mean(self):
        attention = ScaledDotProductAttention(1, 2).eval()
        with torch.no_grad():
            for projection in (attention.fc_q, attention.fc_k, attention.fc_v, attention.fc_o):
                projection.weight.copy_(torch.eye(2))
                projection.bias.zero_()
        queries = torch.zeros(1, 1, 2)
        values = torch.tensor([[[2., 4.], [6., 8.]]])
        torch.testing.assert_close(attention(queries, values, values, None),
                                   torch.tensor([[[4., 6.]]]))
        mask = torch.tensor([[[[False, True]]]])
        torch.testing.assert_close(attention(queries, values, values, mask),
                                   torch.tensor([[[2., 4.]]]))

    def test_attention_scales_scores_by_sqrt_head_dimension(self):
        attention = ScaledDotProductAttention(1, 2).eval()
        with torch.no_grad():
            for projection in (attention.fc_q, attention.fc_k, attention.fc_v, attention.fc_o):
                projection.weight.copy_(torch.eye(2))
                projection.bias.zero_()
        actual = attention(torch.tensor([[[math.sqrt(2), 0.]]]),
                           torch.tensor([[[1., 0.], [0., 1.]]]),
                           torch.tensor([[[2., 4.], [6., 8.]]]), None)
        torch.testing.assert_close(actual, torch.tensor([[[3.0757657, 5.0757657]]]))

    def test_odd_dimension_positional_encoding(self):
        encoding = PositionalEncoding(3, 0.0, max_len=2)
        actual = encoding(torch.zeros(1, 2, 3))
        expected = torch.tensor([[[0., 1., 0.],
                                  [math.sin(1), math.cos(1), math.sin(10000 ** (-2 / 3))]]])
        torch.testing.assert_close(actual, expected)

    def test_position_limit_has_clear_error(self):
        with self.assertRaisesRegex(ValueError, 'max_len'):
            PositionalEncoding(4, 0.0, max_len=2)(torch.zeros(1, 3, 4))

    def test_future_tokens_do_not_change_earlier_translation_logits(self):
        model = self.models()[2].eval()
        src = torch.tensor([[1, 3, 2, 0]])
        a, _ = model(src, torch.tensor([[1, 4, 5, 2]]))
        b, _ = model(src, torch.tensor([[1, 4, 7, 2]]))
        torch.testing.assert_close(a[:, :2], b[:, :2])
        self.assertFalse(torch.allclose(a[:, 2], b[:, 2]))

    def test_padding_does_not_change_valid_logits_or_loss(self):
        ids = torch.tensor([[1, 3, 2]])
        padded = torch.tensor([[1, 3, 2, 0, 0]])
        for model in self.models():
            model.eval()
            with self.subTest(model=type(model).__module__):
                if isinstance(model, Classifier):
                    a, la = model(ids, torch.tensor([1]))
                    b, lb = model(padded, torch.tensor([1]))
                else:
                    a, la = model(ids, ids)
                    b, lb = model(padded, padded)
                    b = b[:, :a.shape[1]]
                torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-5)
                torch.testing.assert_close(la, lb)

    def test_three_layers_shapes_and_backward(self):
        src = torch.tensor([[1, 3, 2, 0], [1, 4, 5, 2]])
        for model in self.models():
            with self.subTest(model=type(model).__module__):
                self.assertEqual(len(model.encoder.layers), 3)
                labels = (torch.tensor([1, 2]) if isinstance(model, Classifier) else
                          torch.tensor([[1, 2, 3, 0], [1, 2, 1, 3]])
                          if isinstance(model, Tagger) else src)
                logits, loss = model(src, labels)
                expected = ((2, 4) if isinstance(model, Classifier) else
                            (2, 3, 12) if isinstance(model, Translator) else (2, 4, 4))
                self.assertEqual(tuple(logits.shape), expected)
                if isinstance(model, Translator):
                    self.assertEqual(len(model.decoder.layers), 3)
                self.assertTrue(torch.isfinite(loss))
                loss.backward()
                for parameter in model.parameters():
                    if parameter.grad is not None:
                        self.assertTrue(torch.isfinite(parameter.grad).all())

    def test_generate_never_emits_bos_or_pad_before_eos(self):
        model = self.models()[2].eval()
        with torch.no_grad():
            model.lm_head.weight.zero_()
            model.lm_head.bias.zero_()
            model.lm_head.bias[0] = 20
            model.lm_head.bias[1] = 10
            model.lm_head.bias[2] = 5
        actual = model.generate(torch.tensor([[1, 3, 2], [1, 4, 2]]))
        self.assertEqual(actual.tolist(), [[1, 2], [1, 2]])

    def test_generation_limit_does_not_depend_on_source_padding(self):
        model = Translator(16, 2, 3, 3, 32, 0., VOCAB, max_tgt_len=56).eval()
        with torch.no_grad():
            model.lm_head.weight.zero_()
            model.lm_head.bias.zero_()
            model.lm_head.bias[3] = 5
        a = model.generate(torch.tensor([[1, 2]]))
        b = model.generate(torch.tensor([[1, 2, 0, 0]]))
        self.assertEqual(a.shape[1], 56)
        self.assertEqual(a.tolist(), b.tolist())

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA unavailable')
    def test_cuda_forward_backward(self):
        model = self.models()[2].cuda()
        src = torch.tensor([[1, 3, 2, 0]], device='cuda')
        _, loss = model(src, torch.tensor([[1, 5, 2]], device='cuda'))
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None))


if __name__ == '__main__':
    unittest.main()
