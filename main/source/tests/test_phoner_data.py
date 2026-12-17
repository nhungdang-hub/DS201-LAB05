import json
import tempfile
import unittest
from pathlib import Path

from data_utils.phoner import Vocab, PhoNER


class PhoNERDataTests(unittest.TestCase):
    def fixture(self, root, split, words, tags):
        path = Path(root) / (split + '_syllable.json')
        path.write_text(json.dumps({'words': words, 'tags': tags}) + '\n', encoding='utf-8')
        return str(path)

    def test_vocab_does_not_read_held_out_tags_or_words(self):
        with tempfile.TemporaryDirectory() as root:
            self.fixture(root, 'train', ['Known'], ['O'])
            self.fixture(root, 'test', ['Secret'], ['B-SECRET'])
            vocab = Vocab(root)
            self.assertNotIn('B-SECRET', vocab.l2i)
            self.assertNotIn('secret', vocab.stoi)
            self.assertEqual(vocab.encode_sentence(['Unknown']).tolist(), [1])

    def test_rejects_misaligned_and_empty_sequences(self):
        with tempfile.TemporaryDirectory() as root:
            path = self.fixture(root, 'train', ['Known'], ['O'])
            vocab = Vocab(root)
            for words, tags in [(['a', 'b'], ['O']), ([], [])]:
                with self.subTest(words=words):
                    self.fixture(root, 'train', words, tags)
                    with self.assertRaisesRegex(ValueError, 'words|empty'):
                        PhoNER(path, vocab)[0]


if __name__ == '__main__':
    unittest.main()
