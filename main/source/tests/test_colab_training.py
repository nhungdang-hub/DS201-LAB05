import json
import tempfile
import unittest
from pathlib import Path

import torch

from train_colab import run_job


class ColabTrainingTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.data = self.root / 'data'
        self.data.mkdir()
        samples = {'0': {'review': 'blue sky', 'domain': 'a'},
                   '1': {'review': 'green grass', 'domain': 'b'}}
        for split in ['train', 'dev', 'test']:
            (self.data / (split + '.json')).write_text(json.dumps(samples), encoding='utf-8')
        self.settings = dict(d_model=8, head=2, d_ff=16, dropout=0., batch_size=2, max_epochs=1)

    def run_training(self, **changes):
        return run_job('viocd', self.root / 'run', self.data,
                       settings={**self.settings, **changes}, device='cpu')

    def test_saves_checkpoint_history_vocabulary_and_test_predictions(self):
        scores = self.run_training()
        folder = self.root / 'run'
        self.assertIn('f1', scores)
        checkpoint = torch.load(folder / 'last_model.pth', weights_only=True)
        self.assertEqual(checkpoint['epoch'], 0)
        self.assertIn('optimizer', checkpoint)
        self.assertIn('scheduler', checkpoint)
        self.assertIn('rng_state', checkpoint)
        self.assertTrue((folder / 'best_model.pth').is_file())
        history = [json.loads(line) for line in (folder / 'history.jsonl').read_text().splitlines()]
        self.assertEqual(len(history), 1)
        self.assertGreater(history[0]['train_loss'], 0)
        self.assertEqual(set(json.loads((folder / 'vocab.json').read_text())['i2l']), {'a', 'b'})
        predictions = json.loads((folder / 'test-predictions.json').read_text())
        self.assertEqual(len(predictions), 2)
        self.assertEqual(predictions[0]['text'], 'blue sky')
        self.assertEqual(sum(map(sum, json.loads((folder / 'confusion-matrix.json').read_text())['matrix'])), 2)

    def test_resume_does_not_repeat_completed_epochs(self):
        self.run_training()
        self.run_training(max_epochs=2)
        folder = self.root / 'run'
        history = [json.loads(line) for line in (folder / 'history.jsonl').read_text().splitlines()]
        self.assertEqual([row['epoch'] for row in history], [0, 1])
        self.assertEqual(torch.load(folder / 'last_model.pth', weights_only=True)['epoch'], 1)

    def test_rejects_changed_model_configuration_on_resume(self):
        self.run_training()
        with self.assertRaisesRegex(ValueError, 'configuration'):
            self.run_training(d_model=16)

    def test_resume_matches_uninterrupted_training_with_dropout(self):
        settings = {**self.settings, 'max_epochs': 2, 'dropout': 0.2, 'batch_size': 1}
        run_job('viocd', self.root / 'continuous', self.data, settings=settings, device='cpu')
        run_job('viocd', self.root / 'split', self.data,
                settings={**settings, 'max_epochs': 1}, device='cpu')
        run_job('viocd', self.root / 'split', self.data, settings=settings, device='cpu')
        continuous = torch.load(self.root / 'continuous/last_model.pth', weights_only=True)['state_dict']
        resumed = torch.load(self.root / 'split/last_model.pth', weights_only=True)['state_dict']
        for key in continuous:
            torch.testing.assert_close(continuous[key], resumed[key], rtol=0, atol=0)

    def test_ner_and_translation_complete_a_real_training_cycle(self):
        for task in ['phoner', 'phomt']:
            with self.subTest(task=task):
                folder = self.root / task
                folder.mkdir()
                for split in ['train', 'dev', 'test']:
                    if task == 'phoner':
                        records = [{'words': ['Lan', 'hello'], 'tags': ['B-PERSON', 'O']}] * 2
                        (folder / (split + '_syllable.json')).write_text(
                            '\n'.join(json.dumps(item) for item in records), encoding='utf-8')
                    else:
                        records = [{'english': 'i like blue sky', 'vietnamese': 'toi thich bau troi'}] * 2
                        (folder / ('small-' + split + '.json')).write_text(json.dumps(records), encoding='utf-8')
                result = run_job(task, self.root / (task + '-run'), folder,
                                 settings={**self.settings, 'max_tgt_len': 8}, device='cpu')
                self.assertTrue(all(0 <= score <= 1 for score in result.values()))
                predictions = json.loads((self.root / (task + '-run/test-predictions.json')).read_text())
                self.assertEqual(len(predictions), 2)
                if task == 'phoner':
                    self.assertEqual(len(predictions[0]['tokens']), len(predictions[0]['predictions']))


if __name__ == '__main__':
    unittest.main()
