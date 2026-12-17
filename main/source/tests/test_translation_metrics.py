import importlib.util
import unittest
from pathlib import Path


spec = importlib.util.spec_from_file_location('assignment_3', Path(__file__).resolve().parents[1] / 'assignment-3.py')
assignment = importlib.util.module_from_spec(spec)
spec.loader.exec_module(assignment)


class TranslationMetricTests(unittest.TestCase):
    def test_exact_translation_and_empty_hypothesis(self):
        exact = assignment.compute_scores(['a b c d'], ['a b c d'])
        self.assertAlmostEqual(exact['bleu'], 1.)
        self.assertAlmostEqual(exact['rouge-L'], 1.)
        self.assertAlmostEqual(exact['meteor'], 0.9921875)
        self.assertEqual(assignment.compute_scores(['a b c d'], ['']),
                         {'bleu': 0., 'rouge-L': 0., 'meteor': 0.})

    def test_rejects_empty_or_unpaired_evaluation(self):
        for refs, hypos in [([], []), (['a'], []), (['a'], ['a', 'b']), ([''], ['a'])]:
            with self.subTest(refs=refs, hypos=hypos):
                with self.assertRaises(ValueError):
                    assignment.compute_scores(refs, hypos)

    def test_repeated_candidate_tokens_do_not_inflate_meteor_above_one(self):
        scores = assignment.compute_scores(['a b c d'], ['a ' * 20])
        self.assertGreaterEqual(scores['meteor'], 0.)
        self.assertLessEqual(scores['meteor'], 1.)
        self.assertEqual(assignment.compute_scores(['a b c d'], ['x y z t'])['meteor'], 0.)


if __name__ == '__main__':
    unittest.main()
