import unittest
import numpy as np
import torch
from torch import nn
from torch.optim import Adam
from src.data import synthetic_news, prepare_data
from src.model import NewsClassifier
from src.engine import seed_everything, select_device, train_epoch, evaluate


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        seed_everything(42)
        texts, labels = synthetic_news()
        cls.train, cls.val, cls.vec, cls.t, cls.v = prepare_data(texts, labels, 42, 1000, 32)

    def test_device(self):
        self.assertIn(select_device().type, {'cpu', 'cuda', 'mps'})

    def test_split(self):
        self.assertEqual(len(self.t), 320)
        self.assertEqual(len(self.v), 80)
        self.assertFalse(set(self.t) & set(self.v))
        self.assertEqual(len(set(self.t) | set(self.v)), 400)
        _, labels = synthetic_news()
        np.testing.assert_array_equal(np.bincount(labels[self.t]), [80]*4)
        np.testing.assert_array_equal(np.bincount(labels[self.v]), [20]*4)

    def test_no_leakage(self):
        texts, y = synthetic_news()
        for i in self.v:
            texts[i] += ' validationonlytoken'
        _, _, vec, _, _ = prepare_data(texts, y, 42, 1000, 32)
        self.assertNotIn('validationonlytoken', vec.vocabulary_)

    def test_shape_dtype(self):
        x, y = next(iter(self.train))
        self.assertEqual(x.dtype, torch.float32)
        self.assertEqual(y.dtype, torch.int64)
        self.assertEqual(NewsClassifier(x.shape[1])(x).shape, (32, 4))

    def test_training_and_validation(self):
        device = torch.device('cpu')
        model = NewsClassifier(len(self.vec.vocabulary_))
        optim = Adam(model.parameters(), lr=.001)
        criterion = nn.CrossEntropyLoss()
        before = [p.detach().clone() for p in model.parameters()]
        initial, _ = evaluate(model, self.val, criterion, device)
        for _ in range(8):
            loss, acc = train_epoch(model, self.train, criterion, optim, device)
        self.assertTrue(any(not torch.equal(p, q) for p, q in zip(before, model.parameters())))
        trained = [p.detach().clone() for p in model.parameters()]
        grads = [p.grad.detach().clone() for p in model.parameters()]
        final, accuracy = evaluate(model, self.val, criterion, device)
        self.assertLess(final, initial)
        self.assertGreater(accuracy, .25)
        self.assertFalse(model.training)
        for p, old, grad in zip(model.parameters(), trained, grads):
            self.assertTrue(torch.equal(p, old))
            self.assertTrue(torch.equal(p.grad, grad))


if __name__ == '__main__':
    unittest.main()
