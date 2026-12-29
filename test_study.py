import unittest

import numpy as np
import torch
from scipy.special import expit
from sklearn.linear_model import LogisticRegression

from common import binary_metrics, ece_binary
from study import SharedFieldNet


class ResearchPrimitiveTests(unittest.TestCase):
    def test_zero_field_integrators_agree(self):
            euler = SharedFieldNet(3, 4, "euler")
            heun = SharedFieldNet(3, 4, "heun")
            with torch.no_grad():
                euler.field.weight.zero_()
                euler.field.bias.zero_()
            heun.load_state_dict(euler.state_dict())
            x = torch.randn(4, 3)
            self.assertTrue(torch.allclose(euler(x), heun(x)))


if __name__ == "__main__":
    unittest.main()
