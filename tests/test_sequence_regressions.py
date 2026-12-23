"""CPU regression tests for sequence operations. Run with python -m unittest discover -s tests."""

import unittest

import torch

from src.models.functional.unroll import interleave
from src.models.sequence.attention.mha import MultiheadAttention
from src.models.sequence.kernels.kernel import EMAKernel
from src.models.sequence.modules.s4nd import S4ND
from src.tasks.decoders import SequenceDecoder
from src.utils.permutations import decode


class SequenceRegressions(unittest.TestCase):
    def test_pooled_prefixes_divide_along_time(self):
        x = torch.arange(40, dtype=torch.float32).reshape(2, 5, 4)
        decoder = SequenceDecoder(d_model=4, l_output=3, mode="pool")
        expected = torch.stack([x[:, :i].mean(1) for i in range(3, 6)], dim=1)
        torch.testing.assert_close(decoder(x), expected)

    def test_causal_steps_match_full_attention(self):
        model = MultiheadAttention(8, 2, causal=True).eval()
        x = torch.randn(2, 5, 8)
        full, _ = model(x)
        state = None
        outputs = []
        for token in x.unbind(1):
            step, state = model.step(token, state)
            outputs.append(step)
        torch.testing.assert_close(torch.stack(outputs, dim=1), full)

    def test_interleave_accepts_negative_leading_dimension(self):
        x = torch.arange(10).reshape(5, 2)
        result = interleave(x[::2], x[1::2], uneven=True, dim=-2)
        torch.testing.assert_close(result, x)

    def test_ema_kernel_channels(self):
        for bidirectional in (False, True):
            with self.subTest(bidirectional=bidirectional):
                kernel = EMAKernel(
                    d_model=4, channels=2, efficient_bidirectional=bidirectional
                )
                output, _ = kernel(L=5)
                self.assertEqual(output.shape, (2, 4, 5))

    def test_reinitialize_time_kernel(self):
        for mode in ("diag", "dplr"):
            with self.subTest(mode=mode):
                model = S4ND(4, d_state=8, l_max=[4, 6, 6], dim=3, mode=mode).eval()
                time, height, width = model.kernel
                model._reinit(normalize=True)
                self.assertIsNot(model.kernel[0], time)
                self.assertIsInstance(model.kernel[0], type(time))
                self.assertFalse(model.kernel[0].training)
                self.assertIs(model.kernel[1], height)
                self.assertIs(model.kernel[2], width)
                x = torch.randn(2, 4, 4, 6, 6)
                output, _ = model(x)
                self.assertEqual(output.shape, x.shape)
                self.assertTrue(torch.isfinite(output).all())
                # Compare the axis product against the joint einsum implementation.
                model.contract_version = 1
                expected, _ = model(x)
                torch.testing.assert_close(output, expected)

    def test_hilbert_error_reports_total_bits(self):
        with self.assertRaisesRegex(ValueError, "66 bits total"):
            decode([0], num_dims=3, num_bits=22)
