"""Small CPU checks for the training objectives. No pretrained weights needed."""

import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F
from transformers import LlamaConfig, LlamaForCausalLM

from experiments.kd.run import ce_kd
from shared import core
from shared.scoring import aggregate, f1


class Objectives(unittest.TestCase):
    def setUp(self):
        """Construct a tiny frozen decoder with the same three FFN projections."""
        torch.manual_seed(42)
        config = LlamaConfig(
            vocab_size=31,
            hidden_size=16,
            intermediate_size=24,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
        )
        self.model = LlamaForCausalLM(config).eval().requires_grad_(False)
        self.ids = torch.randint(0, 31, (1, 141))

    def test_structural_mask(self):
        """Verify that removing rows and columns matches masking the same channels."""
        with patch.object(core, "KEEP", 18):
            gates = core.Gates(self.model, torch.randn(2, 24))
            expected = core.hidden(self.model, self.ids)
            expected.square().sum().backward()
            self.assertTrue(
                all(
                    p.grad is not None and torch.isfinite(p.grad).all()
                    for p in gates.params
                )
            )
            mask = gates.mask()
            gates.close()
            core.structural(self.model, mask)
            actual = core.hidden(self.model, self.ids)
            torch.testing.assert_close(actual, expected.detach(), atol=1e-5, rtol=1e-5)
            self.assertEqual(self.model.model.layers[0].mlp.down_proj.in_features, 18)

    def test_kd(self):
        """Check two chunks of CE and Dense-to-student KL against a full softmax."""
        teacher = core.hidden(self.model, self.ids).detach() + torch.randn(1, 141, 16)
        m = core.attach_lora(self.model)
        ce, kd, n = ce_kd(m, teacher, self.ids, 0.25)
        logits = core.base(m).lm_head(core.hidden(m, self.ids)[:, :-1])
        ref = core.base(m).lm_head(teacher[:, :-1])
        torch.testing.assert_close(ce, F.cross_entropy(logits[0], self.ids[0, 1:]))
        expected = (
            F.kl_div(
                (logits / 2).log_softmax(-1), (ref / 2).softmax(-1), reduction="sum"
            )
            * 4
            / n
        )
        torch.testing.assert_close(kd, expected, atol=1e-6, rtol=1e-5)
        self.assertEqual(n, 140)
        baseline, zero, _ = ce_kd(m, None, self.ids, 0)
        torch.testing.assert_close(baseline, ce)
        self.assertEqual(float(zero.detach()), 0)
        (ce + 0.25 * kd).backward()
        self.assertTrue(
            any(p.grad is not None and p.grad.abs().sum() > 0 for p in m.parameters())
        )

    def test_shift(self):
        """Verify zero self-distance and distinguish marginal from paired drift."""
        x = torch.randn(2, 4, 8, 16)
        a = x.flatten(0, 2)
        b = a.flip(0)
        self.assertAlmostEqual(float(core.kl(a, b)), 0, places=5)
        self.assertAlmostEqual(float(core.mmd(a, b, 1)), 0, places=5)
        weights = {"fisher": torch.ones(4, 16)}
        self.assertEqual(float(core.penalty(x, x, "Ftask", weights)), 0)
        self.assertGreater(float(core.penalty(x, x.flip(2), "Ftask", weights)), 0)

    def test_scores(self):
        """Use token and instruction counts rather than averaging prompt means."""
        result = aggregate("wiki", [dict(nll=1, tokens=1), dict(nll=1, tokens=3)])
        self.assertEqual(result["nll"], 0.5)
        rows = [
            dict(strict_prompt=True, strict_instruction=[1, 1]),
            dict(strict_prompt=False, strict_instruction=[0]),
        ]
        self.assertEqual(aggregate("ifeval", rows)["strict_instruction"], 2 / 3)
        self.assertEqual(f1("The cat.", ["dog", "cat"]), 1)
