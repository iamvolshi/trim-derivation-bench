"""Tests for the Dec 4, 2026 bench strengthening.

Held-out scoring, blind repair, tiny-net baseline, LM mini-bench,
plus the core invariants they rest on. Small configs, CPU, no
network (the LM test uses synthetic tokens; the real WikiText run
is lm_bench.py).
"""

from __future__ import annotations

import unittest

import numpy as np

from pointer_table.bench import data
from pointer_table.blind_repair import run_blind_repair, seal, verify
from pointer_table.heldout import (dense_loss, held_out_data,
                                    train_dense_weights)
from pointer_table.roundtrip import deserialize, serialize
from pointer_table.tiny_baseline import (TINY_WIDTHS, injure_dense,
                                         n_params, retrain_to_recover)
from pointer_table.train_trim_derivation import (build_from_snapshot,
                                                 finetune, train_stage1)


class TestHeldOut(unittest.TestCase):
    def test_heldout_points_are_fresh_and_exact(self):
        x, y = data()
        xh, yh = held_out_data()
        self.assertEqual(xh.shape, (1024, 1))
        # same function, different draw
        np.testing.assert_allclose(
            yh, np.sin(2 * xh) + 0.5 * np.sin(5 * xh))
        self.assertFalse(np.allclose(np.sort(xh.ravel())[:256],
                                     np.sort(x.ravel())))

    def test_dense_weights_trainer_matches_protocol(self):
        x, y = data()
        xh, yh = held_out_data()
        w, b, losses = train_dense_weights([1, 16, 16, 1], x, y, steps=50)
        self.assertEqual(len(losses), 50)
        self.assertAlmostEqual(dense_loss(w, b, x, y), losses[-1], places=12)
        self.assertTrue(np.isfinite(dense_loss(w, b, xh, yh)))


def _small_trim_net():
    x, y = data()
    agg = train_stage1([1, 64, 64, 1], x, y, steps=200, lr=0.02)
    net = build_from_snapshot(agg, 16, 16)
    finetune(net, x, y, steps=200, lr=0.02)
    return net, x, y


class TestBlindRepair(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.net, cls.x, cls.y = _small_trim_net()

    def test_clean_net_verifies_clean(self):
        s = seal(self.net)
        f = verify(self.net, s)
        self.assertEqual(f.blocks, [])
        self.assertEqual(f.centers, [])
        self.assertEqual(f.pattern_values, [])
        self.assertEqual(f.pattern_map, [])
        self.assertEqual(f.bias_trims, [])

    def test_blind_repair_detects_and_restores_exactly(self):
        result = run_blind_repair(
            self.net, self.x, self.y,
            corrupt_kwargs={"frac": 0.1, "n_pattern_values": 2,
                            "n_pattern_map": 2, "n_centers": 10,
                            "n_bias_trims": 10, "seed": 7})
        self.assertGreater(result["total_corrupted"], 0)
        self.assertEqual(result["detection_rate"], 1.0)
        self.assertEqual(result["clean_false_positives"], 0)
        self.assertTrue(result["exact"])
        self.assertEqual(result["post_repair_findings"], 0)
        self.assertEqual(result["gradient_steps"], 0)
        self.assertLess(result["loss_corrupted"], result["loss_before"] + 10)
        self.assertGreater(result["loss_corrupted"], result["loss_before"])


class TestTinyBaseline(unittest.TestCase):
    def test_tiny_net_is_97_params(self):
        self.assertEqual(n_params(TINY_WIDTHS), 97)

    def test_injury_hurts_and_retraining_recovers(self):
        x, y = data()
        w, b, _ = train_dense_weights(TINY_WIDTHS, x, y, steps=2000)
        before = dense_loss(w, b, x, y)
        w2, b2, hurt = injure_dense(w, b, frac=0.3)
        self.assertGreater(hurt, 0)
        self.assertGreater(dense_loss(w2, b2, x, y), before)
        rec = retrain_to_recover(w2, b2, x, y, target_loss=before,
                                 max_steps=20000)
        self.assertTrue(rec["recovered"])
        self.assertGreater(rec["steps"], 0)


class TestRoundtripInvariant(unittest.TestCase):
    def test_serialize_reload_loss_identical(self):
        net, x, y = _small_trim_net()
        reloaded = deserialize(serialize(net))
        self.assertAlmostEqual(reloaded.loss(x, y), net.loss(x, y),
                               places=12)


try:
    import torch  # noqa: F401
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


@unittest.skipUnless(HAS_TORCH, "torch not installed (requirements-lm.txt)")
class TestLMBenchSmoke(unittest.TestCase):
    def test_derived_and_dense_train_and_render(self):
        from pointer_table.lm_bench import (DenseGPT, DerivedGPT,
                                             derived_bundle_bytes,
                                             dense_bundle_bytes,
                                             heldout_perplexity,
                                             render_once, train_arm)
        rng = np.random.default_rng(11)
        train = rng.integers(0, 50257, size=8192, dtype=np.int64)
        val = rng.integers(0, 50257, size=8192, dtype=np.int64)

        torch.manual_seed(11)
        dense = DenseGPT(64)
        curve, _ = train_arm("dense-smoke", dense, train, val, steps=2)
        self.assertTrue(all(np.isfinite(v) for v in curve.values()))

        torch.manual_seed(11)
        derived = DerivedGPT(64)
        curve, _ = train_arm("derived-smoke", derived, train, val,
                             steps=2, consolidate=True)
        self.assertTrue(all(np.isfinite(v) for v in curve.values()))

        hp = heldout_perplexity(derived, val, n_batches=2)
        self.assertTrue(np.isfinite(hp["perplexity"]))

        vb = derived_bundle_bytes(derived)
        db = dense_bundle_bytes(dense)
        self.assertLess(vb["trainable_scalars"], db["params"])
        self.assertLess(vb["bundle_bytes"], db["float32_bytes"])

        rendered = render_once(derived)
        x = torch.from_numpy(val[:1024].reshape(2, 512))
        with torch.no_grad():
            diff = float((rendered(x) - derived(x)).abs().max())
        self.assertLess(diff, 1e-4)


if __name__ == "__main__":
    unittest.main()
