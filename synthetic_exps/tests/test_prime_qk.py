import csv
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import torch

from synthetic_exps.evaluate import main as evaluate_main
from synthetic_exps.train import ROOT
from synthetic_exps.utils.data_utils import get_tokenizer
from synthetic_exps.utils.model_utils import get_model
from synthetic_exps.utils.prime_qk_eval import count_matches, install_chunked_attention
from synthetic_exps.utils.train_utils import (
    WSDScheduler,
    apply_fp8_simulation,
    make_plateau_detector,
)


class PrimeQKModelTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.num_threads = torch.get_num_threads()
        torch.set_num_threads(2)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.num_threads)

    def make_model(self, name="QK_prime_1_no_scalar", width=32):
        config = json.loads((ROOT / "configs/synthetic/prime_qk.json").read_text())
        args = SimpleNamespace(**dict(config, model=name, hidden_size=width, seed=42))
        tokenizer, _, _ = get_tokenizer(args)
        torch.manual_seed(42)
        return get_model(args, tokenizer), tokenizer, args

    def test_shared_weights_and_paper_periods(self):
        qk, _, _ = self.make_model(width=256)
        vo, _, _ = self.make_model("VO_1_no_scalar", width=256)
        self.assertEqual(list(qk.state_dict()), list(vo.state_dict()))
        for name, value in qk.state_dict().items():
            self.assertTrue(torch.equal(value, vo.state_dict()[name]), name)
        attention = qk.layers[0].attention
        self.assertEqual(type(attention).__name__, "GPTPrimeQKAttention")
        self.assertEqual(type(qk.layers[1].attention).__name__, "GPTNoPEAttention")
        self.assertEqual(attention.head_primes.tolist(), [5, 7, 11, 13])
        self.assertEqual(attention.rotary_ndims, 32)

    @torch.no_grad()
    def test_rotation_formula_and_cached_values(self):
        model, _, _ = self.make_model()
        attention = model.layers[0].attention.eval()
        x = torch.randn(1, 5, 32)
        positions = torch.arange(5).unsqueeze(0)
        qkv = attention.query_key_value(x).view(1, 5, 4, 24)
        q, k, v = [part.transpose(1, 2) for part in qkv.chunk(3, dim=-1)]
        frequencies = 2 * torch.pi / torch.tensor([5, 7, 11, 13], dtype=torch.float32)
        angle = positions[:, None, :, None] * frequencies[None, :, None, None]

        def rotate(tensor):
            part = tensor[..., :4].reshape(1, 4, 5, 2, 2)
            even, odd = part[..., 0], part[..., 1]
            rotated = torch.stack((even * angle.cos() - odd * angle.sin(),
                                   even * angle.sin() + odd * angle.cos()), -1).flatten(-2)
            return torch.cat((rotated, tensor[..., 4:]), -1)

        q_rot, k_rot = rotate(q), rotate(k)
        scores = q_rot @ k_rot.transpose(-2, -1) * attention.norm_factor
        causal = torch.ones(5, 5, dtype=torch.bool).tril()
        scores = scores.masked_fill(~causal, torch.finfo(scores.dtype).min)
        expected = torch.softmax(scores, -1) @ v
        expected = attention.dense(expected.transpose(1, 2).reshape(1, 5, 32))
        actual, (cached_key, cached_value) = attention(x, position_ids=positions, use_cache=True)
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(cached_key, k_rot)
        torch.testing.assert_close(cached_value, v)

    @torch.no_grad()
    def test_chunking_matches_full_and_cached_forward(self):
        model, tokenizer, _ = self.make_model()
        model.eval()
        x = tokenizer("$abc;:abc.").unsqueeze(0)
        expected = model(x, use_cache=False)["logits"]
        prefix = model(x[:, :4], use_cache=True)
        tail = model(x[:, 4:], past_key_values=prefix["past_key_values"], use_cache=True)
        torch.testing.assert_close(tail["logits"], expected[:, 4:])

        install_chunked_attention(model, 3)
        torch.testing.assert_close(model(x, use_cache=False)["logits"], expected)
        prefix = model(x[:, :4], use_cache=True)
        tail = model(x[:, 4:], past_key_values=prefix["past_key_values"], use_cache=True)
        torch.testing.assert_close(tail["logits"], expected[:, 4:])

    def test_fp8_update_and_evaluation_cli(self):
        model, tokenizer, args = self.make_model()
        apply_fp8_simulation(model)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
        x = tokenizer("$abc;:abc.").unsqueeze(0)
        loss = model(x, use_cache=False)["logits"].float().square().mean()
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None))
        optimizer.step()

        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            (run / "args.json").write_text(json.dumps(vars(args)))
            model.save_pretrained(run / "latest")
            output = run / "scores.csv"
            evaluate_main([
                "--run-dir", str(run), "--min-length", "8", "--max-length", "8",
                "--query-chunk-size", "3", "--output", str(output),
            ])
            with output.open(newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual([row["distribution"] for row in rows], ["iid", "L100", "identical"])
            for row in rows:
                self.assertEqual(row["string_length"], "8")
                exact, payload, eos = (float(row[key]) for key in
                                       ("string_accuracy", "payload_exact_accuracy", "eos_accuracy"))
                self.assertLessEqual(exact, min(payload, eos))
                self.assertAlmostEqual(float(row["character_accuracy"]),
                                       (8 * float(row["payload_char_accuracy"]) + eos) / 9)


class PrimeQKProtocolTest(unittest.TestCase):
    def test_payload_and_eos_are_scored_independently(self):
        self.assertEqual(count_matches([1, 2, 1], [1, 2, 9]), (2, True, False))
        self.assertEqual(count_matches([9, 2, 9], [1, 2, 9]), (1, False, True))
        self.assertEqual(count_matches([1, 2, 9], [1, 2, 9]), (2, True, True))

    def test_budget_triggers_cooldown_at_150000(self):
        args = SimpleNamespace(**json.loads((ROOT / "configs/synthetic/prime_qk.json").read_text()))
        optimizer = SimpleNamespace(param_groups=[{"lr": args.lr}])
        scheduler = WSDScheduler(optimizer, args.num_warmup_steps,
                                 args.steps // args.gradient_accumulation_steps,
                                 cooldown_fraction=args.cooldown_fraction)
        for _ in range(149999):
            scheduler.step()
        self.assertIsNone(scheduler.cooldown_start)
        scheduler.step()
        self.assertEqual(scheduler.cooldown_start, 150000)
        self.assertEqual(scheduler.cooldown_length, 45000)
        for _ in range(44999):
            scheduler.step()
        self.assertFalse(scheduler.is_done())
        scheduler.step()
        self.assertTrue(scheduler.is_done())
        self.assertEqual(scheduler.step_count, 195000)
        self.assertEqual(optimizer.param_groups[0]["lr"], 0)

    def test_loss_threshold_can_trigger_cooldown_before_cap(self):
        args = SimpleNamespace(**json.loads((ROOT / "configs/synthetic/prime_qk.json").read_text()))
        detector = make_plateau_detector(args)
        self.assertFalse(detector.update(800, 0.01))
        for step in range(1600, 600000, 800):
            if detector.update(step, 1e-8):
                break
        self.assertTrue(detector.is_plateau())
        self.assertLess(step // args.gradient_accumulation_steps, 150000)


if __name__ == "__main__":
    unittest.main()
