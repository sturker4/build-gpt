"""Module 11 tests for mygpt/train/loop.py (Trainer) and mygpt/train/checkpoint.py (Tasks 2-9).

Where the expected values come from (details in tests/fixtures/PROVENANCE.md):
1. fixtures/m11_upstream_goldens.json: Karpathy's build-nanogpt train_gpt2.py (commit
   6104ab1) run privately from its own source: its GPT classes, its DataLoaderLite, its
   get_lr, and its optimization-step and validation code (lines 482-508 and 382-393),
   float32 on CPU. Both sides start from the SAME weights (fill_weights below writes a
   seeded pattern into every parameter by name; freezes the names) and read the
   SAME token files (make_data below, llm.c format). Compared: per-step loss, learning
   rate, gradient norm before clipping, validation loss, and the sum / absolute sum of all
   parameters after the run (a sensitive fingerprint of the updates).
2. Identities checked inside the test: accumulating 4 micro-batches of B=2 equals one
   batch of B=8 over the same rows (loss and every gradient, atol 1e-5); a resumed run
   equals the uninterrupted one (atol 1e-6); timing fields multiply out to the tokens
   per step, including with a stand-in two-process DDPInfo; dt_ms covers an
   artificially slowed optimizer.step().
3. The single-batch overfit threshold (loss < 0.2 within 200 steps) was checked privately
   on build-nanogpt's code (first below 0.2 at step 64, 0.0016 at step 199) and on the
   course reference.

Learner names are fetched inside the tests. A missing Module 09 or 10 piece fails with a
"Module NN is a prerequisite" message.
"""

from __future__ import annotations

import importlib
import json
import math
import struct
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from mygpt_support.testing import learner_attr

GOLD = json.loads((Path(__file__).parent / "fixtures" / "m11_upstream_goldens.json").read_text())
SC = GOLD["scenarios"]
MODEL = GOLD["model"]  # block_size 16, vocab_size 64, n_layer 2, n_head 2, n_embd 32

LOSS_ATOL = 2e-5       # learner vs build-nanogpt, float32 CPU (different attention code paths)
SUM_ATOL = 2e-3        # parameter sum over ~28k values after a few AdamW steps


# ── fetching learner code ─────────────────────────────────────────────────────────────

_PREREQ = {"M09": ("09_gpt2_model", "mygpt/model/gpt.py"), "M10": ("10_data_pipeline", "mygpt/data/loader.py")}


def _require(module_path, name, tag):
    try:
        return learner_attr(module_path, name, tag)
    except (NotImplementedError, ImportError):
        d, f = _PREREQ[tag]
        raise NotImplementedError(
            f"M11: Module {tag[1:]} is a prerequisite: {f} must define {name}. Finish it first "
            f"(uv run pytest modules/{d} -q)."
        ) from None


def GPT():
    return _require("mygpt.model.gpt", "GPT", "M09")


def GPTConfig():
    return _require("mygpt.model.gpt", "GPTConfig", "M09")


def Loader():
    return _require("mygpt.data.loader", "DataLoaderLite", "M10")


def m11(module, name):
    GPTConfig()
    importlib.import_module(f"mygpt.train.{module}")
    return learner_attr(f"mygpt.train.{module}", name, "M11")


# ── data and weights shared with the private golden script ────────────────────────────


def bin_bytes(tokens):
    """llm.c token file: int32[256] header [20240520, 1, n, 0...] then uint16 tokens."""
    tokens = np.asarray(tokens, dtype=np.int64)
    return struct.pack("<256i", 20240520, 1, len(tokens), *([0] * 253)) + tokens.astype("<u2").tobytes()


def make_data(d: Path) -> Path:
    g = GOLD["data"]
    d.mkdir(parents=True, exist_ok=True)
    (d / "syn_train_000000.bin").write_bytes(bin_bytes(np.random.default_rng(g["train_seed"]).integers(0, g["vocab"], g["n_train"])))
    (d / "syn_val_000000.bin").write_bytes(bin_bytes(np.random.default_rng(g["val_seed"]).integers(0, g["vocab"], g["n_val"])))
    return d


@torch.no_grad()
def fill_weights(model, seed=GOLD["fill_seed"]):
    """Overwrite every parameter, by sorted name, with a seeded pattern (independent of init code)."""
    g = torch.Generator().manual_seed(seed)
    params = dict(model.named_parameters())
    for name in sorted(params):
        p = params[name]
        noise = torch.randn(p.shape, generator=g, dtype=torch.float32)
        if p.dim() >= 2:
            p.copy_(0.02 * noise)
        elif name.endswith("weight"):
            p.copy_(1.0 + 0.1 * noise)
        else:
            p.copy_(0.02 * noise)


BASE = dict(B=4, T=16, total_batch_size=64, max_steps=100, warmup_steps=0, max_lr=1e-3, min_lr=1e-3,
            weight_decay=0.1, betas=(0.9, 0.95), grad_clip=0.0, eval_interval=0, eval_batches=5, log_interval=0,
            ckpt_interval=0, seed=0, dtype="float32", compile=False, device="cpu")


def make_cfg(tmp_path, dropout=0.0, data=None, **kw):
    args = dict(BASE)
    args.update(kw)
    model = GPTConfig()(**MODEL, dropout=dropout, bias=True)
    data = data or make_data(tmp_path / "data")
    return m11("config", "TrainConfig")(model=model, data_dir=str(data), out_dir=str(tmp_path / "ckpt"),
                                        log_dir=str(tmp_path / "logs"), **args)


def make_trainer(cfg, ddp=None, fill=True, val_B=None):
    torch.manual_seed(0)
    model = GPT()(cfg.model)
    if fill:
        fill_weights(model)
    tl = Loader()(cfg.data_dir, "train", B=cfg.B, T=cfg.T)
    vl = Loader()(cfg.data_dir, "val", B=val_B or cfg.B, T=cfg.T)
    return m11("loop", "Trainer")(cfg, model, tl, vl, ddp)


def scenario_cfg(tmp_path, name, **extra):
    c = {k: v for k, v in SC[name]["cfg"].items()}
    c.update(extra)
    return make_cfg(tmp_path, **c)


def run_steps(trainer, n):
    return [trainer.train_step() for _ in range(n)]


def param_sums(model):
    ps = list(model.parameters())
    return float(sum(p.detach().double().sum() for p in ps)), float(sum(p.detach().double().abs().sum() for p in ps))


def global_grad_norm(model):
    return math.sqrt(sum(float(p.grad.double().pow(2).sum()) for p in model.parameters() if p.grad is not None))


def fake_ddp(world_size=2, is_master=False):
    return SimpleNamespace(rank=1, local_rank=1, world_size=world_size, device="cpu", is_master=is_master)


def read_log(cfg):
    p = Path(cfg.log_dir) / "train.jsonl"
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()]


def assert_close_list(got, expected, atol, what, task):
    bad = [(i, g, e) for i, (g, e) in enumerate(zip(got, expected)) if abs(g - e) > atol]
    assert len(got) == len(expected) and not bad, (
        f"{what}: expected (build-nanogpt) {[round(e, 7) for e in expected]}\n  observed {[round(g, 7) for g in got]}\n"
        f"  first mismatches (index, observed, expected): {bad[:3]}, tolerance {atol}."
    )


# ── Task 2 ────────────────────────────────────────────────────────────────────────────


class TestTrainStep:
    def test_attributes_and_optimizer(self, tmp_path):
        tr = make_trainer(make_cfg(tmp_path))
        for a in ("cfg", "model", "train_loader", "val_loader", "ddp", "world_size", "is_master", "device",
                  "grad_accum", "optimizer", "step"):
            assert hasattr(tr, a), f"Trainer must store the attribute {a!r} (contract in mygpt/train/loop.py)"
        assert (tr.step, tr.world_size, tr.is_master, tr.device, tr.ddp) == (0, 1, True, "cpu", None), (
            f"fresh single-process trainer: expected step 0, world_size 1, is_master True, device 'cpu', ddp None; "
            f"observed {tr.step}, {tr.world_size}, {tr.is_master}, {tr.device!r}, {tr.ddp!r}"
        )
        opt = tr.optimizer
        assert isinstance(opt, torch.optim.AdamW) and len(opt.param_groups) == 2, (
            f"the optimizer must be your Module 09 configure_optimizers result (AdamW, 2 groups); observed "
            f"{type(opt).__name__} with {len(opt.param_groups)} groups."
        )
        assert [g["weight_decay"] for g in opt.param_groups] == [0.1, 0.0] and opt.param_groups[0]["betas"] == (0.9, 0.95)

    def test_returns_dict_of_numbers(self, tmp_path):
        tr = make_trainer(make_cfg(tmp_path))
        out = tr.train_step()
        assert isinstance(out, dict) and {"step", "loss", "lr"} <= set(out), (
            f"train_step must return a dict with at least 'step', 'loss', 'lr'; observed {out!r}"
        )
        assert type(out["loss"]) is float and type(out["lr"]) is float, (
            f"'loss' and 'lr' must be Python floats (use .item() / float()), observed {type(out['loss']).__name__}, "
            f"{type(out['lr']).__name__}."
        )
        assert out["step"] == 0 and tr.step == 1 and tr.train_step()["step"] == 1 and tr.step == 2, (
            "the first call reports step 0 and leaves trainer.step == 1; the second reports 1 and leaves 2"
        )

    def test_losses_match_upstream(self, tmp_path):
        tr = make_trainer(scenario_cfg(tmp_path, "single_step"))
        outs = run_steps(tr, SC["single_step"]["steps"])
        assert_close_list([o["loss"] for o in outs], SC["single_step"]["loss"], LOSS_ATOL,
                          "losses of 5 steps (B=4, T=16, lr 1e-3)", 2)
        s, a = param_sums(tr.model)
        assert abs(s - SC["single_step"]["final_param_sum"]) < SUM_ATOL and abs(a - SC["single_step"]["final_param_abs_sum"]) < SUM_ATOL, (
            f"after 5 steps the parameters differ from build-nanogpt's: sum {s:.5f} vs {SC['single_step']['final_param_sum']:.5f}, "
            f"abs sum {a:.5f} vs {SC['single_step']['final_param_abs_sum']:.5f}."
        )

    def test_gradients_are_cleared_every_step(self, tmp_path):
        # lr 0: the weights never move, so the gradient left by step 2 must be the gradient of batch 2 alone
        cfg = make_cfg(tmp_path, max_lr=0.0, min_lr=0.0)
        a = make_trainer(cfg)
        run_steps(a, 2)
        b = make_trainer(cfg)
        b.train_loader.next_batch()  # skip batch 1
        b.train_step()
        name = "transformer.h.0.mlp.c_fc.weight"
        ga, gb = dict(a.model.named_parameters())[name].grad, dict(b.model.named_parameters())[name].grad
        assert ga is not None and gb is not None, (
            f"no gradient left in {name}.grad after train_step returned: clear the gradients at the START of the "
            f"step, not at the end, so they are still there to inspect afterwards (notebook §5)."
        )
        assert torch.allclose(ga, gb, atol=1e-6), (
            f"after two steps the gradient of {name} is not the gradient of the second batch alone (max diff "
            f"{(ga - gb).abs().max().item():.3e}): old gradients were added in."
        )

    def test_train_mode_and_parameters_move(self, tmp_path):
        tr = make_trainer(make_cfg(tmp_path))
        before = {n: p.detach().clone() for n, p in tr.model.named_parameters()}
        tr.model.eval()
        tr.train_step()
        assert tr.model.training, f"train_step must put the model in training mode."
        still = [n for n, p in tr.model.named_parameters() if torch.equal(p, before[n])]
        assert not still, f"parameters unchanged after a step: {still[:4]}"
        assert tr.train_loader.state_dict()["position"] == 64, "one step with grad_accum 1 consumes one batch of B*T = 64"


# ── Task 3 ────────────────────────────────────────────────────────────────────────────


class TestOverfitAndTiming:
    def test_overfits_a_single_batch(self, tmp_path):
        d = tmp_path / "one"
        d.mkdir()
        # exactly B*T + 1 = 65 tokens: the loader returns the same batch on every call
        (d / "one_train_000000.bin").write_bytes(bin_bytes(np.random.default_rng(1102).integers(0, 64, 65)))
        (d / "one_val_000000.bin").write_bytes(bin_bytes(np.random.default_rng(1102).integers(0, 64, 65)))
        tr = make_trainer(make_cfg(tmp_path, data=d, max_lr=3e-3, min_lr=3e-3, weight_decay=0.0))
        losses = [tr.train_step()["loss"] for _ in range(200)]
        assert losses[0] == pytest.approx(GOLD["overfit_upstream"]["no_clip"]["loss_at"]["0"], abs=LOSS_ATOL)
        assert losses[-1] < 0.2, (
            f"one batch of 64 tokens, 200 steps of AdamW at lr 3e-3: the loss should fall below 0.2 (build-nanogpt: "
            f"0.0016 at step 199). Observed at steps 0/50/100/150/199: "
            f"{[round(losses[i], 4) for i in (0, 50, 100, 150, 199)]}."
        )

    def test_timing_fields(self, tmp_path):
        tr = make_trainer(make_cfg(tmp_path))
        t0 = time.perf_counter()
        out = tr.train_step()
        wall_ms = (time.perf_counter() - t0) * 1000
        assert {"dt_ms", "tokens_per_sec"} <= set(out), f"train_step must report 'dt_ms' and 'tokens_per_sec'; keys {sorted(out)}"
        assert 0.5 * wall_ms <= out["dt_ms"] <= wall_ms + 1.0, (
            f"dt_ms must be the wall-clock time of the WHOLE step (batches, forward, backward, update) in "
            f"milliseconds: observed {out['dt_ms']:.3f} ms while the call took {wall_ms:.3f} ms. "
            f""
        )
        tokens = out["tokens_per_sec"] * out["dt_ms"] / 1000
        assert tokens == pytest.approx(64, rel=1e-6), (
            f"tokens_per_sec * dt_ms / 1000 should be the tokens in the step, B*T*grad_accum = 4*16*1 = 64; "
            f"observed {tokens:.3f}."
        )

    def test_timer_includes_the_update(self, tmp_path):
        # make optimizer.step() take at least 40 ms: a timer that stops before the update misses it
        tr = make_trainer(make_cfg(tmp_path))
        real_step = tr.optimizer.step

        def slow_step(*args, **kwargs):
            time.sleep(0.040)
            return real_step(*args, **kwargs)

        tr.optimizer.step = slow_step
        out = tr.train_step()
        assert out["dt_ms"] >= 40.0, (
            f"optimizer.step() was slowed to take at least 40 ms, but dt_ms = {out['dt_ms']:.3f}: the timer stops "
            f"before the update (or starts after it). dt_ms must cover the whole step."
        )


# ── Task 4 (with test_m11_schedule.py) ────────────────────────────────────────────────────


class TestGetLRInTrainer:
    def test_schedule_drives_the_optimizer(self, tmp_path):
        tr = make_trainer(scenario_cfg(tmp_path, "full"))
        hand = [5e-4, 1e-3, 1e-3, 1e-4 + 9e-4 * 0.5 * (1 + math.cos(math.pi / 4)), 5.5e-4,
                1e-4 + 9e-4 * 0.5 * (1 + math.cos(3 * math.pi / 4))]  # warmup 2, max_steps 6
        for s, expected in enumerate(hand):
            out = tr.train_step()
            assert out["lr"] == pytest.approx(expected, rel=1e-9), (
                f"step {s}: expected lr {expected:.6e} = get_lr({s}, cfg) (warmup 2, max_steps 6, 1e-3 -> 1e-4); "
                f"observed {out['lr']:.6e}."
            )
            in_groups = [g["lr"] for g in tr.optimizer.param_groups]
            assert all(v == pytest.approx(expected, rel=1e-9) for v in in_groups), (
                f"step {s}: every parameter group must hold the step's lr {expected:.6e}; observed {in_groups}"
            )
        assert_close_list(hand, SC["full"]["lr"], 1e-12, "the hand-computed schedule vs build-nanogpt", 4)


# ── Task 5 ────────────────────────────────────────────────────────────────────────────


class TestGradAccumulation:
    def test_grad_accum_arithmetic(self, tmp_path):
        data = make_data(tmp_path / "data")
        assert make_trainer(make_cfg(tmp_path, data=data, B=2, total_batch_size=128)).grad_accum == 4, (
            f"total_batch_size 128 with B*T = 2*16 = 32 needs grad_accum 4."
        )
        tr = make_trainer(make_cfg(tmp_path, data=data, B=2, total_batch_size=128), ddp=fake_ddp(world_size=2))
        assert tr.grad_accum == 2 and tr.world_size == 2, (
            f"with 2 processes each does half: 128 / (2*16*2) = 2; observed grad_accum {tr.grad_accum}. "
            f""
        )
        with pytest.raises(ValueError):
            make_trainer(make_cfg(tmp_path, data=data, B=3, total_batch_size=128))  # 128 / 48 is not an integer

    def test_accumulation_equals_full_batch(self, tmp_path):
        data = make_data(tmp_path / "data")
        small = make_trainer(make_cfg(tmp_path, data=data, B=2, total_batch_size=128))   # 4 micro-steps of 2 rows
        big = make_trainer(make_cfg(tmp_path, data=data, B=8, total_batch_size=128))     # 1 step of the same 8 rows
        a, b = small.train_step(), big.train_step()
        assert small.train_loader.state_dict()["position"] == 128, (
            f"one optimizer step must consume grad_accum = 4 micro-batches of 32 tokens; loader position "
            f"{small.train_loader.state_dict()['position']}, expected 128."
        )
        assert a["loss"] == pytest.approx(b["loss"], abs=1e-5), (
            f"reported loss: 4 micro-batches of B=2 gave {a['loss']:.6f}, one batch of B=8 over the same rows gave "
            f"{b['loss']:.6f}. The reported loss must be the MEAN over micro-batches."
        )
        gs, gb = dict(small.model.named_parameters()), dict(big.model.named_parameters())
        missing = [n for n in gs if gs[n].grad is None or gb[n].grad is None]
        assert not missing, (
            f"no gradients left after train_step for {missing[:3]}...: clear the gradients at the START of the step, "
            f"not at the end, so they are still there to inspect afterwards (notebook §5)."
        )
        worst = max((gs[n].grad - gb[n].grad).abs().max().item() for n in gs)
        ratio = global_grad_norm(small.model) / global_grad_norm(big.model)
        assert worst < 1e-5, (
            f"accumulated gradients differ from the full-batch gradients by up to {worst:.2e} (norm ratio "
            f"{ratio:.4f}; 4.0 would mean the micro-batch losses were summed, not averaged)."
        )

    def test_matches_upstream_and_tokens_per_step(self, tmp_path):
        tr = make_trainer(scenario_cfg(tmp_path, "accum4"))
        outs = run_steps(tr, SC["accum4"]["steps"])
        assert_close_list([o["loss"] for o in outs], SC["accum4"]["loss"], LOSS_ATOL, "losses with grad_accum 4", 5)
        s, _ = param_sums(tr.model)
        assert abs(s - SC["accum4"]["final_param_sum"]) < SUM_ATOL, (
            f"parameter sum after 3 accumulated steps {s:.5f}, build-nanogpt {SC['accum4']['final_param_sum']:.5f}"
        )
        tokens = outs[-1]["tokens_per_sec"] * outs[-1]["dt_ms"] / 1000
        assert tokens == pytest.approx(128, rel=1e-6), (
            f"tokens per step = B*T*grad_accum*world_size = 2*16*4*1 = 128; tokens_per_sec * dt_ms / 1000 gave "
            f"{tokens:.2f}."
        )

    def test_tokens_per_sec_counts_every_process(self, tmp_path):
        # a stand-in DDPInfo with 2 processes (no process group is started): this process does half of the
        # micro-steps, but the step's throughput counts the tokens of both
        cfg = make_cfg(tmp_path, B=2, total_batch_size=128)
        tr = make_trainer(cfg, ddp=fake_ddp(world_size=2, is_master=True))
        out = tr.train_step()
        assert tr.grad_accum == 2 and tr.train_loader.state_dict()["position"] == 64, (
            f"2 processes, B*T = 32, 128 tokens per step: each process does grad_accum 2 micro-steps (64 tokens); "
            f"observed grad_accum {tr.grad_accum}, loader position {tr.train_loader.state_dict()['position']}"
        )
        tokens = out["tokens_per_sec"] * out["dt_ms"] / 1000
        assert tokens == pytest.approx(128, rel=1e-6), (
            f"tokens per step = B*T*grad_accum*world_size = 2*16*2*2 = 128 (all processes together); "
            f"tokens_per_sec * dt_ms / 1000 gave {tokens:.2f}."
        )

    def test_backward_sync_flag_on_last_micro_step(self, tmp_path):
        cfg = make_cfg(tmp_path, B=2, total_batch_size=128)
        tr = make_trainer(cfg, ddp=fake_ddp(world_size=1, is_master=True))
        seen = []
        orig = type(tr.model).forward

        def spy(module, *args, **kwargs):
            seen.append(getattr(module, "require_backward_grad_sync", None))
            return orig(module, *args, **kwargs)

        tr.model.forward = spy.__get__(tr.model)
        tr.train_step()
        assert seen == [False, False, False, True], (
            f"with ddp given, require_backward_grad_sync must be False on the first grad_accum - 1 micro-steps and "
            f"True on the last (Module 14 relies on it); observed before each forward: {seen}."
        )


# ── Task 6 ────────────────────────────────────────────────────────────────────────────


class TestGradClipping:
    def test_grad_norm_is_the_global_norm(self, tmp_path):
        tr = make_trainer(make_cfg(tmp_path))  # grad_clip 0: measure, do not clip
        out = tr.train_step()
        assert "grad_norm" in out and type(out["grad_norm"]) is float, (
            f"train_step must report 'grad_norm' as a Python float; observed {out.get('grad_norm')!r}"
        )
        direct = global_grad_norm(tr.model)
        assert out["grad_norm"] == pytest.approx(direct, rel=1e-5), (
            f"grad_norm {out['grad_norm']:.6f} vs the L2 norm of all gradients together {direct:.6f}. "
            f""
        )
        assert out["grad_norm"] == pytest.approx(SC["single_step"]["grad_norm"][0], abs=1e-4)

    def test_clipping_scales_gradients_and_reports_preclip_norm(self, tmp_path):
        tr = make_trainer(scenario_cfg(tmp_path, "clip"))  # grad_clip 0.3, norms near 1
        outs = run_steps(tr, SC["clip"]["steps"])
        assert_close_list([o["grad_norm"] for o in outs], SC["clip"]["grad_norm"], 1e-4,
                          "grad_norm BEFORE clipping, 5 steps with grad_clip 0.3", 6)
        after = global_grad_norm(tr.model)
        assert after == pytest.approx(0.3, rel=1e-4), (
            f"after a step with grad_clip 0.3 and a pre-clip norm of {outs[-1]['grad_norm']:.4f}, the gradients "
            f"left in .grad should have norm 0.3; observed {after:.6f}."
        )

    def test_clipped_updates_match_upstream(self, tmp_path):
        tr = make_trainer(scenario_cfg(tmp_path, "clip"))
        outs = run_steps(tr, SC["clip"]["steps"])
        assert_close_list([o["loss"] for o in outs], SC["clip"]["loss"], LOSS_ATOL, "losses with grad_clip 0.3", 6)
        s, a = param_sums(tr.model)
        unclipped = SC["single_step"]["final_param_sum"]
        assert abs(s - SC["clip"]["final_param_sum"]) < SUM_ATOL, (
            f"parameter sum after 5 clipped steps {s:.5f}; build-nanogpt {SC['clip']['final_param_sum']:.5f} "
            f"(without clipping it would be {unclipped:.5f}). The optimizer must use the CLIPPED gradients. "
            f""
        )
        assert abs(a - SC["clip"]["final_param_abs_sum"]) < SUM_ATOL


# ── Task 7 ────────────────────────────────────────────────────────────────────────────


class TestEvaluate:
    def test_matches_upstream_and_repeats(self, tmp_path):
        tr = make_trainer(scenario_cfg(tmp_path, "eval"))
        v1 = tr.evaluate()
        assert type(v1) is float, f"evaluate must return a Python float; observed {type(v1).__name__}"
        assert v1 == pytest.approx(SC["eval"]["val_loss"], abs=LOSS_ATOL), (
            f"mean val loss over 5 batches: expected {SC['eval']['val_loss']:.6f} (build-nanogpt), observed {v1:.6f}. "
            f""
        )
        v2 = tr.evaluate()
        assert v2 == v1, (
            f"a second evaluate() gave {v2:.6f} instead of {v1:.6f}: every evaluation must use the same val batches. "
            f""
        )

    def test_dropout_off_and_mode_restored(self, tmp_path):
        tr = make_trainer(scenario_cfg(tmp_path, "eval", dropout=0.5))
        tr.model.train()
        v = tr.evaluate()
        assert v == pytest.approx(SC["eval"]["val_loss"], abs=LOSS_ATOL), (
            f"with dropout 0.5 in the model, evaluate gave {v:.6f}, the dropout-free value is "
            f"{SC['eval']['val_loss']:.6f}: dropout must be off during evaluation."
        )
        assert tr.model.training, "the model was in training mode before evaluate(); it must be again afterwards"
        tr.model.eval()
        tr.evaluate()
        assert not tr.model.training, "the model was in eval mode before evaluate(); it must stay in eval mode"

    def test_no_gradients_and_train_loader_untouched(self, tmp_path):
        tr = make_trainer(scenario_cfg(tmp_path, "eval"))
        flags = []
        h = tr.model.register_forward_hook(lambda m, i, o: flags.append(torch.is_grad_enabled()))
        before = dict(tr.train_loader.state_dict())
        tr.evaluate()
        h.remove()
        assert flags and not any(flags), (
            f"gradient recording was on during {sum(flags)} of {len(flags)} forward passes in evaluate. "
            f""
        )
        assert tr.train_loader.state_dict() == before, "evaluate must not take batches from the train loader"
        assert all(p.grad is None for p in tr.model.parameters()), "evaluate must not create gradients"


# ── Task 8 ────────────────────────────────────────────────────────────────────────────


class TestTrainLoop:
    def test_full_run_log_matches_upstream(self, tmp_path):
        cfg = scenario_cfg(tmp_path, "full", log_interval=2)
        tr = make_trainer(cfg)
        tr.train()
        assert tr.step == cfg.max_steps == 6, f"train() must stop with trainer.step == max_steps (6); observed {tr.step}"
        recs = read_log(cfg)
        assert [r.get("step") for r in recs] == list(range(6)), (
            f"{cfg.log_dir}/train.jsonl must hold one JSON object per step, steps 0..5; observed steps "
            f"{[r.get('step') for r in recs]}."
        )
        for k in ("loss", "lr", "grad_norm", "dt_ms", "tokens_per_sec"):
            assert all(k in r for r in recs), f"every log record needs the key {k!r}; first record: {recs[0]}"
        assert_close_list([r["loss"] for r in recs], SC["full"]["loss"], LOSS_ATOL,
                          "logged losses (warmup 2, cosine to 1e-4, grad_accum 2, clip 0.3)", 8)
        assert_close_list([r["lr"] for r in recs], SC["full"]["lr"], 1e-12, "logged learning rates", 8)
        vals = {str(r["step"]): r["val_loss"] for r in recs if "val_loss" in r}
        assert sorted(vals, key=int) == ["0", "3", "5"], (
            f"eval_interval 3, max_steps 6: val_loss must appear at steps 0, 3 and 5 (the last step) only; observed "
            f"at {sorted(vals, key=int)}."
        )
        assert_close_list([vals[k] for k in ("0", "3", "5")], [SC["full"]["val"][k] for k in ("0", "3", "5")],
                          LOSS_ATOL, "val_loss at steps 0, 3, 5 (evaluated BEFORE that step's update)", 8)

    def test_fresh_run_starts_a_new_log(self, tmp_path):
        cfg = make_cfg(tmp_path, max_steps=2)
        Path(cfg.log_dir).mkdir(parents=True)
        (Path(cfg.log_dir) / "train.jsonl").write_text('{"step": 99, "loss": 0}\n')
        make_trainer(cfg).train()
        steps = [r["step"] for r in read_log(cfg)]
        assert steps == [0, 1], f"a fresh run must start train.jsonl empty; observed steps {steps}."

    def test_only_master_writes(self, tmp_path):
        cfg = make_cfg(tmp_path, max_steps=2, ckpt_interval=1, B=2, total_batch_size=64)
        tr = make_trainer(cfg, ddp=fake_ddp(world_size=2, is_master=False))
        tr.train()
        assert tr.step == 2
        written = [p for p in tmp_path.rglob("*") if p.is_file() and "data" not in p.parts]
        assert not written, (
            f"a non-master process (is_master False) must not write logs or checkpoints; found {written}. "
            f""
        )


# ── Task 9 ────────────────────────────────────────────────────────────────────────────


class TestCheckpointResume:
    def test_rng_round_trip(self):
        capture, restore = m11("checkpoint", "capture_rng_state"), m11("checkpoint", "restore_rng_state")
        import random

        s = capture()
        assert set(s) == {"torch", "cuda", "numpy", "python"}, f"capture_rng_state keys: {sorted(s)}"
        a = (torch.rand(3), np.random.rand(3), random.random())
        restore(s)
        b = (torch.rand(3), np.random.rand(3), random.random())
        assert torch.equal(a[0], b[0]) and np.array_equal(a[1], b[1]) and a[2] == b[2], (
            f"after restore_rng_state the torch / numpy / python generators must repeat their draws."
        )

    def test_save_and_load(self, tmp_path):
        save, load = m11("checkpoint", "save_checkpoint"), m11("checkpoint", "load_checkpoint")
        capture = m11("checkpoint", "capture_rng_state")
        cfg = make_cfg(tmp_path)
        tr = make_trainer(cfg)
        run_steps(tr, 2)
        path = tmp_path / "sub" / "c.pt"
        save(path, tr.model, tr.optimizer, 2, {"train": tr.train_loader.state_dict()}, cfg, capture(),
             extra={"val_loss": 4.25, "note": "x"})
        raw = torch.load(path, weights_only=False)
        need = {"model", "optimizer", "step", "config", "loader_state", "rng", "val_loss", "meta"}
        assert need <= set(raw), f"checkpoint keys missing: {sorted(need - set(raw))}."
        assert raw["step"] == 2 and raw["val_loss"] == 4.25 and raw["note"] == "x", "step / extra keys not stored"
        assert isinstance(raw["config"], dict) and raw["config"]["model"]["n_layer"] == 2, (
            "'config' must be dataclasses.asdict(cfg): plain nested dicts"
        )
        assert raw["loader_state"] == {"train": {"shard_index": 0, "position": 128}}
        assert raw["meta"]["torch_version"] == torch.__version__ and len(raw["optimizer"]["state"]) > 0

        fresh = make_trainer(cfg, fill=False)
        d = load(path, fresh.model, fresh.optimizer)
        for (n, p), q in zip(tr.model.named_parameters(), fresh.model.parameters()):
            assert torch.equal(p, q), f"load_checkpoint did not restore parameter {n}"
        so, sf = tr.optimizer.state_dict()["state"], fresh.optimizer.state_dict()["state"]
        assert so.keys() == sf.keys() and all(torch.equal(so[k]["exp_avg"], sf[k]["exp_avg"]) for k in so), (
            f"load_checkpoint did not restore the optimizer's moments."
        )
        assert "model" not in d and "optimizer" not in d and d["step"] == 2, (
            f"load_checkpoint returns the saved dict minus what it loaded; observed keys {sorted(d)}"
        )

    def test_train_writes_checkpoints(self, tmp_path):
        cfg = make_cfg(tmp_path, max_steps=4, ckpt_interval=2, eval_interval=2, eval_batches=2)
        make_trainer(cfg).train()
        out = Path(cfg.out_dir)
        names = sorted(p.name for p in out.glob("*.pt"))
        assert names == ["ckpt_000002.pt", "ckpt_000004.pt", "latest.pt"], (
            f"max_steps 4, ckpt_interval 2: expected ckpt_000002.pt, ckpt_000004.pt and latest.pt in out_dir; "
            f"observed {names}."
        )
        c2 = torch.load(out / "ckpt_000002.pt", weights_only=False)
        assert c2["step"] == 2 and c2["loader_state"] == {"train": {"shard_index": 0, "position": 128}}, (
            f"the checkpoint after 2 steps must say step 2 and the train loader position after 2 batches (128); "
            f"observed step {c2['step']}, loader_state {c2['loader_state']}"
        )
        assert c2["val_loss"] is not None, "the checkpoint should carry the latest val loss (evaluated at step 0)"
        latest = torch.load(out / "latest.pt", weights_only=False)
        assert latest["step"] == 4, "latest.pt must be a copy of the newest checkpoint"

    def test_resume_reproduces_the_uninterrupted_run(self, tmp_path):
        data = make_data(tmp_path / "data")
        kw = dict(data=data, dropout=0.1, max_steps=10, warmup_steps=3, min_lr=1e-4, grad_clip=1.0,
                  B=2, total_batch_size=64, eval_interval=5, eval_batches=2, ckpt_interval=5)
        cfg_a = make_cfg(tmp_path / "a", **kw)
        make_trainer(cfg_a).train()
        full = read_log(cfg_a)

        ck5 = Path(cfg_a.out_dir) / "ckpt_000005.pt"
        present = sorted(p.name for p in Path(cfg_a.out_dir).glob("*")) if Path(cfg_a.out_dir).exists() else "no folder"
        assert ck5.exists(), (
            f"max_steps 10, ckpt_interval 5: the uninterrupted run must write {ck5.name} (the state after steps "
            f"0-4) in out_dir; out_dir holds {present}."
        )
        cfg_b = make_cfg(tmp_path / "b", **kw)
        tb = make_trainer(cfg_b, fill=False)  # different starting weights: everything must come from the file
        torch.manual_seed(12345)                 # and a different RNG state
        tb.train(resume_from=ck5)
        resumed = read_log(cfg_b)
        assert [r["step"] for r in resumed] == [5, 6, 7, 8, 9], (
            f"resuming from the checkpoint after 5 steps must run steps 5..9; logged {[r['step'] for r in resumed]}"
        )
        diffs = [abs(r["loss"] - f["loss"]) for r, f in zip(resumed, full[5:])]
        assert max(diffs) <= 1e-6, (
            f"resumed losses {[round(r['loss'], 7) for r in resumed]}\n  uninterrupted   {[round(f['loss'], 7) for f in full[5:]]}\n"
            f"  (dropout 0.1, grad_accum 2). A difference means something was not restored: weights, AdamW moments, "
            f"the step (lr schedule), the loader position, or the random generators."
        )
        vr = {r["step"]: r["val_loss"] for r in resumed if "val_loss" in r}
        vf = {f["step"]: f["val_loss"] for f in full[5:] if "val_loss" in f}
        assert vr.keys() == vf.keys() == {5, 9} and all(abs(vr[k] - vf[k]) <= 1e-6 for k in vr), (
            f"val_loss of the resumed run {vr} vs uninterrupted {vf} (eval_interval 5: steps 5 and 9)"
        )
        pa = dict(make_trainer_params_after(cfg_a))
        for n, p in tb.model.named_parameters():
            assert torch.allclose(p, pa[n], atol=1e-6), f"final parameter {n} differs between resumed and full run"


def make_trainer_params_after(cfg):
    """Parameters at the end of the uninterrupted run, read back from its final checkpoint."""
    raw = torch.load(Path(cfg.out_dir) / "ckpt_000010.pt", weights_only=False)
    return {k: v for k, v in raw["model"].items()}.items()
