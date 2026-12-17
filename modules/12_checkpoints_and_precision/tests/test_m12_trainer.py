"""Module 12 tests for the Module 12 additions to mygpt/train/loop.py (Tasks 3 and 4).

Where the expected values come from (details in tests/fixtures/PROVENANCE.md):
1. The float32 path is checked against Module 11's build-nanogpt goldens
   (modules/11_training_loop/tests/fixtures/m11_upstream_goldens.json, read here, not
   copied), with the same weights, data and tolerances as Module 11: adding precision and
   compile switches must not change a float32 run.
2. bfloat16 autocast on CPU: the gap to float32 on this model was measured privately with
   the course reference (largest per-step loss gap 1.4e-4 over 5 steps, val gap 2.1e-5;
   build-nanogpt places autocast the same way, train_gpt2.py L492). The tolerance 2e-3 has a
   14x margin. Casting the loss itself to bfloat16 errs by up to half of bf16's spacing
   2**-5 near a loss of 4.17, i.e. 0.016 (8x the tolerance); the largest per-run cast-loss
   gap observed was 1.4e-2, the smallest single-step one 5.2e-3 (2.6x the tolerance).
   Whether the Trainer sets the matmul precision is checked on CPU through a recorder and
   the global setting (it must stay "highest" on CPU).
3. Autocast placement is observed directly: PyTorch's autocast state
   (torch.is_autocast_enabled) read inside forward hooks and backward hooks.
4. torch.compile is replaced by a stand-in that behaves like the real wrapper where it
   matters here (it holds the model as the submodule `_orig_mod`, so its state_dict keys
   start with "_orig_mod.", and it forwards calls and attribute lookups). One `slow` test
   uses the real torch.compile on CPU (10-30 s on an M1). `gpu` tests run only on a
   CUDA machine and are UNVERIFIED until then.

Learner names are fetched inside the tests. A missing Module 09, 10 or 11 piece fails with
a "Module NN is a prerequisite" message.
"""

from __future__ import annotations

import importlib
import json
import math
import struct
from pathlib import Path

import numpy as np
import pytest
import torch

from mygpt_support.testing import learner_attr

M11_GOLD = Path(__file__).resolve().parents[2] / "11_training_loop" / "tests" / "fixtures" / "m11_upstream_goldens.json"
GOLD = json.loads(M11_GOLD.read_text())
SC = GOLD["scenarios"]
MODEL = GOLD["model"]  # block_size 16, vocab_size 64, n_layer 2, n_head 2, n_embd 32

LOSS_ATOL = 2e-5   # float32, as in Module 11
SUM_ATOL = 2e-3    # parameter sums, as in Module 11
GAP_TOL = 2e-3     # bfloat16 autocast vs float32 (measured 1.4e-4)
GAP_MIN = 1e-6     # ...but not identical: proof that autocast was active


# ── fetching learner code ─────────────────────────────────────────────────────────────

_PREREQ = {
    "M09": ("09_gpt2_model", "mygpt/model/gpt.py"),
    "M10": ("10_data_pipeline", "mygpt/data/loader.py"),
    "M11": ("11_training_loop", "mygpt/train/config.py"),
}


def _require(module_path, name, tag):
    try:
        return learner_attr(module_path, name, tag)
    except (NotImplementedError, ImportError):
        d, f = _PREREQ[tag]
        raise NotImplementedError(
            f"M12: Module {tag[1:]} is a prerequisite: {f} must define {name}. Finish it first "
            f"(uv run pytest modules/{d} -q)."
        ) from None


def GPT():
    return _require("mygpt.model.gpt", "GPT", "M09")


def GPTConfig():
    return _require("mygpt.model.gpt", "GPTConfig", "M09")


def Loader():
    return _require("mygpt.data.loader", "DataLoaderLite", "M10")


def TrainConfig():
    GPTConfig()
    return _require("mygpt.train.config", "TrainConfig", "M11")


def Trainer():
    TrainConfig()
    importlib.import_module("mygpt.train.loop")
    return learner_attr("mygpt.train.loop", "Trainer", "M11/M12")


# ── data, weights and configs (identical to Module 11's tests) ───────────────────────────


def bin_bytes(tokens):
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


def make_cfg(tmp_path, data=None, **kw):
    args = dict(BASE)
    args.update(kw)
    model = GPTConfig()(**MODEL, dropout=0.0, bias=True)
    data = data or make_data(tmp_path / "data")
    return TrainConfig()(model=model, data_dir=str(data), out_dir=str(tmp_path / "ckpt"),
                         log_dir=str(tmp_path / "logs"), **args)


def scenario_cfg(tmp_path, name, **extra):
    c = dict(SC[name]["cfg"])
    c.pop("dropout", None)
    c.update(extra)
    return make_cfg(tmp_path, **c)


def build(cfg, fill=True):
    torch.manual_seed(0)
    model = GPT()(cfg.model)
    if fill:
        fill_weights(model)
    tl = Loader()(cfg.data_dir, "train", B=cfg.B, T=cfg.T)
    vl = Loader()(cfg.data_dir, "val", B=cfg.B, T=cfg.T)
    return model, tl, vl


def make_trainer(cfg, fill=True):
    model, tl, vl = build(cfg, fill)
    return Trainer()(cfg, model, tl, vl)


def param_sums(model):
    ps = list(model.parameters())
    return float(sum(p.detach().double().sum() for p in ps)), float(sum(p.detach().double().abs().sum() for p in ps))


def raw_of(tr):
    assert hasattr(tr, "raw_model"), (
        f"Module 12 adds the attribute raw_model (the plain model after .to(device)); the Trainer has none. "
        f"See the 'Module 12 additions' in mygpt/train/loop.py."
    )
    return tr.raw_model


class Recorder:
    """Forward hooks on the whole model and on lm_head; a backward hook on lm_head."""

    def __init__(self, model):
        self.fwd, self.logits, self.bwd = [], [], []
        self.h = [
            model.register_forward_hook(lambda m, i, o: self.fwd.append(torch.is_autocast_enabled("cpu"))),
            model.lm_head.register_forward_hook(lambda m, i, o: self.logits.append(o.dtype)),
            model.lm_head.register_full_backward_hook(lambda m, gi, go: self.bwd.append(torch.is_autocast_enabled("cpu"))),
        ]

    def remove(self):
        for h in self.h:
            h.remove()


def assert_close_list(got, expected, atol, what, task):
    bad = [(i, g, e) for i, (g, e) in enumerate(zip(got, expected)) if abs(g - e) > atol]
    assert len(got) == len(expected) and not bad, (
        f"{what}: expected {[round(e, 7) for e in expected]}\n  observed {[round(g, 7) for g in got]}\n"
        f"  first mismatches (index, observed, expected): {bad[:3]}, tolerance {atol}."
    )


# ── Task 3 ────────────────────────────────────────────────────────────────────────────


class TestTrainerAutocast:
    def test_float32_path_unchanged(self, tmp_path):
        tr = make_trainer(scenario_cfg(tmp_path, "single_step", dtype="float32"))
        rec = Recorder(raw_of(tr))
        outs = [tr.train_step() for _ in range(SC["single_step"]["steps"])]
        rec.remove()
        assert rec.fwd and not any(rec.fwd), (
            f'with cfg.dtype "float32", autocast must stay off; it was on in {sum(rec.fwd)} of {len(rec.fwd)} forward '
            f"passes."
        )
        assert_close_list([o["loss"] for o in outs], SC["single_step"]["loss"], LOSS_ATOL,
                          "float32 losses vs Module 11's build-nanogpt goldens (must be unchanged)", 3)
        s, a = param_sums(tr.raw_model)
        assert abs(s - SC["single_step"]["final_param_sum"]) < SUM_ATOL and abs(a - SC["single_step"]["final_param_abs_sum"]) < SUM_ATOL, (
            f"float32: parameter sums after 5 steps {s:.5f} / {a:.5f}, Module 11 goldens "
            f"{SC['single_step']['final_param_sum']:.5f} / {SC['single_step']['final_param_abs_sum']:.5f}"
        )

    def test_bfloat16_loss_finite_and_close(self, tmp_path):
        data = make_data(tmp_path / "data")
        n = SC["single_step"]["steps"]
        ref = make_trainer(scenario_cfg(tmp_path, "single_step", data=data, dtype="float32"))
        l32 = [ref.train_step()["loss"] for _ in range(n)]
        tr = make_trainer(scenario_cfg(tmp_path, "single_step", data=data, dtype="bfloat16"))
        rec = Recorder(raw_of(tr))
        l16 = [tr.train_step()["loss"] for _ in range(n)]
        rec.remove()
        assert all(math.isfinite(v) for v in l16), f"bfloat16 losses must be finite; observed {l16}"
        gaps = [abs(a - b) for a, b in zip(l16, l32)]
        assert rec.logits and all(d == torch.bfloat16 for d in rec.logits), (
            f'with cfg.dtype "bfloat16" the logits (lm_head output) must be bfloat16 during train_step, i.e. the '
            f"forward pass must run under autocast on the trainer's device type; observed {sorted(set(map(str, rec.logits)))}. "
            f""
        )
        quantized = [float(torch.tensor(v).to(torch.bfloat16)) == v for v in l16]
        assert not all(quantized), (
            f"every reported bfloat16-run loss {l16} is exactly a bfloat16 number: the loss was cast to bfloat16 "
            f"(in a float32 run too, if both runs agree). Keep the loss as autocast returns it (float32). "
            f""
        )
        assert max(gaps) <= GAP_TOL, (
            f"bfloat16 losses {[round(v, 6) for v in l16]}\n  float32 losses  {[round(v, 6) for v in l32]}\n"
            f"  largest gap {max(gaps):.2e} > {GAP_TOL} (reference: 1.4e-4). A gap of about 0.005-0.016 (up to half "
            f"of bf16's spacing 1/32 near 4.17) means the loss itself was rounded to bfloat16."
        )
        assert max(gaps) >= GAP_MIN, (
            f"bfloat16 and float32 losses are identical to {max(gaps):.1e}, although the logits were bfloat16: does "
            f"the float32 run (cfg.dtype \"float32\") also run under autocast, or is the reported loss computed outside "
            f"the autocast forward?"
        )

    def test_autocast_wraps_forward_not_backward(self, tmp_path):
        tr = make_trainer(make_cfg(tmp_path, dtype="bfloat16", B=2, total_batch_size=64))  # grad_accum 2
        rec = Recorder(raw_of(tr))
        tr.train_step()
        rec.remove()
        assert rec.fwd == [True, True], (
            f"grad_accum 2: both forward passes must run with CPU autocast on; observed autocast state per forward "
            f"{rec.fwd}."
        )
        assert rec.bwd and not any(rec.bwd), (
            f"the backward pass must run OUTSIDE autocast (only the forward pass and loss go inside the with block); "
            f"autocast was on during {sum(rec.bwd)} of {len(rec.bwd)} backward calls."
        )

    def test_evaluate_uses_the_same_precision(self, tmp_path):
        data = make_data(tmp_path / "data")
        v32 = make_trainer(scenario_cfg(tmp_path, "eval", data=data, dtype="float32")).evaluate()
        assert v32 == pytest.approx(SC["eval"]["val_loss"], abs=LOSS_ATOL), (
            f"float32 evaluate {v32:.6f} vs Module 11 golden {SC['eval']['val_loss']:.6f}: must be unchanged"
        )
        tr = make_trainer(scenario_cfg(tmp_path, "eval", data=data, dtype="bfloat16"))
        rec = Recorder(raw_of(tr))
        v16 = tr.evaluate()
        rec.remove()
        assert rec.fwd and all(rec.fwd), (
            f'with cfg.dtype "bfloat16", evaluate\'s forward passes must run under autocast too (train and val losses '
            f"in the same precision); autocast was on in {sum(rec.fwd)} of {len(rec.fwd)}."
        )
        assert type(v16) is float and abs(v16 - v32) <= GAP_TOL and v16 != v32, (
            f"bfloat16 val loss {v16!r} vs float32 {v32!r}: expected close (<= {GAP_TOL}) but not identical"
        )

    def test_weights_and_grads_stay_float32(self, tmp_path):
        tr = make_trainer(make_cfg(tmp_path, dtype="bfloat16"))
        tr.train_step()
        model = raw_of(tr)
        bad = [(n, p.dtype, None if p.grad is None else p.grad.dtype) for n, p in model.named_parameters()
               if p.dtype != torch.float32 or p.grad is None or p.grad.dtype != torch.float32]
        assert not bad, (
            f"mixed precision keeps float32 'master' weights and gradients; autocast only lowers the precision of "
            f"activations. Offending (name, param dtype, grad dtype): {bad[:3]}. Do not call model.to(torch.bfloat16). "
            f""
        )
        st = tr.optimizer.state_dict()["state"]
        assert all(v["exp_avg"].dtype == torch.float32 for v in st.values()), "AdamW's moments must stay float32"

    @pytest.mark.parametrize("bad", ["float16", "bf16", "fp32"], ids=["float16", "bf16", "fp32"])
    def test_dtype_is_checked(self, tmp_path, bad):
        cfg = make_cfg(tmp_path, dtype=bad)
        try:
            make_trainer(cfg)
        except ValueError:
            return
        pytest.fail(
            f'Trainer(...) with cfg.dtype = {bad!r} must raise ValueError (only "float32" and "bfloat16" are allowed), '
            f"as the first thing __init__ does; it was constructed without an error."
        )

    def test_matmul_precision_is_configured(self, tmp_path, monkeypatch):
        precision = importlib.import_module("mygpt.train.precision")
        start = torch.get_float32_matmul_precision()
        try:
            torch.set_float32_matmul_precision("highest")
            make_trainer(make_cfg(tmp_path / "a"))
            now = torch.get_float32_matmul_precision()
            assert now == "highest", (
                f'a CPU Trainer must leave the float32 matmul precision at "highest" (CPU runs stay identical to '
                f"Module 11); after Trainer(...) it is {now!r}. Set it through precision.configure_matmul_precision"
                f'(self.device), which changes it only on CUDA, not with torch.set_float32_matmul_precision("high") '
                f"directly."
            )
            calls = []

            def recorder(device):
                calls.append(device)
                return torch.get_float32_matmul_precision()

            monkeypatch.setattr(precision, "configure_matmul_precision", recorder, raising=False)
            make_trainer(make_cfg(tmp_path / "b"))
            assert calls == ["cpu"], (
                f"Trainer.__init__ must call precision.configure_matmul_precision(self.device) exactly once, through "
                f"the module (the test replaces it with a recorder); observed calls with {calls}. "
                f""
            )
        finally:
            torch.set_float32_matmul_precision(start)


# ── Task 4 ────────────────────────────────────────────────────────────────────────────


class FakeCompiled(torch.nn.Module):
    """Stand-in for torch.compile's result: holds the model as `_orig_mod` (so state_dict keys gain the
    prefix "_orig_mod."), forwards calls and attribute lookups, counts forward calls."""

    def __init__(self, mod):
        super().__init__()
        self._orig_mod = mod
        self.calls = 0

    def forward(self, *args, **kwargs):
        self.calls += 1
        return self._orig_mod(*args, **kwargs)

    def __getattr__(self, name):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self._modules["_orig_mod"], name)


@pytest.fixture
def fake_compile(monkeypatch):
    seen = []

    def compile_(model, *args, **kwargs):
        w = FakeCompiled(model)
        seen.append((model, w))
        return w

    monkeypatch.setattr(torch, "compile", compile_)
    return seen


class TestTrainerCompile:
    def test_no_compile_by_default(self, tmp_path, fake_compile):
        cfg = make_cfg(tmp_path)
        model, tl, vl = build(cfg)
        tr = Trainer()(cfg, model, tl, vl)
        assert not fake_compile, f"cfg.compile is False, but torch.compile was called."
        assert raw_of(tr) is model and tr.model is model, (
            f"without compile, trainer.raw_model and trainer.model must both be the model you were given (the same "
            f"object); observed raw_model is model: {tr.raw_model is model}, model is model: {tr.model is model}. "
            f""
        )

    def test_compile_wraps_the_raw_model(self, tmp_path, fake_compile):
        cfg = make_cfg(tmp_path, compile=True, B=2, total_batch_size=64)  # grad_accum 2
        model, tl, vl = build(cfg)
        tr = Trainer()(cfg, model, tl, vl)
        assert len(fake_compile) == 1 and fake_compile[0][0] is model, (
            f"with cfg.compile True, torch.compile must be called once, with the plain model; observed "
            f"{len(fake_compile)} call(s){'' if not fake_compile else ' with a ' + type(fake_compile[0][0]).__name__}. "
            f""
        )
        wrapper = fake_compile[0][1]
        assert tr.model is wrapper and raw_of(tr) is model, (
            f"trainer.model must be what torch.compile returned and trainer.raw_model the plain model; observed "
            f"model: {type(tr.model).__name__}, raw_model: {type(tr.raw_model).__name__}."
        )
        tr.train_step()
        assert wrapper.calls == 2, (
            f"train_step's forward passes must go through trainer.model (the compiled model): expected 2 calls "
            f"(grad_accum 2), observed {wrapper.calls}."
        )
        tr.evaluate()
        assert wrapper.calls == 2 + cfg.eval_batches, (
            f"evaluate's {cfg.eval_batches} forward passes must also go through trainer.model; calls went from 2 to "
            f"{wrapper.calls}"
        )

    def test_optimizer_holds_the_raw_parameters(self, tmp_path, fake_compile):
        cfg = make_cfg(tmp_path, compile=True)
        model, tl, vl = build(cfg)
        tr = Trainer()(cfg, model, tl, vl)
        in_opt = [p for g in tr.optimizer.param_groups for p in g["params"]]
        assert len(tr.optimizer.param_groups) == 2 and {id(p) for p in in_opt} == {id(p) for p in model.parameters()}, (
            f"the optimizer must be raw_model.configure_optimizers(...): 2 groups holding exactly the model's "
            f"parameters; observed {len(tr.optimizer.param_groups)} groups, {len(in_opt)} tensors."
        )

    def test_checkpoint_keys_are_the_raw_names(self, tmp_path, fake_compile):
        data = make_data(tmp_path / "data")
        kw = dict(data=data, compile=True, max_steps=4, ckpt_interval=2, warmup_steps=1, min_lr=1e-4, grad_clip=1.0)
        cfg_a = make_cfg(tmp_path / "a", **kw)
        model, tl, vl = build(cfg_a)
        names = list(model.state_dict())
        Trainer()(cfg_a, model, tl, vl).train()
        raw = torch.load(Path(cfg_a.out_dir) / "ckpt_000002.pt", weights_only=False)
        keys = list(raw["model"])
        prefixed = [k for k in keys if k.startswith("_orig_mod.")]
        assert not prefixed and keys == names, (
            f"the checkpoint's model keys must be the plain model's names (save raw_model, not the compiled model); "
            f"observed {len(prefixed)} keys starting with '_orig_mod.', e.g. {prefixed[:2]}. Module 16 and 17 load these "
            f"files into a plain GPT."
        )
        full = [json.loads(l) for l in (Path(cfg_a.log_dir) / "train.jsonl").read_text().splitlines()]
        cfg_b = make_cfg(tmp_path / "b", **kw)
        tb = make_trainer(cfg_b, fill=False)
        tb.train(resume_from=Path(cfg_a.out_dir) / "ckpt_000002.pt")
        resumed = [json.loads(l) for l in (Path(cfg_b.log_dir) / "train.jsonl").read_text().splitlines()]
        assert [r["step"] for r in resumed] == [2, 3] and all(
            abs(r["loss"] - f["loss"]) <= 1e-6 for r, f in zip(resumed, full[2:])), (
            f"resuming a compiled trainer from ckpt_000002.pt must reproduce steps 2-3 (load into raw_model); resumed "
            f"{[(r['step'], round(r['loss'], 6)) for r in resumed]}, uninterrupted "
            f"{[(f['step'], round(f['loss'], 6)) for f in full[2:]]}."
        )


@pytest.mark.slow
class TestRealCompileCPU:
    def test_real_compile_matches_eager(self, tmp_path):
        """Real torch.compile on CPU: 2-30 s for the first step (compilation), then faster."""
        data = make_data(tmp_path / "data")
        eager = make_trainer(make_cfg(tmp_path / "e", data=data))
        le = [eager.train_step()["loss"] for _ in range(3)]
        comp = make_trainer(make_cfg(tmp_path / "c", data=data, compile=True, max_steps=3, ckpt_interval=3))
        comp.train()
        lc = [json.loads(l)["loss"] for l in (Path(comp.cfg.log_dir) / "train.jsonl").read_text().splitlines()]
        assert_close_list(lc, le, 1e-5, "real torch.compile vs eager losses", 4)
        keys = list(torch.load(Path(comp.cfg.out_dir) / "ckpt_000003.pt", weights_only=False)["model"])
        assert not any(k.startswith("_orig_mod.") for k in keys), "checkpoint keys gained the _orig_mod. prefix"


# ── GPU (run these on any CUDA machine; skipped without CUDA; UNVERIFIED) ─────────

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")


@pytest.mark.gpu
@cuda
class TestGPU:
    def test_cuda_bf16_step(self, tmp_path):
        start = torch.get_float32_matmul_precision()
        try:
            tr = make_trainer(scenario_cfg(tmp_path, "single_step", dtype="bfloat16", device="cuda"))
            assert torch.get_float32_matmul_precision() == "high", "a CUDA trainer must set matmul precision 'high'"
            rec = []
            h = tr.raw_model.lm_head.register_forward_hook(lambda m, i, o: rec.append(o.dtype))
            l16 = [tr.train_step()["loss"] for _ in range(SC["single_step"]["steps"])]
            h.remove()
            assert rec and all(d == torch.bfloat16 for d in rec), f"CUDA logits dtypes {set(rec)}"
            assert all(math.isfinite(v) for v in l16)
            assert_close_list(l16, SC["single_step"]["loss"], GAP_TOL, "CUDA bf16 losses vs CPU float32 goldens", 3)
        finally:
            torch.set_float32_matmul_precision(start)

    def test_cuda_compile(self, tmp_path):
        start = torch.get_float32_matmul_precision()
        try:
            data = make_data(tmp_path / "data")
            kw = dict(data=data, dtype="bfloat16", device="cuda", max_steps=3, ckpt_interval=3)
            eager = make_trainer(make_cfg(tmp_path / "e", **kw))
            le = [eager.train_step()["loss"] for _ in range(3)]
            comp = make_trainer(make_cfg(tmp_path / "c", compile=True, **kw))
            comp.train()
            lc = [json.loads(l)["loss"] for l in (Path(comp.cfg.log_dir) / "train.jsonl").read_text().splitlines()]
            assert_close_list(lc, le, GAP_TOL, "CUDA compiled vs eager bf16 losses", 4)
            keys = list(torch.load(Path(comp.cfg.out_dir) / "ckpt_000003.pt", weights_only=False)["model"])
            assert not any(k.startswith("_orig_mod.") for k in keys)
        finally:
            torch.set_float32_matmul_precision(start)
