"""Loading the released FMLM+ checkpoints through the upstream code (third_party/posterior-refinement).

The upstream code is used unchanged. Two things are added from outside:
- ``exact_attention()`` swaps flash-attention's packed kernel for an explicit FP32 attention with the model's logit
  softcap of 50. Some flash-attention builds (e.g. the ROCm Triton build) silently ignore ``softcap``; all paper results
  were produced with this reference attention.
- The released checkpoints pickle a legacy tokenizer class; it is aliased while unpickling.

Note for library use: loading puts the upstream directory first on ``sys.path`` (its top-level modules ``algo``,
``dataloader``, ``models``, ``utils``, ``metrics`` then shadow any of the same name) and registers the OmegaConf
resolvers the upstream configs use, including one that calls Python ``eval``.
"""
from __future__ import annotations

import contextlib
import math
import os
import sys
import types
from pathlib import Path
from unittest import mock

import torch

UPSTREAM = Path(__file__).resolve().parents[1] / "third_party" / "posterior-refinement"

_COMMON = ["mode=sample_eval", "algo=fmlm_plus", "sampling.method=refinement", "sampling.refinement_threshold=0.999",
           "sampling.refinement_top_k=uniform_budget", "sampling.refinement_fresh_noise=True", "trainer.precision=bf16",
           "eval.disable_ema=False", "eval.compute_generative_perplexity=False", "eval.generate_samples=False"]

TASKS = {
    "owt": dict(overrides=["data=openwebtext-split", "model=small", "model.length=1024"], length=1024, vocab=50258),
    "tinygsm": dict(overrides=["data=tinygsm", "model=small", "model.length=512"], length=512, vocab=49153),
    "tinystories": dict(overrides=["data=tinystories", "model=mini", "model.length=128"], length=128, vocab=50258),
    "sudoku": dict(overrides=["data=sudoku", "data.difficulty=hard", "model=mini", "model.length=180"], length=180, vocab=12),
}


def _upstream_on_path(upstream: Path = UPSTREAM):
    if str(upstream) not in sys.path:
        sys.path.insert(0, str(upstream))


def compose_config(task: str, extra_overrides=(), upstream: Path = UPSTREAM):
    """The upstream Hydra config for ``task`` with the FMLM+ refinement sampler and the EMA weights."""
    import hydra
    from omegaconf import OmegaConf

    _upstream_on_path(upstream)
    for name, fn in [("cwd", os.getcwd), ("device_count", torch.cuda.device_count), ("eval", eval),
                     ("div_up", lambda x, y: (x + y - 1) // y)]:
        if not OmegaConf.has_resolver(name):
            OmegaConf.register_new_resolver(name, fn)
    with hydra.initialize_config_dir(config_dir=str(upstream / "configs"), version_base=None):
        return hydra.compose(config_name="config", overrides=_COMMON + TASKS[task]["overrides"] + list(extra_overrides))


def load_model(task: str, checkpoint, device="cuda", tokenizer_path=None, upstream: Path = UPSTREAM):
    """Load a released FMLM+ checkpoint with its EMA weights. Returns ``(model, tokenizer)``.

    ``tokenizer_path`` overrides ``data.tokenizer_name_or_path`` (e.g. a local copy of the TinyGSM tokenizer).
    """
    cfg = compose_config(task, upstream=upstream)
    if tokenizer_path is not None:
        cfg.data.tokenizer_name_or_path = str(tokenizer_path)
    import algo
    import dataloader
    from transformers import GPT2TokenizerFast

    tokenizer = dataloader.get_tokenizer(cfg)
    model = algo.FMLMPlus(cfg, tokenizer)
    legacy = types.ModuleType("transformers.models.gpt2.tokenization_gpt2_fast")
    legacy.GPT2TokenizerFast = GPT2TokenizerFast
    with mock.patch.dict(sys.modules, {legacy.__name__: legacy}):
        saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    assert saved.get("ema") and saved["ema"]["shadow_params"], "the checkpoint's EMA weights are required"
    model._pending_ema_state = saved["ema"]
    result = model.load_state_dict(saved["state_dict"], strict=False)
    assert not result.missing_keys and not result.unexpected_keys, str(result)
    model._eval_mode()                                   # copies the EMA weights into the model
    params, ema = list(model._get_parameters()), saved["ema"]["shadow_params"]
    assert len(params) == len(ema) and all(torch.equal(p.cpu(), q.cpu()) for p, q in zip(params, ema)), "EMA loaded"
    assert model.num_tokens == TASKS[task]["length"] and model.vocab_size == TASKS[task]["vocab"]
    del saved, ema
    model.requires_grad_(False)
    return model.eval().to(device), tokenizer


def reference_attention(qkv, dropout_p=0.0, softmax_scale=None, causal=False, window_size=(-1, -1), softcap=0.0,
                        alibi_slopes=None, deterministic=False, return_attn_probs=False):
    """Bidirectional attention in FP32 with an explicit tanh logit softcap (drop-in for flash_attn_qkvpacked_func)."""
    assert qkv.ndim == 5 and qkv.shape[2] == 3
    assert dropout_p == 0 and not causal and tuple(window_size) == (-1, -1) and alibi_slopes is None
    assert not return_attn_probs and softcap >= 0
    with torch.amp.autocast(device_type=qkv.device.type, enabled=False):
        q, k, v = [x.transpose(1, 2).float() for x in qkv.unbind(2)]
        scale = softmax_scale if softmax_scale is not None else 1 / math.sqrt(q.shape[-1])
        logits = (q @ k.transpose(-1, -2)) * scale
        if softcap > 0:
            logits = softcap * torch.tanh(logits / softcap)
        out = logits.softmax(-1) @ v
    return out.transpose(1, 2).to(qkv.dtype)


def forward(model, x: torch.Tensor, sigma: torch.Tensor, sigma_prime: torch.Tensor, read: torch.Tensor | None = None):
    """``model.forward(x, sigma, sigma_prime)``, optionally trimmed (TRIM).

    With ``read`` (a (B, L) bool mask of noised positions whose output is needed), clean positions (sigma == 1, one-hot
    inputs) get their embedding by table lookup instead of the soft-embedding product, and the output head runs only at
    ``read``; every other position's log-probabilities are uniform and must not be used. The transformer itself still
    runs on the whole canvas. This saves the two vocabulary-sized products, which dominate the cost of a 1,024-token
    forward with V = 50,258.
    """
    if read is None:
        return model.forward(x, sigma, sigma_prime)
    clean = sigma == 1
    assert not bool((clean & read).any()), "read positions must be noised"
    tok = x.argmax(-1)
    bb = model.backbone
    emb_layer, head_layer = bb.vocab_embed, bb.output_layer
    emb0, head0, E = emb_layer.forward, head_layer.forward, emb_layer.embedding

    def emb(xx):
        out = torch.empty((*xx.shape[:2], E.shape[1]), dtype=xx.dtype, device=xx.device)
        out[clean] = E[tok[clean]].float().to(xx.dtype)        # = the one-hot product, exactly
        noised = ~clean
        if bool(noised.any()):
            out[noised] = emb0(xx[noised].unsqueeze(0)).squeeze(0)
        return out

    def head(h, c=None):
        y = head0(h[read].unsqueeze(0), c=c[read].unsqueeze(0)).squeeze(0)
        out = torch.zeros((*h.shape[:2], y.shape[-1]), dtype=y.dtype, device=y.device)
        out[read] = y
        return out

    with mock.patch.object(emb_layer, "forward", emb), mock.patch.object(head_layer, "forward", head):
        return model.forward(x, sigma, sigma_prime)


@contextlib.contextmanager
def exact_attention():
    """Run the upstream DiT with ``reference_attention`` (the attention used for every result in the paper)."""
    import flash_attn

    with mock.patch.object(flash_attn, "flash_attn_qkvpacked_func", reference_attention):
        yield
