"""The native FMLM+ sampler: R rounds of K flow steps with fresh noise, commits by confidence plus a budget quota.

This is the sampler of Agarwal et al. (FMLM+), written against the public ``FMLMPlus.forward`` so that its state (which
positions are committed, in which round, at what confidence) is available to the revision loop. It is numerically the
same arithmetic as the upstream ``generate_samples`` refinement path.
"""
from __future__ import annotations

from dataclasses import dataclass, fields

import torch

from .model import forward as _forward


def one_hot(tokens: torch.Tensor, vocab: int, dtype) -> torch.Tensor:
    """One-hot rows directly in ``dtype`` (the values of ``F.one_hot(tokens, vocab).to(dtype)`` without its int64
    intermediate, which is 8 bytes per vocabulary entry)."""
    out = torch.zeros((*tokens.shape, vocab), dtype=dtype, device=tokens.device)
    return out.scatter_(-1, tokens.unsqueeze(-1), 1.0)


@dataclass
class State:
    """A batch of canvases. ``tokens`` is the current text; committed positions are ``locked``."""

    tokens: torch.Tensor             # (B, L) long
    prompt: torch.Tensor             # (B, L) long; read only where prompt_mask
    prompt_mask: torch.Tensor        # (B, L) bool; prompt positions are locked and never change
    locked: torch.Tensor             # (B, L) bool
    commit_confidence: torch.Tensor  # (B, L) float32; NaN where not committed
    commit_round: torch.Tensor       # (B, L) long; -1 for the prompt and for uncommitted positions
    next_round: int
    rounds: int

    def clone(self) -> "State":
        return State(**{f.name: (v.clone() if isinstance(v := getattr(self, f.name), torch.Tensor) else v) for f in fields(self)})


def initial_state(prompt: torch.Tensor, prompt_mask: torch.Tensor, rounds: int) -> State:
    """An empty canvas: only the prompt is locked."""
    assert prompt.dtype == torch.long and prompt_mask.dtype == torch.bool and prompt.shape == prompt_mask.shape
    return State(prompt.clone(), prompt.clone(), prompt_mask.clone(), prompt_mask.clone(),
                 torch.full(prompt.shape, float("nan"), dtype=torch.float32, device=prompt.device),
                 torch.full_like(prompt, -1), 0, int(rounds))


@torch.no_grad()
def flow(model, x: torch.Tensor, locked: torch.Tensor, steps: int, trim: bool = False, on_first=None) -> torch.Tensor:
    """Integrate the flow map from t = 0 to 1 at unlocked positions in ``steps`` equal steps; locked positions stay
    clean (t = 1) throughout. Returns the last step's log-probabilities.

    ``trim`` computes outputs only at the unlocked positions (see ``prr.model.forward``). ``on_first(logp)`` is called
    with the first step's output; PRR uses it to score re-solved tokens without an extra model call.
    """
    dtype = model.dtype
    read = ~locked if trim else None

    def call(z, s, t):
        out = _forward(model, z, s, t, read)
        nonlocal on_first
        if on_first is not None:
            on_first(out)
            on_first = None
        return out

    if steps == 1:
        s = locked.to(dtype)
        return call(x, s, torch.ones_like(s))
    B, L = locked.shape
    ones = torch.ones((B, L), device=x.device, dtype=dtype)
    z = x
    for k in range(steps):
        t_in = torch.where(locked, ones, torch.full((B, L), float(k) / steps, device=x.device, dtype=dtype))
        t_out = torch.where(locked, ones, torch.full((B, L), float(k + 1) / steps, device=x.device, dtype=dtype))
        c_in, c_out = model._tau_to_t(t_in), model._tau_to_t(t_out)
        logp = call(z, t_in, t_out)
        if float(k + 1) / steps >= 1.0 - 1e-7:
            break
        p = logp.float().exp()
        denominator = (1.0 - c_in).unsqueeze(-1) + 1e-8
        z_new = (1.0 - c_out).unsqueeze(-1) / denominator * z + (c_out - c_in).unsqueeze(-1) / denominator * p.to(dtype)
        z = torch.where(locked.unsqueeze(-1), z, z_new)
    return logp


@torch.no_grad()
def native_round(model, state: State, noise, steps: int, threshold: float = 0.999, trim: bool = False,
                 on_first=None) -> State:
    """One round: noise every unlocked position afresh, integrate the flow, predict the argmax token everywhere, and
    commit the positions whose confidence is at least ``threshold`` plus the most confident ones needed to meet the
    round's quota ceil(unlocked / rounds left). Commits are permanent within the sampler."""
    assert state.next_round < state.rounds and noise.round == state.next_round
    B, L = state.tokens.shape
    locked = state.locked
    x = torch.where(locked.unsqueeze(-1), one_hot(state.tokens, model.vocab_size, model.dtype), noise.next())
    logp = flow(model, x, locked, steps, trim=trim, on_first=on_first)

    p = logp.float().exp()                                   # the model's log-probs are bf16 and not renormalised here
    raw = p.argmax(-1)
    confidence = p.gather(-1, raw.unsqueeze(-1)).squeeze(-1)
    tokens = torch.where(locked, x.argmax(-1), raw)
    tokens = torch.where(state.prompt_mask, state.prompt, tokens)

    editable = ~locked
    quota = torch.ceil(editable.sum(1).float() / (state.rounds - state.next_round)).long()
    order = confidence.float().masked_fill(~editable, float("-inf")).argsort(dim=1, descending=True)
    ranks = torch.empty_like(order)
    ranks.scatter_(1, order, torch.arange(L, device=order.device)[None, :].expand(B, L))
    commits = ((confidence >= threshold) | (ranks < quota[:, None])) & editable

    out = state.clone()
    out.tokens = tokens
    out.locked = locked | commits
    out.commit_confidence = torch.where(commits, confidence, torch.where(locked, state.commit_confidence, float("nan")))
    out.commit_round = torch.where(commits, state.next_round, torch.where(locked, state.commit_round, -1))
    out.next_round += 1
    if out.next_round == out.rounds:
        assert out.locked.all(), "every position is committed after the last round"
    return out


def native_sample(model, prompt: torch.Tensor, prompt_mask: torch.Tensor, rounds: int, steps: int, noise,
                  threshold: float = 0.999, trim: bool = False) -> State:
    """The native R x K sampler. ``noise`` is a RowNoise (or anything with ``round`` and ``next()``).

    ``trim=True`` gives the paper's trimmed draft: the same sampler with outputs computed only where they are read.
    It is not bit-identical to the untrimmed sampler (about 0.2% of tokens differ on OWT, from floating-point
    differences in the smaller matrix products)."""
    state = initial_state(prompt, prompt_mask, rounds)
    for _ in range(rounds):
        state = native_round(model, state, noise, steps, threshold, trim=trim)
    return state
