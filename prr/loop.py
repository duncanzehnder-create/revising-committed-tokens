"""Probe-Reopen-Resolve (PRR): revising committed tokens of a finished FMLM+ draft.

Each cycle:
1. **Probe.** The positions the loop works on are ordered by the round in which they were committed (ties broken by a
   keyed random permutation) and cut into blocks of ``block`` positions. Each block is noised alone (time 0) with the rest
   of the canvas clean, and one flow-map call reads every block position's distribution. The score of a position is the
   surprisal ``u = -log p(current token)`` of its current token. With ``probe_every = 2`` the probe runs on odd cycles;
   on even cycles the positions re-solved in the previous cycle are rescored from that re-solve's first flow step
   (no extra call) and every other position keeps its score.
2. **Reopen.** ``e = u + lam * (1 + log n)``, where ``n`` counts the token's copies in the canvas (specials excluded).
   The ``budget`` highest-scoring eligible positions are reopened (ties to the lower position).
3. **Resolve.** The reopened set is noised and re-solved jointly in ``resolve_steps`` flow steps, with every other
   position held clean; every reopened position is committed with its argmax token.

A cycle costs ``ceil(|region| / block)`` calls on probe cycles plus ``resolve_steps``; with L = 1,024, block = 128 and
probe_every = 2 that is 8 calls per cycle on average.
"""
from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np
import torch

from .model import forward as _forward
from .rng import RowNoise, keyed, shared_noise
from .sampler import State, native_round, one_hot


@dataclass
class PRRConfig:
    block: int = 128          # probe block size b
    resolve_steps: int = 4    # flow steps of the joint re-solve, K_r
    lam: float = 1.0          # weight of the count term
    probe_every: int = 2      # 1: probe every cycle; 2: probe on odd cycles, first-step scores in between
    probe_chunk: int = 8      # probe jobs (blocks) per forward batch
    trim: bool = False        # compute outputs only where they are read (TRIM)


@dataclass
class Keys:
    """Where PRR's random numbers come from. All draws are keyed (``prr.rng.keyed``):

    - probe noise at cycle j: ``(prefix-probe, seed[, batch], j)``, one (L, V) tensor shared by all rows and blocks;
    - block tie-break at cycle j for row r of the batch: ``(prefix-tie, seed[, batch], j, r)``;
    - re-solve noise at cycle j: per sample, ``RowNoise(ids, seed, resolve_template.format(prefix, j))``.
    """

    prefix: str
    seed: int
    batch: int | None = None
    noise_label: str = "u28-noise"
    resolve_template: str = "{prefix}-cycle{j}"

    def _b(self):
        return () if self.batch is None else (int(self.batch),)

    def probe(self, j: int) -> tuple:
        return (f"{self.prefix}-probe", self.seed, *self._b(), int(j))

    def tie(self, j: int, row: int) -> tuple:
        return (f"{self.prefix}-tie", self.seed, *self._b(), int(j), int(row))

    def resolve_phase(self, j: int) -> str:
        return self.resolve_template.format(prefix=self.prefix, j=int(j))


def count_term(seq: Sequence[int], specials: frozenset) -> np.ndarray:
    """``1 + log n`` per position, n = copies of that token in ``seq`` (specials: 0 and not counted)."""
    cnt = Counter(t for t in seq if t not in specials)
    return np.array([1.0 + math.log(cnt[t]) if t not in specials else 0.0 for t in seq])


def select(e: np.ndarray, eligible: Sequence[int], k: int) -> list[int]:
    """The ``k`` eligible positions with the highest score; ties go to the lower position."""
    return sorted(eligible, key=lambda i: (-e[i], i))[:k]


def blocks(commit_round: Sequence[int], positions: Sequence[int], size: int, tie_key: tuple) -> list[list[int]]:
    """Positions sorted by commit round (ties by a keyed random permutation), cut into consecutive blocks of ``size``."""
    tie = np.random.default_rng(keyed(*tie_key)).permutation(len(positions))
    cr = [int(commit_round[p]) for p in positions]
    order = sorted(range(len(positions)), key=lambda k: (cr[k], int(tie[k])))
    return [[positions[k] for k in order[i:i + size]] for i in range(0, len(order), size)]


def _surprisal(p: torch.Tensor, tokens: torch.Tensor) -> np.ndarray:
    """-log of the renormalised probability of ``tokens`` (rows of ``p``), in float64."""
    p = p / p.sum(-1, keepdim=True)
    pc = p[torch.arange(len(tokens), device=p.device), tokens].double()
    return (-torch.log(pc.clamp_min(1e-300))).cpu().numpy()


@torch.no_grad()
def probe(model, state: State, jobs: list[tuple[int, list[int]]], eps: torch.Tensor, chunk: int, trim: bool):
    """Noise each job's block alone (time 0), keep the rest clean, and return the surprisal of the current token at
    every block position: a list of (row, positions, u) in job order."""
    dev = state.tokens.device
    out = []
    for lo in range(0, len(jobs), chunk):
        ch = jobs[lo:lo + chunk]
        rows = torch.tensor([r for r, _ in ch], device=dev)
        edit = torch.zeros((len(ch), state.tokens.shape[1]), dtype=torch.bool, device=dev)
        for k, (r, blk) in enumerate(ch):
            edit[k] = ~state.locked[r]
            edit[k, torch.tensor(blk, device=dev)] = True
        x = torch.where(edit.unsqueeze(-1), eps.expand(len(ch), -1, -1), one_hot(state.tokens[rows], model.vocab_size, model.dtype))
        s = (~edit).to(model.dtype)
        read = None
        if trim:
            read = torch.zeros_like(edit)
            for k, (_, blk) in enumerate(ch):
                read[k, torch.tensor(blk, device=dev)] = True
        logp = _forward(model, x, s, s, read)
        for k, (r, blk) in enumerate(ch):
            pos = torch.tensor(blk, device=dev)
            p = logp[k, pos].float().exp()
            assert torch.isfinite(p).all()
            out.append((r, blk, _surprisal(p, state.tokens[r, pos])))
        del x, logp
    return out


@torch.no_grad()
def resolve(model, state: State, reopen: torch.Tensor, noise, steps: int, base: int, trim: bool = False,
            capture: bool = False):
    """Noise the positions in ``reopen`` and re-solve them jointly in ``steps`` flow steps, every other position held
    clean; all of them are committed (commit round ``base``). Returns ``(state, first_step_scores or None)``, the
    first-step scores being (row, positions, -log p_first(new token)) for each row."""
    st = state.clone()
    st.locked = st.locked & ~reopen
    st.commit_confidence = torch.where(reopen, torch.nan, st.commit_confidence)
    st.commit_round = torch.where(reopen, -1, st.commit_round)
    st.next_round, st.rounds = 0, 1
    first = {}
    hook = (lambda out: first.setdefault("logp", out[reopen].float().clone())) if capture else None
    st = native_round(model, st, noise, steps, trim=trim, on_first=hook)   # one round: the quota is all of `reopen`
    assert bool(st.locked.all()) and torch.equal(st.tokens[~reopen], state.tokens[~reopen])
    st.commit_round = torch.where(reopen, st.commit_round + base, st.commit_round)
    scores = None
    if capture:
        u = _surprisal(first["logp"].exp(), st.tokens[reopen])
        scores, lo = [], 0
        for r in range(reopen.shape[0]):
            pos = torch.nonzero(reopen[r]).flatten().cpu().numpy()
            scores.append((r, pos, u[lo:lo + len(pos)]))
            lo += len(pos)
    return st, scores


@dataclass
class CycleLog:
    cycle: int
    probed: bool
    reopened: list[int]
    changed: list[int]
    nfe: list[float]


class PRR:
    """The revision loop on one batch of finished drafts.

    Args:
        model: an FMLM+ model (``prr.model.load_model``).
        state: a finished draft (every position committed), e.g. from ``prr.sampler.native_sample``.
        ids: one integer id per row; the re-solve noise of a row is keyed by it.
        keys: ``Keys`` for the probe, tie-break and re-solve noise.
        budget: positions reopened per cycle, per row (capped by the number of eligible positions).
        specials: token ids that are never reopened and never counted.
        region: ``region(tokens, row) -> positions`` the loop may probe and reopen (default: every position);
            eligible positions are those in the region that hold a non-special token.
        draft_nfe: the draft's cost in model calls, to start the per-row NFE count.
    """

    def __init__(self, model, state: State, ids: Sequence[int], keys: Keys, config: PRRConfig,
                 budget: Sequence[int], specials, region: Callable[[list, int], list] | None = None,
                 draft_nfe: float = 0.0):
        assert bool(state.locked.all()), "PRR starts from a finished draft"
        self.model, self.state, self.ids, self.keys, self.cfg = model, state, [int(i) for i in ids], keys, config
        self.B, self.L = state.tokens.shape
        self.budget = [int(m) for m in budget]
        assert len(self.budget) == self.B and len(self.ids) == self.B
        self.specials = frozenset(int(s) for s in specials)
        self.region = region or (lambda tokens, row: list(range(len(tokens))))
        self.base = int(state.rounds)                  # revised tokens get commit rounds after every draft round
        assert self.base > int(state.commit_round.max())
        self.cycle = 0
        self.nfe = np.full(self.B, float(draft_nfe))
        self.scores = [np.full(self.L, np.nan) for _ in range(self.B)]
        self._first = None                             # the previous re-solve's first-step scores
        self.logs: list[CycleLog] = []

    def probed_at(self, j: int) -> bool:
        return (j - 1) % self.cfg.probe_every == 0

    def eligible(self, tokens: list[int], row: int) -> list[int]:
        return [i for i in self.region(tokens, row) if tokens[i] not in self.specials]

    @torch.no_grad()
    def step(self) -> CycleLog:
        j = self.cycle + 1
        cfg, st, model = self.cfg, self.state, self.model
        dev = st.tokens.device
        seqs = st.tokens.tolist()
        nfe0 = self.nfe.copy()

        # 1. probe, or carry scores forward
        if self.probed_at(j):
            eps = shared_noise(self.keys.probe(j), self.L, model.vocab_size, dev, model.dtype)
            cr = st.commit_round.tolist()
            jobs = []
            for r in range(self.B):
                region = self.region(seqs[r], r)
                bl = blocks(cr[r], region, cfg.block, self.keys.tie(j, r)) if region else []
                jobs += [(r, blk) for blk in bl]
                self.nfe[r] += len(bl)
            self.scores = [np.full(self.L, np.nan) for _ in range(self.B)]
            for r, blk, u in probe(model, st, jobs, eps, cfg.probe_chunk, cfg.trim):
                self.scores[r][blk] = u
        else:
            for r, pos, u in self._first:
                self.scores[r][pos] = u

        # 2. rank
        reopen = torch.zeros((self.B, self.L), dtype=torch.bool, device=dev)
        for r in range(self.B):
            elig = self.eligible(seqs[r], r)
            if not elig:
                continue
            e = self.scores[r] + float(cfg.lam) * count_term(seqs[r], self.specials)
            assert np.all(np.isfinite(e[elig])), f"cycle {j} row {r}: an eligible position has no score"
            pick = select(e, elig, min(self.budget[r], len(elig)))
            reopen[r, torch.tensor(pick, dtype=torch.long, device=dev)] = True

        # 3. re-solve
        noise = RowNoise(self.ids, self.keys.seed, self.keys.resolve_phase(j), (self.B, self.L, model.vocab_size),
                         dev, model.dtype, label=self.keys.noise_label)
        need_first = not self.probed_at(j + 1)
        new, self._first = resolve(model, st, reopen, noise, cfg.resolve_steps, self.base, cfg.trim, capture=need_first)
        self.base += 1
        self.nfe += cfg.resolve_steps

        log = CycleLog(j, self.probed_at(j), reopen.sum(1).tolist(), ((new.tokens != st.tokens) & reopen).sum(1).tolist(),
                       (self.nfe - nfe0).tolist())
        self.state, self.cycle = new, j
        self.logs.append(log)
        return log

    def run(self, cycles: int, on_cycle: Callable[["PRR"], None] | None = None) -> State:
        for _ in range(cycles):
            self.step()
            if on_cycle is not None:
                on_cycle(self)
        return self.state
