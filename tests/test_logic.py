"""CPU tests of PRR's bookkeeping (no checkpoint needed): keyed seeds, block order, scores, selection, the native round's
commit rule and the loop on a toy model. Run with ``python -m pytest tests``."""
import math
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import prr  # noqa: E402
from prr import tasks  # noqa: E402
from prr.loop import blocks, count_term, select  # noqa: E402
from prr.rng import keyed  # noqa: E402


def test_keyed_vectors():
    assert keyed("u28-noise", 261102803, 2840000, "u28c-4x32", 0) == 6003662482860759425
    assert keyed("u28c-probe", 261102803, 1) == 2248838777651040514
    tie = np.random.default_rng(keyed(*prr.Keys(prefix="u28c", seed=261102803).tie(1, 0))).permutation(1024)
    assert tie[:8].tolist() == [797, 145, 121, 875, 14, 725, 945, 668]


def test_keys():
    k = prr.Keys(prefix="p", seed=7, batch=3)
    assert k.probe(5) == ("p-probe", 7, 3, 5) and k.tie(5, 2) == ("p-tie", 7, 3, 5, 2) and k.resolve_phase(5) == "p-cycle5"


def test_count_and_select():
    seq = [5, 5, 5, 9, 50256]
    c = count_term(seq, frozenset({50256}))
    assert np.allclose(c, [1 + math.log(3)] * 3 + [1.0, 0.0])
    e = np.array([1.0, 2.0, 2.0, 0.5, 9.0])
    assert select(e, [0, 1, 2, 3], 2) == [1, 2]                     # ties go to the lower position


def test_blocks_follow_commit_order():
    cr = [3, 0, 1, 0, 2, 1]
    bl = blocks(cr, list(range(6)), 2, ("t", 0, 1, 0))
    flat = [p for b in bl for p in b]
    assert sorted(flat) == list(range(6)) and [cr[p] for p in flat] == sorted(cr) and all(len(b) == 2 for b in bl)


def test_sudoku_solved():
    base = np.array([[(3 * (r % 3) + r // 3 + c) % 9 + 1 for c in range(9)] for r in range(9)])
    answer = [t for r in range(9) for t in list(base[r]) + ([10] if r < 8 else [])]
    puzzle = [11] + [t if i % 3 == 0 else (10 if (i % 10 == 9) else 0) for i, t in enumerate(answer)] + [11]
    row = np.array(puzzle + answer)
    assert len(row) == 180 and tasks.sudoku_solved(row, row)
    bad = row.copy(); bad[91], bad[92] = bad[92], bad[91]
    assert not tasks.sudoku_solved(bad, row)


class ToyModel(torch.nn.Module):
    """Predicts token (position mod V) with fixed confidence; enough to exercise the sampler and the loop."""
    vocab_size, num_tokens, dtype, device = 12, 24, torch.float32, torch.device("cpu")

    def _tau_to_t(self, t):
        return t

    def forward(self, x, sigma, sigma_prime=None):
        B, L, V = x.shape
        logits = torch.full((B, L, V), -4.0)
        logits[:, torch.arange(L), torch.arange(L) % 10] = 4.0
        logits = logits + 0.01 * x                            # depend a little on the input
        return logits.log_softmax(-1)


def test_native_and_loop_on_toy():
    m = ToyModel()
    prompt, mask = tasks.blank(2, m.num_tokens, "cpu")
    noise = prr.RowNoise([0, 1], 0, "d", (2, m.num_tokens, m.vocab_size), "cpu")
    st = prr.native_sample(m, prompt, mask, rounds=3, steps=2, noise=noise)
    assert st.locked.all() and set(st.commit_round.unique().tolist()) <= {0, 1, 2}
    loop = prr.PRR(m, st, [0, 1], prr.Keys(prefix="t", seed=0), prr.PRRConfig(block=8, probe_chunk=4),
                   budget=[5, 5], specials={10, 11}, draft_nfe=6)
    for _ in range(3):
        log = loop.step()
        assert all(r == 5 for r in log.reopened)
    assert loop.nfe.tolist() == [6 + 3 + 4 + 4 + 3 + 4] * 2      # probes (3 blocks) on cycles 1 and 3, 4 re-solve steps each cycle
    assert int(loop.state.commit_round.max()) == 3 + 3 - 1         # revised tokens get rounds after the draft's
