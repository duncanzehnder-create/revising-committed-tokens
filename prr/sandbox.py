"""Scoring generated GSM8K programs: each program runs in a fresh, isolated, resource-limited Python process (and, where
the system allows it, without network access) that calls the upstream scorer ``utils_gsm8k.score_sample`` (restricted
builtins, a 5 s alarm, answer extraction and comparison) unchanged. Generated code is never executed in the calling
process. This guards against runaway or careless programs from the model; it is not a hardened sandbox for adversarial
code, for which a container or VM is the right tool.

Run as a script, this module is the worker: it reads one JSON request on stdin and writes one JSON answer."""
from __future__ import annotations

import json
import os
import resource
import shutil
import signal
import subprocess
import sys
import tempfile
from pathlib import Path

UTILS = Path(__file__).resolve().parents[1] / "third_party" / "posterior-refinement" / "utils_gsm8k.py"
ENV = {"PATH": "/usr/bin:/bin", "LANG": "C.UTF-8", "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
MEMORY, CPU_SECONDS, FILE_SIZE, WALL_MARGIN = 2 << 30, 10, 1 << 20, 55.0


def _limits():
    """Applied by the worker to itself before it reads any program (not in a preexec hook, which can deadlock in a
    threaded parent such as a PyTorch process)."""
    resource.setrlimit(resource.RLIMIT_AS, (MEMORY, MEMORY))
    resource.setrlimit(resource.RLIMIT_CPU, (CPU_SECONDS, CPU_SECONDS + 1))
    resource.setrlimit(resource.RLIMIT_FSIZE, (FILE_SIZE, FILE_SIZE))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    try:                                   # no network: a fresh, empty network namespace (Linux, unprivileged user namespaces)
        os.unshare(os.CLONE_NEWUSER | os.CLONE_NEWNET)
    except (AttributeError, OSError):      # not available on this system: resource limits and restricted builtins only
        pass


def score(text: str, gold, timeout_s: float = 5.0, python: str | None = None) -> tuple[bool, object]:
    """(correct, predicted answer); any failure (no program, error, timeout) scores as wrong."""
    work = tempfile.mkdtemp(prefix="prr-gsm8k-")
    request = json.dumps(dict(text=text, gold=gold, timeout=float(timeout_s), module=str(UTILS))).encode()
    try:
        p = subprocess.Popen([python or sys.executable, "-I", str(Path(__file__).resolve())], stdin=subprocess.PIPE,
                             stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, cwd=work, env=dict(ENV), close_fds=True,
                             start_new_session=True)
        try:
            out, _ = p.communicate(request, timeout=float(timeout_s) + WALL_MARGIN)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(p.pid, signal.SIGKILL)          # the worker and anything it started
            except ProcessLookupError:
                pass
            try:
                p.communicate(timeout=5)
            except subprocess.TimeoutExpired:
                p.kill()
            return False, None
        if p.returncode != 0:
            return False, None
        try:
            d = json.loads(out.decode())
            return bool(d["correct"]), d["pred"]
        except (ValueError, KeyError, UnicodeDecodeError):
            return False, None
    finally:
        shutil.rmtree(work, ignore_errors=True)


def _encode(pred):
    if pred is None or isinstance(pred, bool):
        return None if pred is None else int(pred)
    if isinstance(pred, int):
        return pred if pred.bit_length() <= 13000 else f"<huge_int bits={pred.bit_length()}>"
    if isinstance(pred, float):
        return pred if pred == pred and pred not in (float("inf"), float("-inf")) else None
    return repr(pred)


def _worker():
    _limits()
    req = json.loads(sys.stdin.read())
    real = os.fdopen(os.dup(1), "w")
    devnull = os.open(os.devnull, os.O_WRONLY)
    os.dup2(devnull, 1)
    os.dup2(devnull, 2)                               # a printing program cannot flood the parent
    import importlib.util
    spec = importlib.util.spec_from_file_location("utils_gsm8k", req["module"])
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    correct, pred = mod.score_sample(req["text"], req["gold"], timeout_s=float(req["timeout"]), return_answer=True)
    real.write(json.dumps(dict(correct=bool(correct), pred=_encode(pred))))
    real.flush()


if __name__ == "__main__":
    _worker()
