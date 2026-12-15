"""Run generated code against unit tests in a separate, time-limited process.

Model output is untrusted code. Each check runs in a fresh Python process,
in a temporary directory, with a wall-clock timeout and (on Linux/macOS)
memory and CPU limits. This is enough for benchmark code, but it is not a
security sandbox: run evaluations in a throwaway environment such as Colab.
"""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from dataclasses import dataclass

MEMORY_LIMIT_BYTES = 1 << 30  # 1 GiB


@dataclass
class ExecResult:
    passed: bool
    status: str  # "passed", "failed" or "timeout"
    detail: str = ""


# Prepended to every program, so the limits apply inside the child process.
# (Done in the program rather than with preexec_fn, which is unsafe with threads.)
_LIMITS_PRELUDE = f"""\
try:
    import resource as _r
    _r.setrlimit(_r.RLIMIT_AS, ({MEMORY_LIMIT_BYTES}, {MEMORY_LIMIT_BYTES}))
    _r.setrlimit(_r.RLIMIT_CPU, (30, 30))
    del _r
except Exception:
    pass
"""


def run_program(program: str, timeout: float = 10.0) -> ExecResult:
    """Execute `program`; it passes if it exits with status 0 within `timeout` seconds."""
    with tempfile.TemporaryDirectory() as workdir:
        path = os.path.join(workdir, "program.py")
        with open(path, "w", encoding="utf-8") as f:
            f.write(_LIMITS_PRELUDE + program)
        env = {"PATH": os.environ.get("PATH", ""), "PYTHONHASHSEED": "0", "PYTHONDONTWRITEBYTECODE": "1"}
        try:
            proc = subprocess.run(
                [sys.executable, "-I", path],
                cwd=workdir,
                env=env,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=timeout,
            )
        except subprocess.TimeoutExpired:
            return ExecResult(False, "timeout", f"exceeded {timeout}s")
    if proc.returncode == 0:
        return ExecResult(True, "passed")
    lines = proc.stderr.strip().splitlines()
    return ExecResult(False, "failed", lines[-1] if lines else f"exit code {proc.returncode}")
