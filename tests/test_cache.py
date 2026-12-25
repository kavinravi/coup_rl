"""Numba checks only the file a function is written in before reusing compiled code. When engine.py
changed, env.py kept running the old engine and a whole training run used the wrong rules."""
import shutil
import subprocess
import sys
from pathlib import Path

import coup

SCRIPT = """
import numpy as np
from coup import engine as E
from coup.env import VecCoup
env = VecCoup([2], seed=1, auto_reset=False)
before = env.st[0, E.COINS + env.st[0, E.CUR]]
who = env.st[0, E.CUR]
env.step(np.array([E.INCOME]))
print(env.st[0, E.COINS + who] - before)
"""


def test_changing_the_engine_changes_the_compiled_batch_code(tmp_path):
    shutil.copytree(Path(coup.__file__).parent, tmp_path / "coup", ignore=shutil.ignore_patterns("__pycache__"))
    income = lambda: int(subprocess.run([sys.executable, "-c", SCRIPT], cwd=tmp_path, capture_output=True, text=True, check=True).stdout)
    assert income() == 1
    engine = tmp_path / "coup" / "engine.py"
    old = "if kind == K_INCOME:\n        st[COINS + p] += 1"
    assert old in engine.read_text()
    engine.write_text(engine.read_text().replace(old, old[:-1] + "5"))
    assert income() == 5
