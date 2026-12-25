"""Coup: rules engine, bots and training.

Numba caches compiled code, but only notices edits to the file a function is written in. The batch code
in env.py has engine.py compiled into it, so after an edit to engine.py it would silently keep playing
by the old rules. To rule that out, the cache folder is named after the contents of every file here.
"""
import hashlib
import os
from pathlib import Path

_here = Path(__file__).parent
_version = hashlib.sha256(b"".join(f.name.encode() + f.read_bytes() for f in sorted(_here.glob("*.py")))).hexdigest()[:16]
os.environ["NUMBA_CACHE_DIR"] = str(_here / "__pycache__" / f"numba-{_version}")

import numba  # noqa: E402  (must come after the line above)

numba.config.reload_config()  # in case something imported numba first
