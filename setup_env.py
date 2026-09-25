"""
setup_env.py
------------
Shared preamble for all notebooks.

Usage (first cell of each notebook):

    import sys, os
    sys.path.insert(0, os.path.abspath('../..'))
    from setup_env import *

What this gives you:
    torch, np, matplotlib, plt, mcolors, display, pathlib, time
    + matplotlib backend already configured (Agg on server, interactive locally)
"""

import os as _os, sys as _sys

# safety net: ensure project root is on sys.path when imported outside a notebook
_root = _os.path.dirname(_os.path.abspath(__file__))
if _root not in _sys.path:
    _sys.path.insert(0, _root)

# ── matplotlib backend — must happen before pyplot is imported ─────────────────
import matplotlib as _mpl
try:
    from IPython import get_ipython as _get_ipython
    _ip = _get_ipython()
    if _ip is None:
        raise RuntimeError('not in an IPython kernel')
    # Equivalent to %matplotlib inline — renders figures in the notebook cell output
    _ip.run_line_magic('matplotlib', 'inline')
except (ImportError, RuntimeError):
    _mpl.use('Agg')

# ── common imports re-exported to every notebook ──────────────────────────────
import torch                            # noqa: E402
import numpy as np                      # noqa: E402
import matplotlib                       # noqa: E402
import matplotlib.pyplot as plt         # noqa: E402
import matplotlib.colors as mcolors     # noqa: E402
from IPython.display import display     # noqa: E402
import pathlib                          # noqa: E402
import time                             # noqa: E402

__all__ = [
    'torch', 'np', 'matplotlib', 'plt', 'mcolors',
    'display', 'pathlib', 'time',
]
