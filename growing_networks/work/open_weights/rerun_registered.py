"""Re-run a script whose experiment is already registered (the first run was killed
before it reported). Registration is skipped; the script file itself is unchanged."""
import importlib
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[2]))
from swarm import protocol  # noqa: E402

protocol.register = lambda *a, **k: None
mod = importlib.import_module(sys.argv[1])
sys.argv = [sys.argv[0]]
mod.main()
