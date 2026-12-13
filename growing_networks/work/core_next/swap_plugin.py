"""pytest plugin: make `growing_networks.core.network` be the candidate network_v03 for the whole test run,
so every existing test can be run against it before the shared file is replaced.
Use: PYTHONPATH=.:growing_networks/work/core_next python -m pytest -p swap_plugin ..."""
import sys, importlib.util
from pathlib import Path
import growing_networks.core as core
spec = importlib.util.spec_from_file_location("growing_networks.core.network", Path(__file__).with_name("network_v03.py"))
mod = importlib.util.module_from_spec(spec)
sys.modules["growing_networks.core.network"] = mod
spec.loader.exec_module(mod)
core.network = mod
# the extension module, rewritten as a thin layer over the new network
spec2 = importlib.util.spec_from_file_location("growing_networks.work.language.extnet", Path(__file__).with_name("extnet_new.py"))
mod2 = importlib.util.module_from_spec(spec2)
sys.modules["growing_networks.work.language.extnet"] = mod2
spec2.loader.exec_module(mod2)
