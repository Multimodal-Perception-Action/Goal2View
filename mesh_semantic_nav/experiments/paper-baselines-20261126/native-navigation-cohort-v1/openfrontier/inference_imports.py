"""Load the release's installed inference subpackages without registering its unrelated IL/VQA trainers."""
import importlib.util
import sys
import types

def load_baselines():
    if "habitat_baselines" in sys.modules:
        return
    spec = importlib.util.find_spec("habitat_baselines")
    if spec is None:
        raise ImportError("Habitat baselines source missing")
    mod = types.ModuleType("habitat_baselines")
    mod.__path__ = list(spec.submodule_search_locations)
    mod.__spec__ = spec
    sys.modules["habitat_baselines"] = mod
