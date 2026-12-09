import importlib.util
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
spec=importlib.util.spec_from_file_location("matched_runner",HERE.parent/"run_scene.py")
runner=importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)
from score import MAPGMap
runner.ROOT=HERE
runner.EndpointMap=MAPGMap
runner.METHODS=("mapg_near",)
runner.run(*sys.argv[1:])
