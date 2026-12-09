"""Import and checkpoint audit only; does not produce evaluation metrics."""
import sys, os, types, json, traceback
import ast
from pathlib import Path
ROOT = Path(__file__).resolve().parent
REPO = ROOT / 'sources/OVSegDT'
RUNTIME = Path('/amax/lijingxuan/glmap-runtime/hssd-paired-20261126')
SIM = RUNTIME/'sim025/lib/python3.9/site-packages'
E = Path('/storage/users/lijingxuan/mesh-semantic-nav/experiments/paper-baselines-20261126')
FLO = E / 'known-mesh-external-v1'
sys.path[:0] = [str(ROOT/'deps'), str(REPO), str(REPO/'habitat-lab/habitat-baselines'),
               '/amax/lijingxuan/glmap-runtime/hsgm-official033-20261110/ultralytics',
               str(FLO/'sources/OpenAI-CLIP')]
sys.path.extend([str(FLO/'deps/portable'), str(FLO/'deps/flo')])
sys.path[:0] = [str(RUNTIME/'src/habitat-lab-0.2.5/habitat-lab'),
               str(SIM/'habitat_sim-0.2.5-py3.9-linux-x86_64.egg'), str(SIM)]
# Skip package-level training launchers while retaining the original policy modules.
for name, path in [('ovon', REPO/'ovon'),
                   ('habitat_baselines', REPO/'habitat-lab/habitat-baselines/habitat_baselines')]:
    mod = types.ModuleType(name)
    mod.__path__ = [str(path)]
    sys.modules[name] = mod
sys.modules['ovon.custom_actions'] = types.ModuleType('ovon.custom_actions')
os.chdir(REPO)
import torch
import torch.nn.functional as F
import importlib.util
import transformers
# Apply the authors' required LLaMA implementation inside this process only.
llama_name = 'transformers.models.llama.modeling_llama'
llama_spec = importlib.util.spec_from_file_location(llama_name, REPO/'modeling_llama.py')
llama_module = importlib.util.module_from_spec(llama_spec)
sys.modules[llama_name] = llama_module
llama_spec.loader.exec_module(llama_module)
transformers.LlamaModel = llama_module.LlamaModel
# These two original pure-Torch PointRend helpers are imported only by the
# unused training loss. Load their exact source without Detectron2 CUDA ops.
source = ROOT/'detectron2_point_features.py'
tree = ast.parse(source.read_text())
names = {'point_sample', 'get_uncertain_point_coords_with_randomness'}
nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
assert {n.name for n in nodes} == names
point_module = types.ModuleType('detectron2.projects.point_rend.point_features')
point_module.__dict__.update(torch=torch, F=F, cat=torch.cat)
exec(compile(ast.Module(body=nodes, type_ignores=[]), str(source), 'exec'), point_module.__dict__)
sys.modules[point_module.__name__] = point_module
try:
    from ovon.models.transformer_policy import OVONTransformerPolicy
    print('POLICY_IMPORT_OK', flush=True)
    if len(sys.argv) > 1 and sys.argv[1] == 'inspect':
        checkpoint = torch.load(ROOT/'weights/ovsegdt-ckpt.5.pth', map_location='cpu', weights_only=False)
        print('CHECKPOINT_KEYS', list(checkpoint), flush=True)
        print('TYPES', {k:type(v).__name__ for k,v in checkpoint.items()}, flush=True)
        sd = checkpoint.get('state_dict', checkpoint)
        print('STATE_KEYS', list(sd)[:30], flush=True)
        print('ACTION_SHAPES', {k:list(v.shape) for k,v in sd.items() if 'action_distribution' in k}, flush=True)
        if 'config' in checkpoint:
            from omegaconf import OmegaConf
            (ROOT/'weights/ovsegdt-config.yaml').write_text(OmegaConf.to_yaml(checkpoint['config']))
except Exception:
    traceback.print_exc()
    raise
