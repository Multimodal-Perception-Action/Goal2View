"""Freeze each transferred method after its independent development replay passes."""
import hashlib,json,subprocess,sys
from datetime import datetime,timezone
from pathlib import Path
ROOT=Path(__file__).resolve().parent
E=Path('/storage/users/lijingxuan/mesh-semantic-nav/experiments/paper-baselines-20261126')
FLO=E/'known-mesh-external-v1'
method=sys.argv[1]
audit=json.loads((ROOT/'controls'/method/'replay-audit.json').read_text())
assert audit['status']=='passed'
files=[ROOT/'native2026_common.py',ROOT/'replay2026_control.py',ROOT.parent/'fresh-evaluation-20261201/fresh-frozen.json',E/'paper-fairness-holdout-v1/independent_input.py']
if method=='threediff_mesh_stop':
    repo=FLO/'sources/FloVerse'
    files += [ROOT/'floverse_transfer.py',FLO/'weights/planner.pth',FLO/'weights/refiner.pth']
    adaptations=['Habitat-Sim/Lab 0.2.5; original shared task agent and 500-action budget',
                 'Released planner/refiner and safety-selection code; no fine-tuning',
                 'RGB-D 256x256 90-degree HFOV at original HSSD camera height',
                 'NavMesh raster floorplan at start floor, 0.1m resolution, resized to 96x96',
                 'Eight repeated start frames instead of expert history',
                 'First nine local waypoints converted to 0.25m/30-degree Habitat actions',
                 'STOP at visible category-matched mesh object within 1m horizontal bounding-box distance',
                 'Stop after 15 blocked chunks; no goal-coordinate shortest-path fallback',
                 'Official evaluation goal viewpoints used only by the shared scorer']
elif method=='ovsegdt_gt_mask':
    repo=ROOT/'sources/OVSegDT'
    files += [ROOT/'ovseg_transfer.py',ROOT/'ovseg_preflight.py',ROOT/'ovseg_text_cache.py',ROOT/'detectron2_point_features.py',ROOT/'weights/ovsegdt-ckpt.5.pth',ROOT/'weights/siglip/open_clip_model.safetensors',repo/'data/text_embeddings/siglip.pkl']
    adaptations=['Habitat-Sim/Lab 0.2.5; original shared task agent and 500-action budget',
                 'Released checkpoint strictly loaded; authors LLaMA patch; no fine-tuning',
                 'Native 360x640 RGB camera, HFOV42, height1.31m; 224x224 policy input',
                 'GT target masks rendered from shared annotated mesh replace YOLO masks',
                 'Official SigLIP goal text embeddings, sampled six-action policy',
                 'Official evaluation goal viewpoints used only by the shared scorer']
else:raise ValueError(method)
tracked=subprocess.check_output(['git','-c','safe.directory='+str(repo),'-C',str(repo),'ls-files'],text=True).splitlines()
files += [repo/p for p in tracked if Path(p).suffix in ('.py','.yaml','.yml','.json') and (repo/p).is_file()]
commit=subprocess.check_output(['git','-c','safe.directory='+str(repo),'-C',str(repo),'rev-parse','HEAD'],text=True).strip()
spec={'frozen_at_utc':datetime.now(timezone.utc).isoformat(),'method':method,'source_commit':commit,
      'control_replay':audit,'adaptations':adaptations,'seed':'sha256(scene_id/episode_id) first 8 hex modulo 2^31-1',
      'file_sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}}
dest=ROOT/'frozen-native-protocol.json'
data=json.loads(dest.read_text()) if dest.exists() else {'cohort':'five HSSD buildings, 135 frozen tasks','methods':{}}
assert method not in data['methods'],'Already frozen: do not silently replace a protocol'
data['methods'][method]=spec
dest.write_text(json.dumps(data,indent=2))
print('METHOD_FROZEN',method,commit,len(files),flush=True)
