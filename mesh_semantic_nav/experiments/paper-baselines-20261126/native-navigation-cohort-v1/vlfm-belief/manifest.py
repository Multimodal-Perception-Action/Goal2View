import hashlib,json,os,subprocess
from pathlib import Path
D=Path(__file__).resolve().parent; E=D.parents[1]
R=Path("/amax/lijingxuan/glmap-runtime"); N=R/"native-navigation-cohort-v1/vlfm-belief"
def sha(path):
 h=hashlib.sha256()
 with path.open("rb") as f:
  for b in iter(lambda:f.read(8<<20),b""): h.update(b)
 return h.hexdigest()
repos={}
for repo in ("VLFM","BeliefMapNav","depth_camera_filtering","frontier_exploration","GroundingDINO"):
 p=N/"sources"/repo
 repos[repo]=subprocess.check_output(["git","-C",str(p),"rev-parse","HEAD"],text=True).strip()
files=[N/"sources/VLFM/data/pointnav_weights.pth",R/"MobileSAM/weights/mobile_sam.pt",N/"weights/yolov7-e6e.pt",N/"weights/groundingdino_swint_ogc.pth",E/"frozen/freeze.json",E/"mp3d-objectnav-transfer-v1/frozen/freeze.json",D/"native_eval.py",D/"cohort.py"]
files.extend(p for p in (N/"weights/blip2_pretrained.pth",N/"weights/eva_vit_g.pth") if p.is_file())
audit={}
for dataset in ("mp3d","hssd"):
 paths=sorted((D/"input-audit"/dataset).glob("*/*.json"))
 rows=[json.loads(p.read_bytes()) for p in paths]
 audit[dataset]={"verified_resets":len(rows),"keys":[r["key"] for r in rows],"sensor_dimensions":rows[0]["input_dimensions"] if rows else None}
doc=dict(method="released VLFM HabitatITMPolicyV2",author_configs="config/experiments/vlfm_objectnav_hm3d.yaml; author README reuses for MP3D",
 source_commits=repos,sha256={str(p):sha(p) for p in files},input_audit=audit,
 runtime="Habitat 0.2.5; torch 2.5.0+cu124; official code originally specified Habitat 0.2.4/Torch 1.12.1",
 scorer="Habitat original VIEW_POINTS success distance 0.1 m and STOP; 500 actions; undefined SPL kept null",
 read_access="online RGB, depth, GPS, compass, heading, category only; geometry, reference views and rewards only in Habitat evaluator",
 belief_external_requests=0,VQA_enabled=False)
(D/"manifest.json").write_text(json.dumps(doc,indent=2))
