"""Identify the released external-vision boundary without rendering or sending any image."""
import ast
import hashlib
import json
import subprocess
from pathlib import Path

D=Path(__file__).resolve().parent
src=Path("/amax/lijingxuan/glmap-runtime/native-navigation-cohort-v1/vlfm-belief/sources/BeliefMapNav")
files=["vlfm/policy/itm_policy.py","vlfm/policy/base_objectnav_policy.py","vlfm/vlm/openai_api.py"]
rows=[]
for relative in files:
 path=src/relative
 source=path.read_text()
 m=ast.parse(source)
 for fn in ast.walk(m):
  if not isinstance(fn,ast.FunctionDef): continue
  # Report source locations and operation names only. Do not print prompts, image payloads or credentials.
  for node in ast.walk(fn):
   if not isinstance(node,ast.Call):continue
   call=ast.unparse(node.func)
   if any(s in call for s in ["chat.completions","detection_refinement","detection_choise","encode_image_from_array"]):
    models=[kw.value.value for kw in node.keywords if kw.arg=="model" and isinstance(kw.value,ast.Constant)]
    rows.append(dict(file=relative,line=node.lineno,function=fn.name,operation=call,models=models))
report=dict(commit=subprocess.check_output(["git","-C",str(src),"rev-parse","HEAD"],text=True).strip(),
 status="native pilot blocked by required nonlocal model",episodes=0,external_image_requests=0,
 evidence=rows,source_sha256={f:hashlib.sha256((src/f).read_bytes()).hexdigest() for f in files},
 interpretation="Author image-confirmation path explicitly selects gpt-4o and passes the encoded RGB frame. No author-documented offline equivalent was identified.")
folder=D/"status";folder.mkdir(exist_ok=True)
(folder/"belief-local-only.json").write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))
