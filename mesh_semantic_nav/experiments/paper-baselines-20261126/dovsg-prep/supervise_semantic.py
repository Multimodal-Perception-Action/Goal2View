"""Run at most the first DovSG semantic smoke scene when the measured prerequisites pass."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time


E=Path(os.environ["DOVSG_E"])
W=Path(os.environ["DOVSG_W"])
PY=os.environ["DOVSG_PY"]
SID="102816036"


def write(stage,**info):
    path=E/"semantic-gate.json"
    payload=dict(stage=stage,scene=SID,physical_gpu=1,threshold_free_mib=14336,updated=time.time(),**info)
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload,indent=2))
    os.replace(tmp,path)


def j(path):
    try:return json.loads(path.read_bytes())
    except (FileNotFoundError,json.JSONDecodeError):return {}


def link(name,source):
    if not source.is_file():raise FileNotFoundError(str(source))
    if not name.exists():name.symlink_to(source)
    if name.resolve()!=source.resolve():raise ValueError(str(name))


def main(retry):
    last=j(E/"semantic-gate.json")
    if last.get("stage")=="finished_single_smoke":return
    if last.get("stage")=="failed_single_smoke" and not retry:raise SystemExit("Retry explicitly with --retry-failed")
    stable=0
    while True:
        down=j(E/"semantic-checkpoints/status.json"); cpu=j(E/"cpu-prepare-status.json")
        if down.get("errors") or cpu.get("stage","").startswith("failed"):
            write("blocked_dependencies",download=down,cpu=cpu,native_imports=j(E/"native-imports.json"))
            return
        if len(down.get("done",[]))!=9 or cpu.get("stage")!="imports_passed_weights_and_gpu_evaluation_separate":
            write("waiting_dependencies",completed_downloads=len(down.get("done",[])),cpu=cpu)
            time.sleep(30);continue
        q=subprocess.check_output(["nvidia-smi","-i","1","--query-gpu=index,uuid,memory.free","--format=csv,noheader,nounits"],text=True)
        idx,uuid,free=map(str.strip,q.strip().split(","))
        if idx!="1":raise ValueError(q)
        mib=int(free)
        stable=stable+1 if mib>=14336 else 0
        write("checking_gpu1",gpu_uuid=uuid,free_mib=mib,successive_samples=stable)
        if stable>=2:break
        time.sleep(15)
    cache=W/"torch/hub/checkpoints"; cache.mkdir(parents=True,exist_ok=True)
    files=E/"semantic-checkpoints/torch-hub"
    link(cache/"superpoint_v1.pth",files/"superpoint_v1.pth")
    # Filename explicitly supplied by the pinned LightGlue constructor.
    link(cache/"superpoint_lightglue_v0-1_arxiv.pth",files/"superpoint_lightglue.pth")
    run=E/"semantic-runs"/("single-"+str(time.time_ns()))
    run.mkdir(parents=True)
    scene=E/"multiview-v1"/SID
    env=dict(os.environ,CUDA_DEVICE_ORDER="PCI_BUS_ID",CUDA_VISIBLE_DEVICES=uuid,
             HUGGINGFACE_HUB_OFFLINE="1",HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1")
    args=[PY,"-u",str(E/"run_semantic_replay.py"),str(E/"official"),str(scene),str(run)]
    write("running_single_smoke",gpu_uuid=uuid,free_mib=mib,output=str(run),log=str(run/"run.log"))
    with (run/"run.log").open("w") as log:
        p=subprocess.run(args,cwd=W,env=env,stdout=log,stderr=subprocess.STDOUT)
    report=j(run/"semantic-result.json")
    ok=p.returncode==0 and all(k in report for k in ("initial","unchanged","removed")) and report.get("scorer",{}).get("pass_target",False)
    write("finished_single_smoke" if ok else "failed_single_smoke",returncode=p.returncode,output=str(run),
          completed_scope="one scene only",native_stages=j(run/"native-stage.json"),tail=(run/"run.log").read_text(errors="replace")[-1700:])


if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--retry-failed",action="store_true")
    main(ap.parse_args().retry_failed)
