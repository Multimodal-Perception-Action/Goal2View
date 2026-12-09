"""An independently gated test of the published navigation query on the second fixed scene."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time


HERE = Path(os.environ["DOVSG_E"])
PY = os.environ["DOVSG_PY"]
W = os.environ["DOVSG_W"]
SCENE = "106879080_174887211"


def main():
    protocol = HERE/"holdout-protocol.json"
    if not protocol.exists():
        value = {"scene":SCENE,"query":"chair","frozen_after":"first-scene post-hoc retrieval, before second-scene native mapping",
                 "operator":"author InstanceLocalizer.localize_AonB(chair,None)","threshold_iou":.25,
                 "pass":"initial and unchanged >= .25; removed < .25 relative to the previous chair support",
                 "frame_manifest_sha256":hashlib.sha256((HERE/"multiview-v1"/SCENE/"manifest.json").read_bytes()).hexdigest(),
                 "limitation":"Removal test checks the old location, not universal absence of chairs.",
                 "frozen_unix":time.time()}
        with protocol.open("x") as f:
            json.dump(value,f,indent=2)
    setting=json.loads(protocol.read_bytes())
    if setting["threshold_iou"]!=.25 or setting["scene"]!=SCENE:
        raise ValueError("Frozen retrieval protocol mismatch")
    stage=HERE/"retrieval-holdout.json"
    def mark(text,**info):
        tmp=stage.with_suffix(".tmp")
        tmp.write_text(json.dumps(dict(stage=text, updated=time.time(),**info), indent=2))
        tmp.replace(stage)
    stamp=str(time.time_ns())
    run=HERE/"semantic-runs"/("retrieval-heldout-"+stamp)
    run.mkdir()
    mark("waiting_gpu1",output=str(run),scene=SCENE)
    stable=0
    while stable<2:
        spec=subprocess.check_output(["nvidia-smi","-i","1","--query-gpu=uuid,memory.free","--format=csv,noheader,nounits"],text=True)
        uuid,free=map(str.strip,spec.split(","))
        stable=stable+1 if int(free)>=14336 else 0
        if stable<2:time.sleep(15)
    gpu=dict(os.environ,CUDA_DEVICE_ORDER="PCI_BUS_ID",CUDA_VISIBLE_DEVICES=uuid,HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1")
    scene=HERE/"multiview-v1"/SCENE
    if hashlib.sha256((scene/"manifest.json").read_bytes()).hexdigest()!=setting["frame_manifest_sha256"]:
        raise ValueError("Changed registered observations")
    try:
        mark("running_native_mapping",scene=SCENE,output=str(run))
        with (run/"run.log").open("w") as log:
            subprocess.run([PY,"-u",str(HERE/"run_semantic_replay.py"),str(HERE/"official"),str(scene),str(run)],check=True,
                           stdout=log,stderr=subprocess.STDOUT,cwd=W,env=gpu)
        mark("native_clip_retrieval_check",output=str(run))
        cpu=dict(gpu,CUDA_VISIBLE_DEVICES="")
        result=run/"native-retrieval.json"
        with (run/"native-retrieval.log").open("w") as log:
            subprocess.run([PY,"-u",str(HERE/"audit_semantic_smoke.py"),str(run),str(scene),str(result)],check=True,
                           stdout=log,stderr=subprocess.STDOUT,cwd=W,env=cpu)
        predictions=json.loads(result.read_bytes())
        iou={key:predictions[key]["native_clip_query_winner"]["iou"] for key in ("initial","unchanged","removed")}
        passed=iou["initial"]>=.25 and iou["unchanged"]>=.25 and iou["removed"]<.25
        hard=json.loads((run/"semantic-result.json").read_text())["scorer"]["pass_target"]
        mark("passed_navigation_query" if passed else "failed_navigation_query",scene=SCENE,output=str(run),
             native_clip_iou=iou,original_hard_label_test_also_passed=hard)
    except Exception as exc:
        mark("technical_failure",scene=SCENE,output=str(run),error=repr(exc))
        raise


if __name__=="__main__":
    main()
