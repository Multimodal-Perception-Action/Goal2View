"""Actual two-model online policy process; no episode scores or viewpoints enter this process."""
import json
import os
from pathlib import Path
import socket
import sys
import time
from dataclasses import replace

D=Path(__file__).resolve().parent
S=D/"stopwatch-main"
sys.path.insert(0,str(S))
import numpy as np
import torch
from stopwatch.config import load_config
from stopwatch.data.vocab import Vocabulary
from stopwatch.eval.env import batch_observations
from stopwatch.eval.perception import PerceptionProvider, StuckRecovery
from ampere import bounded_image_preprocessing, incremental_policy_cache, load, verify_kernel

def main():
    device=torch.device("cuda",0)
    policy_device=torch.device("cuda",1 if torch.cuda.device_count()>1 else 0)
    verify_kernel(device)
    cfg=replace(load_config(S/"configs/eval_hssdov.yaml"),num_environments=1)
    vocab=Vocabulary(D/"data")
    models=D/"models"
    fast=Path(os.environ["W"])/"matched-stopwatch-models"
    if (fast/"release.json").is_file():
        revisions=json.loads((fast/"release.json").read_text())
        if all(revisions.get(n)==json.loads((models/n/"_pinned.json").read_text())["sha"]
               for n in ("stopwatch-policy-2b","stopwatch-perception-4b")):
            models=fast
    with torch.cuda.device(device):
        perception=load(cfg.perception,vocab,models/"stopwatch-perception-4b",device,cfg.perception_max_new_tokens)
    with torch.cuda.device(policy_device):
        policy=load(cfg.policy,vocab,models/"stopwatch-policy-2b",policy_device,192)
    provider=PerceptionProvider(perception,vocab,cfg,target=device)
    peer=socket.socket(fileno=int(sys.argv[1]))
    stream=peer.makefile("rwb")
    def send(row):
        stream.write(json.dumps(row).encode()+b"\n")
        stream.flush()
    send({"ready":True,"backend":"single-slot bf16 SDPA"})
    recover=None
    for line in stream:
        msg=json.loads(line)
        if msg["type"]=="end":
            break
        if msg["type"]=="reset":
            category=msg["category"].replace("_"," ")
            goal={"potted plant":"plant"}.get(category,category)
            # Publisher aliases explicitly matched against the released class directory.
            if goal not in vocab.categories:
                members=[name for name,pool in zip(vocab.categories,vocab.member_pools) if goal in pool]
                if len(members)!=1:
                    raise ValueError((goal,members))
                canonical=members[0]
            else:
                canonical=goal
            accepted=frozenset(vocab.accepted_class_ids(vocab.categories.index(canonical)))
            perception.reset()
            policy.reset()
            recover=StuckRecovery()
            prev=0
            step=0
            send({"canonical":canonical})
            continue
        assert msg["type"]=="rgb" and recover is not None
        if step:
            recover.observe(prev,[0,0,0],[msg["displacement"],0,0],forced=forced)
        pixels=stream.read(360*640*3)
        if len(pixels)!=360*640*3:
            raise EOFError("incomplete RGB")
        obs={"rgb":np.frombuffer(pixels,np.uint8).reshape(360,640,3),
             "goal_name":goal,"goal_class_ids":accepted,"objectgoal":np.zeros(1,np.int64)}
        pa=torch.tensor([[prev]],device=device)
        mask=torch.tensor([[float(step>0)]],device=device)
        tic=time.perf_counter()
        with torch.inference_mode(),torch.cuda.device(device),bounded_image_preprocessing():
            features=provider.provide_observations([obs],pa,mask,active_indices=[0])
        with torch.inference_mode(),torch.cuda.device(policy_device),incremental_policy_cache():
            # Both networks consume the same host action and reset flag. Materialize
            # these small scalars locally on each card without a peer-to-peer copy.
            previous=torch.tensor([[prev]],dtype=torch.long,device=policy_device)
            active_mask=torch.tensor([[float(step>0)]],device=policy_device)
            if not 0<=prev<4 or previous.item()!=prev or bool(active_mask.item())!=(step>0):
                raise ValueError(("action history transfer",step,prev,previous.item(),active_mask.item()))
            pred=policy.step(batch_observations(features,policy_device),previous,active_mask,active_indices=[0])
            if pred.shape!=(1,4) or not torch.isfinite(pred).all().item():
                raise ValueError(("invalid policy logits",step,pred))
            proposed=int(pred[0].argmax().item())
        action=recover.action(proposed)
        forced=recover.turns_remaining>0 and proposed!=0
        send(dict(action=action,proposed=proposed,text=perception.predictions[0],
                  seconds=time.perf_counter()-tic))
        step+=1
        prev=action
    stream.close()
    peer.close()
if __name__=="__main__":main()

