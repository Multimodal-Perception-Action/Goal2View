"""Validate the released tokenizer, CUDA operator and prompt buffers before model startup."""
from pathlib import Path
import torch
from transformers import AutoProcessor
from stop_actor import D,S,Vocabulary,load_config
from stopwatch.model.qwen import PromptBuilder
from ampere import verify_kernel

cfg = load_config(S/"configs/eval_hssdov.yaml")
v = Vocabulary(D/"data")
for role in ("perception","policy"):
    mc = getattr(cfg, role)
    processor = AutoProcessor.from_pretrained(D/"models"/("stopwatch-"+role+("-4b" if role=="perception" else "-2b")))
    p = PromptBuilder.__new__(PromptBuilder)
    p._initialize(mc, v, None, processor)
    print(role,p.visual_tokens_per_frame,len(p.semantic_names),processor.tokenizer.vocab_size,flush=True)
    if role == "policy":
        names=sorted(p.semantic_names,key=lambda n: len(p._encode(" | "+n)),reverse=True)[:16]
        distance=max(p.distance_labels,key=lambda n:len(p._encode(n)))
        t="Objects: "+" | ".join(names)+"\nGoal visible: false\nDistance: "+distance
        capacity=(mc.frame_window+1)*(p.visual_tokens_per_frame+32+len(p._encode(t))+8)+192+512
        print("policy KV cache GiB at bf16",capacity*28*2*8*128*2/(1024**3),flush=True)
verify_kernel(torch.device("cuda"))
print("PINNED PREFLIGHT PASS",torch.__version__,torch.cuda.get_device_name(),flush=True)

