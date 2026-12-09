"""Load the published 2B policy on the target GPU. Produces no episode scores."""
from stop_actor import D, S, load, load_config, torch, Vocabulary
device=torch.device("cuda",0)
cfg=load_config(S/"configs/eval_hssdov.yaml")
assert (D/"models/stopwatch-policy-2b/model.safetensors").is_file()
with torch.cuda.device(device):
    actor=load(cfg.policy,Vocabulary(D/"data"),D/"models/stopwatch-policy-2b",device,192)
    print("PUBLISHED_POLICY_LOADED",torch.cuda.memory_allocated(device),next(actor.model.qwen.parameters()).dtype,flush=True)

