from stop_actor import torch
from stopwatch.model.rollout import _Store, _RowWrite
from ampere import append_policy_cache
torch.manual_seed(161)
device=torch.device("cuda")
original,incremental=[_Store(1,2048,1) for _ in range(2)]
a,b=_RowWrite(original,0,0),_RowWrite(incremental,0,0)
for start,n in ((0,110),(96,130),(209,330),(508,9),(511,521),(997,80)):
    original.lengths[0]=incremental.lengths[0]=start
    kv=[torch.randn(1,8,n,128,device=device,dtype=torch.bfloat16) for _ in range(2)]
    full=a.update(*kv)
    used=append_policy_cache(b,*kv)
    for x,y in zip(full,used):
        assert torch.equal(x,y)
print("PASS byte-exact cached keys and values across growth, overwrite and page boundaries")

