from stop_actor import D,S,load_config,torch
from stopwatch.model.qwen import patchify_images
from ampere import chunked_patches
cfg=load_config(S/"configs/eval_hssdov.yaml")
rng=torch.Generator(device="cuda").manual_seed(161)
for n in (1,4,5,7,12,33):
    frames=torch.randint(0,256,(n,360,640,3),generator=rng,device="cuda",dtype=torch.uint8)
    a=patchify_images(frames,cfg.perception)
    b=chunked_patches(frames,cfg.perception)
    assert all(torch.equal(x,y) for x,y in zip(a,b)),n
print("PASS byte-exact original RGB patches and grids across six window sizes")

