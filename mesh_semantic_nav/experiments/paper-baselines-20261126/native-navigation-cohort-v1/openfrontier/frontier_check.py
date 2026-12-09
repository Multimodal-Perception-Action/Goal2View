"""Inference of the published FrontierNet weights on frozen first observations only."""
import sys, os, hashlib
from pathlib import Path
import numpy as np
import torch
from cohort_io import HERE, scene_env, keys, reset, store
import habitat

W = Path("/amax/lijingxuan/glmap-runtime/native-navigation-cohort-v1/openfrontier")
repo = W / "OpenFrontier-main"
os.chdir(repo)
sys.path.insert(0, str(repo))
from frontier.model.unet import TwoHeadUnet
from frontier.model.predict import predict_from_img

model = TwoHeadUnet(classes=11, in_channels=4, regression_downsample_factor=1.0, encoder_weights=None)
weights = W / "assets/rgbd_11cls.pth"
model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True), strict=True)
device = torch.device("cuda:0")
model = model.to(device).eval()
rows = []
for dataset in ("mp3d", "hssd"):
    scene, ids = next(iter(keys(dataset, "pilot").items()))
    cfg, ds = scene_env(dataset, scene, ids[:1], 0)
    with habitat.Env(config=cfg, dataset=ds) as env:
        key, obs = reset(env, ds.episodes[0], scene)
        img = obs["rgb"][:, :, :3]
        depth = obs["depth"].squeeze(-1)
        with torch.inference_mode():
            out = predict_from_img(model, img, depth, device, use_depth=True, input_img_size=[320, 320])
        heads = []
        for tensor in out if isinstance(out, (tuple, list)) else (out,):
            values = tensor.detach().float().cpu().numpy()
            assert np.isfinite(values).all()
            heads.append(dict(shape=list(values.shape), min=float(values.min()),max=float(values.max()),
                              sha256=hashlib.sha256(values.tobytes()).hexdigest()))
        rows.append(dict(dataset=dataset, key=key, outputs=heads))
        store(HERE/"frontiernet-sensor-check.json", dict(strict_load=True, records=rows, completed_policy_runs=0))
        print("frontiernet",dataset,key,heads,flush=True)
