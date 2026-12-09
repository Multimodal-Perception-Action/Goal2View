"""Diagnostic counterfactuals. In each copy of the scene, toggle only the bed collision mesh."""
import json
from pathlib import Path
import shutil
import os

def main():
    e=Path(os.environ["E"]);d=e/"dual_map/topology-diagnostics/102344094"
    scratch=Path(os.environ["W"])/"topology-diagnostics/102344094"
    name="e91f9db75c0e3679b4bdd1d012ceb0819bb287f5"
    rel=Path("objects/e")/(name+".object_config.json")
    for base, label, use_proxy in [("v025-native","025-bed-render",False),("v024-native","024-bed-collider",True)]:
        root=d/base;out=scratch/label
        for src in root.rglob("*"):
            if not src.is_file():continue
            path=src.relative_to(root);dest=out/path;dest.parent.mkdir(exist_ok=True,parents=True)
            if path!=rel:
                if not dest.exists():dest.symlink_to(src)
            else:
                cfg=json.loads(src.read_bytes())
                if use_proxy:cfg["collision_asset"]=name+".collider.glb"
                else:cfg.pop("collision_asset")
                dest.write_text(json.dumps(cfg))
        if use_proxy:
            proxy_rel=rel.with_name(name+".collider.glb")
            if not (out/proxy_rel).exists():(out/proxy_rel).symlink_to(d/"v025-native"/proxy_rel)
        print(out,flush=True)

if __name__=="__main__":main()
