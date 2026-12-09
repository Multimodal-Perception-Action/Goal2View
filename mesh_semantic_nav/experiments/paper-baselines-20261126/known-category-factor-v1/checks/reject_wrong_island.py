"""Complete a scene when Habitat 0.2.5 returns a stand outside the requested island."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from run_factor import run
from sampling import original_functions

def main(ds,scene,phase):
    source=original_functions()
    original=source["unoccluded_navmesh_snap"]
    counts=Counter(); rejected=[]
    def valid_snap(pos,height,pathfinder,sim,**kwargs):
        result=original(pos,height,pathfinder,sim,**kwargs)
        if result is None:return None
        arr=np.asarray(result,dtype="f4")
        expected=kwargs["island_id"]
        found=int(pathfinder.get_island(arr)) if np.isfinite(arr).all() else None
        if found==expected:return result
        counts[(expected,found)]+=1
        rejected.append(dict(expected=expected,found=found,target_owner=int(kwargs["target_object_ids"][0]),
                             target_anchor=np.asarray(pos).tolist(),returned=arr.tolist()))
        return None
    source["unoccluded_navmesh_snap"]=valid_snap
    try:run(ds,scene,phase)
    finally:
        audit=dict(dataset=ds,scene=scene,rule="Discard candidates failing the existing finite/start-island predicate",
                   sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),discarded=rejected)
        (ROOT/"readout"/(ds+"-"+scene+"-island-rejections.json")).write_text(json.dumps(audit,indent=2)+"\n")
        print("rejected by island",dict(counts),flush=True)
if __name__=="__main__":main(*sys.argv[1:])

