"""Check whether the real frozen chair is observable with the original DINO+SAM2 front end."""
import json
from pathlib import Path
import sys
import numpy as np
import torch
from dovsg.perception.models.mygroundingdinosam2 import MyGroundingDINOSAM2


def main(inputs,out):
    torch.set_num_threads(2)
    detector=MyGroundingDINOSAM2(box_threshold=.2,text_threshold=.2,device="cpu")
    vocabulary=["chair","table"]
    saved=[]
    for scene in sorted(inputs.iterdir()):
        if not (scene/"manifest.json").exists():continue
        dest=out/scene.name;dest.mkdir(parents=True,exist_ok=True)
        for path in sorted((scene/"initial").glob("*.npz")):
            with np.load(path,allow_pickle=False) as f:im=f["rgb"]
            with torch.inference_mode(): pred=detector.run(im,classes=vocabulary)
            ids=np.array([-1 if x is None else int(x) for x in pred.class_id],np.int32)
            masks=np.asarray(pred.mask,dtype=bool) if len(ids) else np.zeros((0,*im.shape[:2]),bool)
            output=dest/(path.stem+".npz")
            np.savez_compressed(output,class_ids=ids,masks=masks)
            saved.append((output,scene/"scorer-only"/("initial-"+path.stem+".npz")))
    rows=[]
    for predfile,reference in saved:
        with np.load(predfile,allow_pickle=False) as f:
            chairs=f["masks"][f["class_ids"]==0]
        with np.load(reference,allow_pickle=False) as f:target=f["previous_chair_pixels"]
        iou=[int((m&target).sum())/int((m|target).sum()) for m in chairs]
        rows.append(dict(scene=predfile.parent.name,view=predfile.stem,detected_chairs=len(chairs),best_iou=max(iou,default=0.)))
    output=dict(scope="published DINO+SAM2 with fixed class vocabulary, no RAM/CLIP instance association",
                vocabulary=vocabulary,threshold=.5,views=rows)
    (out/"result.json").write_text(json.dumps(output,indent=2))
    print(json.dumps(rows,indent=2))


if __name__=="__main__":main(*(Path(arg) for arg in sys.argv[1:]))
