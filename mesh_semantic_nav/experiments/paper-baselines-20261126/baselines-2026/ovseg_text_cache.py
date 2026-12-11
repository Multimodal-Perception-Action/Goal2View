"""Generate target-category embeddings with the authors' exact SigLIP text encoder."""
import json, pickle, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
import ovseg_preflight
import torch
import open_clip
from open_clip.tokenizer import HFTokenizer
from safetensors.torch import load_file
torch.set_num_threads(2)
weights=ROOT/'weights/siglip'
model=open_clip.create_model('ViT-B-16-SigLIP-256',pretrained=None)
model.load_state_dict(load_file(str(weights/'open_clip_model.safetensors')),strict=True)
model=model.eval().to('cuda:0')
tokenizer=HFTokenizer(str(weights),context_length=64,clean='canonicalize')
manifest=json.loads((ROOT.parent/'fresh-evaluation-20261201/fresh-frozen.json').read_bytes())
categories=sorted(set(row['category'] for row in manifest['entries']))
tokens=tokenizer(categories,context_length=64).to('cuda:0')
with torch.inference_mode():
    vectors=model.encode_text(tokens).float().cpu().numpy()
assert vectors.shape==(len(categories),768)
dest=ROOT/'sources/OVSegDT/data/text_embeddings/siglip.pkl'
dest.parent.mkdir(parents=True,exist_ok=True)
with dest.open('wb') as f:pickle.dump(dict(zip(categories,vectors)),f)
print('TEXT_CACHE_READY',categories,flush=True)
