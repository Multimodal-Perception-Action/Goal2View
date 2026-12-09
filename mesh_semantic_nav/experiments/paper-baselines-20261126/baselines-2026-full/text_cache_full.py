"""Extend the existing exact SigLIP cache to all frozen MP3D/HSSD labels."""
import json,pickle
from pathlib import Path
ROOT=Path(__file__).resolve().parent
import ovseg_preflight
import torch,open_clip
from open_clip.tokenizer import HFTokenizer
from safetensors.torch import load_file
torch.set_num_threads(2)
with (ROOT/'sources/OVSegDT/data/text_embeddings/siglip.pkl').open('rb') as f:cache=pickle.load(f)
manifest=json.loads((ROOT/'full-manifest.json').read_text())
categories=sorted(set(sum(manifest['categories'].values(),[])))
new=[c for c in categories if c not in cache]
weights=ROOT/'weights/siglip'
model=open_clip.create_model('ViT-B-16-SigLIP-256',pretrained=None)
model.load_state_dict(load_file(str(weights/'open_clip_model.safetensors')),strict=True)
model=model.eval().to('cuda:0')
tokenizer=HFTokenizer(str(weights),context_length=64,clean='canonicalize')
with torch.inference_mode():vectors=model.encode_text(tokenizer(new,context_length=64).to('cuda:0')).float().cpu().numpy()
assert vectors.shape==(len(new),768)
cache.update(dict(zip(new,vectors)))
with (ROOT/'text_embeddings_full.pkl').open('wb') as f:pickle.dump(cache,f)
print('FULL_TEXT_CACHE_READY',categories,flush=True)
