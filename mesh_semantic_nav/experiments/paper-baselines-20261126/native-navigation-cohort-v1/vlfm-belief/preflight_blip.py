"""Validate tokenizer, QFormer config and original bound cache paths without a dummy image or surrogate model."""
from pathlib import Path
import os
from transformers import BertConfig,BertTokenizer
from lavis.models import load_model_and_preprocess
from timm.models.hub import get_cache_dir
cached=Path(get_cache_dir())
original=Path(os.environ["N"])/"weights"
for name in ("eva_vit_g.pth","blip2_pretrained.pth"):
 assert (cached/name).resolve()==(original/name).resolve()
tok=BertTokenizer.from_pretrained("bert-base-uncased",local_files_only=True)
conf=BertConfig.from_pretrained("bert-base-uncased",local_files_only=True)
print("vocabulary",len(tok),"hidden",conf.hidden_size,"cache",cached,flush=True)
