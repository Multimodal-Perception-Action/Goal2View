from concurrent.futures import ThreadPoolExecutor
import requests
targets=["blip2_pretrained.pth","eva_vit_g.pth","bert-base-uncased","BLIP2-Pretrain"]
def query(s):
 for u in ["https://huggingface.co/api/quicksearch?q="+s,"https://hf-mirror.com/api/models?limit=50&search="+s]:
  try:
   r=requests.get(u,timeout=8)
   print(s,r.status_code,r.text[:1700],flush=True)
  except Exception as e: print(s,str(e),flush=True)
with ThreadPoolExecutor(max_workers=4) as pool: list(pool.map(query, targets))
