"""Send anonymously issued CDN redirects to the private 106 runtime, without logging them."""
from concurrent.futures import ThreadPoolExecutor
import json
import subprocess
from full_transfer import HERE,REMOTE,resolve

def main():
    manifest=json.loads((HERE/"full-data-v1/assets-manifest.json").read_bytes())
    pairs=sorted({(r["lfs_sha256"],r["bytes"]) for r in manifest["files"] if r["lfs_sha256"]})
    batches=[pairs[i:i+100] for i in range(0,len(pairs),100)]
    with ThreadPoolExecutor(max_workers=4) as pool:
        urls={k:v for group in pool.map(resolve,batches) for k,v in group.items()}
    subprocess.run(["ssh","-T","-o","BatchMode=yes","lijingxuan@10.28.0.106",
        "/amax/lijingxuan/glmap-runtime/env/bin/python "+REMOTE+"/dual_map/server_transfer.py --accept-redirects"],
        input=json.dumps(urls).encode(),check=True)

if __name__=="__main__":main()
