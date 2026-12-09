"""Restore exactly the historical manifest, reusing only content-identical files."""
import argparse,hashlib,json,shutil,tarfile
from pathlib import Path

def main():
    p=argparse.ArgumentParser();p.add_argument("manifest",type=Path);p.add_argument("base",type=Path);p.add_argument("diff",type=Path);p.add_argument("out",type=Path);args=p.parse_args()
    with tarfile.open(args.diff) as tar:
        diff={m.name:m for m in tar if m.isfile()}
        for r in json.loads(args.manifest.read_bytes())["files"]:
            path=r["path"];dest=args.out/path;dest.parent.mkdir(parents=True,exist_ok=True)
            if path in diff:
                with tar.extractfile(diff[path]) as source,dest.open("wb") as out:shutil.copyfileobj(source,out)
            else:
                shutil.copyfile(args.base/path,dest)
            if dest.stat().st_size!=r["bytes"] or hashlib.sha256(dest.read_bytes()).hexdigest()!=r["sha256"]:raise ValueError(path)
if __name__=="__main__":main()
