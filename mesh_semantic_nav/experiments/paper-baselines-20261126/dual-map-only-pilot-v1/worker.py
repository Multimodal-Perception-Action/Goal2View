"""The only input on stdin is reset(category), act(x,y,z,yaw) or summary."""
from pathlib import Path
import sys
import json
import encodings.cp437
import io
import zipfile
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from map_policy import Travel, Policy


def main():
    folder = Path(sys.argv[1]).resolve()
    # Load standard-library codecs and numerical backends before closing file access.
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import dijkstra
    from scipy.spatial import cKDTree
    buf = io.BytesIO()
    np.savez_compressed(buf, example=np.array([1], dtype="i4"))
    buf.seek(0)
    with np.load(buf, allow_pickle=False) as example:
        assert example["example"][0] == 1
    dijkstra(csr_matrix([[0.,1.],[1.,0.]]), indices=0, return_predecessors=True)
    cKDTree([[0.,0.,0.]]).query([[0.,0.,0.]])
    seen = set()
    def guard(event, args):
        if event == "open" and isinstance(args[0], (str, bytes)):
            path = Path(args[0]).resolve()
            if path.parent == folder and path.suffix == ".npz":
                seen.add(path.name)
            else:
                raise PermissionError("non-map read in policy: "+str(path))
        if event in {"socket.connect","subprocess.Popen","os.system"}:
            raise PermissionError(event)
    sys.addaudithook(guard)
    graph = Travel(folder)
    actor = None
    for line in sys.stdin:
        cmd, *args = json.loads(line)
        if cmd == "reset" and len(args) == 1:
            actor = Policy(graph, args[0])
            reply = "ready"
        elif cmd == "act" and len(args) == 4:
            reply = actor.act(np.asarray(args[:3], dtype=float), args[3])
        elif cmd == "summary" and not args:
            reply = dict(reason=actor.reason or "step_limit", plans=actor.trace, stalls=actor.stalls,
                         checks=actor.checks, last_check=actor.last_check, map_files=sorted(seen))
        else:
            raise ValueError("unknown request")
        print(json.dumps(reply,allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
