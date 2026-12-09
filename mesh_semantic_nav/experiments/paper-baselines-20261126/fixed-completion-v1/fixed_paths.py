import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
E=ROOT.parent
SOURCE=E/"known-mesh-external-v1"
CROSS=E/"pool-planner-cross-v1"
REPAIR=E/"endpoint-execution-replay-v1"
STANCE=E/"near-route-stance-v1"
CONDITIONAL=E/"conditional-stance-v1"
sys.path[:0]=[str(CONDITIONAL),str(STANCE),str(REPAIR),str(CROSS),str(SOURCE)]
from common import manifest, save, sha, validate_run
from io_data import dump_csv, stored, store_record
GROUPS=("wide/ok_robot","wide/bim_view","wide/mapg","wide/visibility","wide/conditional",
        "geometry/mapg","geometry/visibility","dual/mapg","dual/visibility")
def record(ds,key):
    return ROOT/"episodes"/ds/(key+".json.gz")

