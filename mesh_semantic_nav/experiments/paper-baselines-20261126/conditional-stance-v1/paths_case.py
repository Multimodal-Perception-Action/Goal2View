from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
ALWAYS = ROOT.parent / "near-route-stance-v1"
sys.path.insert(0, str(ALWAYS))
from paths_run import BASE, E, REPAIR, cohort, dump_csv, jobs, read_record, save, stored, store_record, validate_run


def record(ds, key):
    return ROOT / "episodes" / ds / (key + ".json.gz")

