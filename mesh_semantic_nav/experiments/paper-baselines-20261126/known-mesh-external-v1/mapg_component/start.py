from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
import batch
batch.ROOT=HERE
batch.METHODS=("mapg_near",)
batch.main(sys.argv[1])
