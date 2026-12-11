# Activate the experiment's overlay without modifying existing environments.
R=/amax/lijingxuan/glmap-runtime
W=$R/hssd-paired-20261126
E=/storage/users/lijingxuan/mesh-semantic-nav/experiments/paper-baselines-20261126
RELEASE=/storage/users/lijingxuan/mesh-semantic-nav/datasets/navigation-benchmarks-20261125
S=$W/sim025/lib/python3.9/site-packages
L=$W/src/habitat-lab-0.2.5
CLIP=$W/src/CLIP-40f5484c1c74edd83cb9cf687c6ab92b28d8b656
PY=$R/env/bin/python
export R W E RELEASE S L CLIP PY
export PYTHONPATH=$S/habitat_sim-0.2.5-py3.9-linux-x86_64.egg:$S:$L/habitat-lab:$L/habitat-baselines:$CLIP:$W/deps:$E
export LD_LIBRARY_PATH=$R/env/lib:${LD_LIBRARY_PATH:-}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export MAGNUM_LOG=quiet HABITAT_SIM_LOG=quiet PYTHONDONTWRITEBYTECODE=1
