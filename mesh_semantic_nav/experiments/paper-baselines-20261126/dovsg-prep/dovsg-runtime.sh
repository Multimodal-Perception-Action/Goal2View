# Source from bash. Keep all additions in this reproduction's directories.
export DOVSG_E=/storage/users/lijingxuan/mesh-semantic-nav/experiments/paper-baselines-20261126/dovsg-prep
export DOVSG_W=/amax/lijingxuan/glmap-runtime/dovsg-hssd-20261126
export DOVSG_PY=/amax/lijingxuan/glmap-runtime/hovsg-reproduction-20261110/env/bin/python
export PATH="$DOVSG_W/graphviz/prefix/usr/bin:$PATH"
export GVBINDIR="$DOVSG_W/graphviz/prefix/usr/lib/x86_64-linux-gnu/graphviz"
export LD_LIBRARY_PATH="$DOVSG_W/graphviz/prefix/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}"
export TORCH_HOME="$DOVSG_W/torch"
export PYTHONPATH="$DOVSG_W/pydeps:$DOVSG_W/pinned-source/recognize-anything:$DOVSG_W/pinned-source/LightGlue:$DOVSG_W/pinned-source/segment-anything-2:$DOVSG_E/official:/amax/lijingxuan/glmap-runtime/hssd-paired-20261126/src/CLIP-40f5484c1c74edd83cb9cf687c6ab92b28d8b656:${PYTHONPATH:-}"
export MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
