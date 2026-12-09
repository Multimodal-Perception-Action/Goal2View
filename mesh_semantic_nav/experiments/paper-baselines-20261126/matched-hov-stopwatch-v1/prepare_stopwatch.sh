#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
here=$(pwd)
r=/amax/lijingxuan/glmap-runtime
venv=$r/hssd-paired-20261126/matched-stopwatch-py312
/usr/bin/python3.12 -m venv --without-pip "$venv"
mkdir -p data/vocab
for name in semantic_540.json goal_vocabulary.json within_class_members.json class_visibility_thresholds.json; do
  curl -fLsS --max-time 35 --retry 2 -o "data/vocab/$name.part" "https://hf-mirror.com/datasets/Amazon-FAR/stopwatch-data/resolve/main/vocab/$name"
  /usr/bin/python3.12 -m json.tool "data/vocab/$name.part" > /dev/null
  mv "data/vocab/$name.part" "data/vocab/$name"
done
sha256sum data/vocab/*.json > vocab.sha256
"$r/env/bin/python" -m pip --python "$venv/bin/python" install --index-url https://pypi.org/simple --retries 1 --timeout 12 torch==2.14.1 torchvision==0.29.1 transformers==5.18.0 pyyaml pillow
"$venv/bin/python" -c 'import torch,transformers,torchvision; print(torch.__version__,torchvision.__version__,transformers.__version__,torch.cuda.get_device_name(0))'

