"""Resolve imports of salesforce-lavis 1.0.2 in its isolated overlay."""
import os
import re
import subprocess
from pathlib import Path
D=Path(__file__).resolve().parent
R=Path("/amax/lijingxuan/glmap-runtime")
N=R/"native-navigation-cohort-v1/vlfm-belief"
allowed={
 "einops":"einops==0.8.1","portalocker":"portalocker","transformers":"transformers==4.26.0",
 "ujson":"ujson","msgpack":"msgpack","Levenshtein":"Levenshtein","joblib":"joblib","pysbd":"pysbd",
 "ruamel":"ruamel.yaml==0.17.40","text_unidecode":"text-unidecode","huggingface_hub":"huggingface-hub","pyreadline":"pyreadline3",
 "sacrebleu":"sacrebleu","rouge_score":"rouge-score","textblob":"textblob","pyarrow":"pyarrow==16.1.0",
 "antlr4":"antlr4-python3-runtime==4.9.3","setproctitle":"setproctitle","basicsr":"basicsr==1.4.2",
 "mypy_extensions":"mypy-extensions","pyphen":"pyphen","yacs":"yacs","omegaconf":"omegaconf==2.3.0",
 "python_magic":"python-magic","magic":"python-magic","spacy":"spacy==3.7.5","spacy_legacy":"spacy-legacy",
 "spacy_loggers":"spacy-loggers","thinc":"thinc==8.2.5","murmurhash":"murmurhash","cymem":"cymem",
 "preshed":"preshed","wasabi":"wasabi","srsly":"srsly","catalogue":"catalogue","confection":"confection",
 "weasel":"weasel==0.4.1","blis":"blis==0.7.11","typer":"typer==0.12.5","cloudpathlib":"cloudpathlib==0.18.1",
 "langcodes":"langcodes==3.4.0","smart_open":"smart-open==7.0.5","wrapt":"wrapt","language_data":"language-data",
 "marisa_trie":"marisa-trie","shellingham":"shellingham","antialiased_cnns":"antialiased-cnns",
 "gdown":"gdown","validators":"validators","streamlit":"streamlit==1.31.1","filelock":"filelock","ftfy":"ftfy",
 "anyascii":"anyascii","unidecode":"Unidecode","tensorboardX":"tensorboardX","av":"av==12.3.0",
 "audioread":"audioread","torchaudio":"torchaudio==2.5.0","wheel":"wheel","IPython":"ipython==8.18.1",
 "matplotlib":"matplotlib==3.7.5","fvcore":"fvcore","torchsde":"torchsde","isort":"isort",
 "pandas":"pandas==2.2.3","packaging":"packaging","decord":"decord","diffusers":"diffusers==0.16.0",
 "moviepy":"moviepy==1.0.3","iopath":"iopath","yaml":"pyyaml","regex":"regex","easydict":"easydict",
 "yaml_env_tag":"pyyaml-env-tag","pycocoevalcap":"pycocoevalcap","cv2":"opencv-python-headless==4.5.5.64",
 "nltk":"nltk","plotly":"plotly","safetensors":"safetensors","pooch":"pooch","magic_pdf":"magic-pdf",
 "skimage":"scikit-image==0.22.0","jsonlines":"jsonlines","imageio":"imageio","num2words":"num2words",
 "deprecation":"deprecation","hydra":"hydra-core","tiktoken":"tiktoken","omegaconf":"omegaconf==2.3.0",
 "pydantic":"pydantic<2","tenacity":"tenacity","attrs":"attrs","pathvalidate":"pathvalidate","soundfile":"soundfile",
 "rich":"rich","pendulum":"pendulum","loguru":"loguru","narwhals":"narwhals","nvidia":"nvidia-cuda-runtime-cu12"
}
seen=set()
for step in range(40):
 p=subprocess.run(["bash",str(D/"lane.sh"),"VLFM",str(D/"verify_itm.py")],capture_output=True,text=True,
                  env=dict(os.environ,VLFM_ITM_SERVICE="1"))
 print(p.stdout,p.stderr[-6000:],flush=True)
 if p.returncode==0: break
 match=re.search(r"""No module named ['"]([\w\.]+)['"]""",p.stderr)
 if not match: raise SystemExit("Nondependency exception, see traceback")
 name=match[1].split(".")[0]
 if name not in allowed or name in seen: raise SystemExit("Inspect dependency: "+name)
 seen.add(name)
 subprocess.run([str(R/"env/bin/python"),"-m","pip","install","--no-deps","--upgrade","--target",str(N/"vision"),
                 "-i","https://pypi.org/simple","--cache-dir",str(N/"pip-cache"),allowed[name]],check=True)
else: raise SystemExit("Import limit reached")
