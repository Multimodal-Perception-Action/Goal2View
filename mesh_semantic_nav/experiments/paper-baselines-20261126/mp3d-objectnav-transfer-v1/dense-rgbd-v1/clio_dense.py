"""Use pinned Clio-batch and its frozen CPU text model. Accelerate image crops at float32."""
from layout import *
import sys
src=PREVIOUS/'clio-batch/hssd_clio.py'
code=src.read_text()
def replace_once(a,b):
    global code
    assert code.count(a)==1,a
    code=code.replace(a,b)
replace_once('os.environ["CUDA_VISIBLE_DEVICES"] = ""','pass')
# The original ClipHandler and cluster calls continue to receive the original CPU model.
replace_once('embeddings = []','import copy\n    visual = copy.deepcopy(encoder.visual).to("cuda").eval()\n    torch.backends.cuda.matmul.allow_tf32 = False\n    torch.backends.cudnn.allow_tf32 = False\n    embeddings = []')
replace_once('encoder.encode_image(torch.stack(crops[i:i+2]))','visual(torch.stack(crops[i:i+2]).to("cuda"))')
replace_once('MP3D annotated instance masks','MP3D depth-registered dense anonymous masks')
exec(compile(code,str(src),'exec'),dict(__name__='__main__',__file__=str(src)))

