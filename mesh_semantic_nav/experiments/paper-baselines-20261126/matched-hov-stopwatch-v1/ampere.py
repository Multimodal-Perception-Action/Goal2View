"""Single-slot adaptation of the public StopWatch rollout for Ampere.

Keep the original prompt, trie, KV cache and action head. SDPA replaces the FA4
attention kernel only. Decode attends through the current write cursor, never
the unused suffix of the preallocated cache. Multi-slot packed layouts are
deliberately rejected because this adapter does not implement paged batches.
"""
from unittest.mock import patch
import torch
from contextlib import contextmanager
from torch.nn import functional as F
from torch.nn.attention.bias import causal_lower_right

def append_policy_cache(layer, key, value, *args, **kwargs):
    """Allocate only occupied single-slot KV pages; keep exact original key/value tensors."""
    store=layer.store
    if layer.row!=0 or store.num_envs!=1:
        raise ValueError("expected one policy cache row")
    start=store.lengths[0]
    end=start+key.size(2)
    if end>store.capacity:
        raise ValueError("original policy context capacity exceeded")
    i=layer.layer
    old=store.keys.get(i)
    if old is None or old.size(2)<end:
        capacity=min(store.capacity,((end+511)//512)*512)
        shape=(1,key.size(1),capacity,key.size(3))
        k=key.new_empty(shape)
        v=value.new_empty(shape)
        if start:
            k[:,:,:start].copy_(old[:,:,:start])
            v[:,:,:start].copy_(store.values[i][:,:,:start])
        store.keys[i],store.values[i]=k,v
    store.keys[i][:,:,start:end].copy_(key)
    store.values[i][:,:,start:end].copy_(value)
    return store.keys[i][:,:,:end],store.values[i][:,:,:end]

@contextmanager
def incremental_policy_cache():
    from stopwatch.model import rollout
    with patch.object(rollout._RowWrite,"update",append_policy_cache):
        yield

def chunked_patches(frames,config):
    """Apply the release's independent RGB preprocessing in small frame batches."""
    from stopwatch.model.qwen import patchify_images
    if len(frames)<=4:
        return patchify_images(frames,config)
    gh,gw=config.image_height//16,config.image_width//16
    patches=torch.empty((len(frames)*gh*gw,1536),device=frames.device,dtype=torch.float32)
    grids=torch.empty((len(frames),3),device=frames.device,dtype=torch.long)
    for start in range(0,len(frames),4):
        part,grid=patchify_images(frames[start:start+4],config)
        end=start+len(grid)
        patches[start*gh*gw:end*gh*gw].copy_(part)
        grids[start:end].copy_(grid)
    return patches,grids

@contextmanager
def bounded_image_preprocessing():
    from stopwatch.model import rollout
    with patch.object(rollout,"patchify_images",chunked_patches):
        yield


def attention(module, query, key, value, attention_mask, dropout=0., scaling=None, is_causal=None, **kwargs):
    if query.shape[0]!=1 or dropout:
        raise ValueError("expected one evaluation slot")
    nq,nk=query.size(2),key.size(2)
    context=getattr(module,"_rollout_context",None)
    mask=None
    causal=False
    if context is not None:
        if nq!=1 or not hasattr(context,"cursor"):
            raise ValueError("unsupported batched KV layout")
        mask=torch.arange(nk,device=query.device).view(1,1,1,-1)<=context.cursor.view(1,1,1,1)
    elif nq==nk:
        causal=nq>1
    elif nq>1:
        mask=causal_lower_right(nq,nk)
    # The one-slot release sends all-valid token arrays; masks only remove a
    # padded batch in the multi-slot implementation, which is not used here.
    if attention_mask is not None and attention_mask.ndim!=2:
        raise ValueError("unexpected attention mask")
    result=F.scaled_dot_product_attention(query,key,value,attn_mask=mask,is_causal=causal,
                                           scale=scaling,enable_gqa=query.size(1)!=key.size(1))
    return result.transpose(1,2).contiguous(),None


def load(config, vocabulary, checkpoint, device, tokens):
    from stopwatch.model import rollout as impl
    from stopwatch.model.qwen import QwenNTP
    from transformers import AutoModelForImageTextToText
    original=AutoModelForImageTextToText.from_pretrained
    def sdpa(*args,**kw):
        if kw.get("attn_implementation")!="flash_attention_4":
            raise ValueError("unexpected upstream attention backend")
        kw["attn_implementation"]="sdpa"
        return original(*args,**kw)
    with patch.object(AutoModelForImageTextToText,"from_pretrained",sdpa):
        model=QwenNTP(config,vocabulary,checkpoint=checkpoint).to(device).eval()
    # The original constructor registers the supplied function on this model.
    with patch.object(impl,"_rollout_attention",attention),patch.object(impl,"_deterministic_fa4",lambda: None):
        return impl.Rollout(model,num_environments=1,max_new_tokens=tokens)


def verify_kernel(device):
    from types import SimpleNamespace
    torch.manual_seed(606)
    for nq,nk,used in [(5,5,None),(3,8,None),(1,13,6)]:
        q=torch.randn(1,4,nq,64,device=device,dtype=torch.bfloat16)
        k=torch.randn(1,2,nk,64,device=device,dtype=torch.bfloat16)
        v=torch.randn_like(k)
        ctx=None if used is None else SimpleNamespace(cursor=torch.tensor([used-1],device=device))
        actual,_=attention(SimpleNamespace(_rollout_context=ctx),q,k,v,None)
        logits=q.float()@k.float().repeat_interleave(2,dim=1).transpose(-2,-1)/8
        end=torch.arange(nq,device=device)+(nk-nq if used is None else used-1)
        logits.masked_fill_(torch.arange(nk,device=device)[None,:]>end[:,None],-torch.inf)
        expected=(logits.softmax(-1)@v.float().repeat_interleave(2,dim=1)).transpose(1,2)
        torch.testing.assert_close(actual.float(),expected,atol=.025,rtol=.025)

if __name__=="__main__":
    verify_kernel(torch.device("cuda"))
    print("PASS: causal prefill, append and padded-cache single-token decode", torch.__version__, torch.cuda.get_device_name())

