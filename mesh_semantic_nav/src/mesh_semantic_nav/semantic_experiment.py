"""Real-API experiment accounting and scorer-side semantic metrics.

No test labels are passed into the language client. Existing global ledger is
preserved; the user removed the USD 5 task ceiling on 2026-11-13. Calls remain
bounded by a fixed task manifest, timeouts, and bounded Agent rounds/tools.
"""
from dataclasses import asdict
from pathlib import Path
import json, math, os, time
import numpy as np
import requests
from .language import BudgetLedger, GPTClient, language_catalog, verify_frozen_frame
from .types import digest


class AuthorizedExperimentLedger(BudgetLedger):
    def __init__(self, path):
        super().__init__(path, limit=math.inf)

    def summary(self):
        result=super().summary()
        result['limit_usd']=None
        result['authorization']='User removed task USD ceiling on 2026-11-13; same historical ledger retained'
        return result


class TrackedGPTClient(GPTClient):
    def __init__(self,directory,ledger,config,namespace):
        super().__init__(directory,ledger,config)
        self.namespace=namespace;self.events=[]

    def request(self,messages,cache_context,max_output=1024,tools=None,tool_choice='auto'):
        attempts=self.config.get('max_transport_attempts',1)
        if type(attempts) is not int or not 1<=attempts<=3:raise ValueError('Transport attempts must be between one and three')
        for attempt in range(attempts):
            try:return self._request_attempt(messages,cache_context,max_output,tools,tool_choice)
            except (requests.exceptions.ConnectionError,requests.exceptions.Timeout):
                # Only transport failures retry; every reservation/error remains in
                # the shared ledger. Wrong answers and HTTP errors never retry here.
                if attempt+1==attempts:raise
                time.sleep(.5*(attempt+1))

    def _request_attempt(self,messages,cache_context,max_output,tools,tool_choice):
        context=dict(cache_context,experiment_namespace=self.namespace)
        began=time.perf_counter()
        try:
            payload,cached=super().request(messages,context,max_output,tools,tool_choice)
            usage=payload.get('usage',{})
            rates=self.config['rates']
            estimated=(usage.get('prompt_tokens',0)*rates['input_per_million']+
                       usage.get('completion_tokens',0)*rates['output_per_million'])/1e6
            self.events.append({'cached':cached,'elapsed_s':time.perf_counter()-began,'usage':usage,
                                'incremental_estimated_cost_usd':0. if cached else estimated,
                                'request_digest':digest({'messages':messages,'context':context,'tools':tools}),
                                'response_id':payload.get('id'),'model':payload.get('model'),'status':'ok'})
            return payload,cached
        except BaseException as exc:
            self.events.append({'status':'error','error_type':type(exc).__name__,
                                'elapsed_s':time.perf_counter()-began})
            raise


def single_parse(client,text,bundle,frame,geometry=None):
    from .semantic_tools import checked_semantic_intent, SEMANTIC_SYSTEM_PROMPT
    data={'instruction':text,'catalog':language_catalog(bundle),
          'reference_frame':{k:frame[k] for k in ['kind','yaw'] if k in frame}}
    response,cached=client.request([{'role':'system','content':SEMANTIC_SYSTEM_PROMPT},
        {'role':'user','content':json.dumps(data,ensure_ascii=False)}],
        {'scene':bundle.fingerprint,'frame':frame,'parser_version':'semantic-selector-v1'},max_output=2400)
    from .types import GoalIntent
    try:
        payload=json.loads(response['choices'][0]['message']['content'])
        intent=checked_semantic_intent(payload,bundle,text,'gpt_single',geometry)
    except (ValueError,KeyError,TypeError,IndexError):
        intent=GoalIntent('parse_error',instruction=text,source='gpt_single')
    return verify_frozen_frame(intent,frame)


def normalized_expression(expr,default_floor='0'):
    if expr is None:return None
    op=expr['op'];result={'op':op,'floor':expr.get('floor',default_floor)}
    if op=='and':
        children=[normalized_expression(c,default_floor) for c in expr['children']]
        result['children']=sorted(children,key=lambda x:json.dumps(x,sort_keys=True))
    else:
        result['anchors']=sorted(expr['anchors']) if op=='between' else expr['anchors']
        if op!='between':result['distance']=float(expr.get('distance',.75))
        if op in {'between','end_near'}:result['width']=float(expr.get('width',.5 if op=='between' else .3))
        if op in {'front','behind','left','right'}:
            result['frame']=expr['frame']
            if expr['frame']=='start_view':result['yaw']=float(expr['yaw'])
    return result


def mask_metrics(prediction,truth):
    prediction=np.asarray(prediction,bool);truth=np.asarray(truth,bool)
    tp=int(np.count_nonzero(prediction & truth));fp=int(np.count_nonzero(prediction & ~truth));fn=int(np.count_nonzero(~prediction & truth))
    return {'tp_cells':tp,'fp_cells':fp,'fn_cells':fn,'prediction_cells':int(prediction.sum()),
            'truth_cells':int(truth.sum()),'iou':tp/(tp+fp+fn) if tp+fp+fn else 1.,
            'precision':tp/(tp+fp) if tp+fp else None,'recall':tp/(tp+fn) if tp+fn else None,
            'false_empty':bool(truth.any() and not prediction.any())}


def compact_ledger(summary):
    calls=summary['calls']
    return {'limit_usd':summary['limit_usd'],'committed_usd':summary['committed_usd'],'call_count':len(calls),
            'settled_usd':sum(row[2] for row in calls if row[2] is not None),
            'unknown_reserved_usd':sum(row[1] for row in calls if row[2] is None)}


def load_existing_api_environment(path):
    # The caller supplies the already-authorized credential file; no logging.
    for line in Path(path).read_text().splitlines():
        if '=' not in line or line.lstrip().startswith('#'):continue
        key,value=line.split('=',1)
        if key.strip() in {'OPENAI_API_KEY','OPENAI_BASE_URL'}:
            os.environ[key.strip()]=value.strip().strip('"').strip("'")
    import urllib.parse
    if not os.environ.get('OPENAI_API_KEY'):raise ValueError('Missing API credential')
    base=os.environ.get('OPENAI_BASE_URL','https://api.openai.com/v1')
    if urllib.parse.urlsplit(base).hostname!='api.openai.com' or not base.startswith('https://'):
        raise ValueError('Authorized official API endpoint required')
