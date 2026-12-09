import numpy as np
from mesh_semantic_nav.semantic_experiment import AuthorizedExperimentLedger,normalized_expression,mask_metrics


def test_unlimited_authorization_keeps_old_ledger_charges(tmp_path):
    from mesh_semantic_nav.language import BudgetLedger
    p=tmp_path/'ledger.sqlite';old=BudgetLedger(p,5.)
    first=old.reserve(1.);old.settle(first,.25)
    new=AuthorizedExperimentLedger(p);second=new.reserve(6.);new.settle(second,.35)
    s=new.summary()
    assert s['limit_usd'] is None and len(s['calls'])==2
    assert abs(s['committed_usd']-.6)<1e-10


def test_protocol_metric_does_not_call_empty_prediction_perfect():
    m=mask_metrics(np.zeros((2,2),bool),np.ones((2,2),bool))
    assert m['iou']==0 and m['recall']==0 and m['precision'] is None and m['false_empty']


def test_intent_equivalence_defaults_and_compound_order():
    near={'op':'near','anchors':['a']};side={'op':'left','anchors':['b'],'frame':'world'}
    assert normalized_expression({'op':'and','children':[near,side]})==normalized_expression(
        {'op':'and','children':[side,dict(near,distance=.75,floor='0')]})
    assert normalized_expression({'op':'between','anchors':['a','b']})==normalized_expression(
        {'op':'between','anchors':['b','a'],'width':.5})


def test_only_transport_errors_retry_and_are_recorded(tmp_path,monkeypatch):
    import requests
    from mesh_semantic_nav.language import GPTClient
    from mesh_semantic_nav.semantic_experiment import TrackedGPTClient
    calls=[]
    def fake(self,*args):
        calls.append(1)
        if len(calls)==1:raise requests.exceptions.SSLError('unit-test transport')
        return {'usage':{'prompt_tokens':100,'completion_tokens':10},'id':'test','model':'test'},False
    monkeypatch.setattr(GPTClient,'request',fake)
    monkeypatch.setattr('mesh_semantic_nav.semantic_experiment.time.sleep',lambda _:None)
    c=TrackedGPTClient(tmp_path/'cache',AuthorizedExperimentLedger(tmp_path/'ledger'),
        {'rates':{'input_per_million':1.25,'output_per_million':10},'max_transport_attempts':3},'test')
    c.request([],{});assert len(c.events)==2 and c.events[0]['status']=='error' and c.events[1]['status']=='ok'
    assert len(calls)==2
    def bad(self,*args):raise requests.exceptions.HTTPError('unit-test HTTP')
    monkeypatch.setattr(GPTClient,'request',bad)
    import pytest
    with pytest.raises(requests.exceptions.HTTPError):c.request([],{})
    assert len(c.events)==3
