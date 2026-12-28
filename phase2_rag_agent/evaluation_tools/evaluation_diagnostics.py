"""Independent saved-row analysis. No graph, notebook, model calls or input mutations."""
from pathlib import Path
import math,sys
import numpy as np
from index_verification import tokenize
from preflight_check import ids
def relevance(claims,docs,audit=None):
    """Cell 5 relevance, with the same in-memory merge rule as Cell 3."""
    supplied={r['claim_id']:ids(r['adjudicated_gold_doc_ids']) for r in audit or []}
    sources={};labels={}
    documents=[(d['doc_id'],f"{d['title']} {' '.join(d['entities'])} {d['text'][:800]}".lower()) for d in docs]
    for c in claims:
        if not c['kb_answerable']:continue
        k=c['claim_id'];gold=supplied.get(k) or c.get('gold_evidence_ids',[])
        if gold:sources[k]=set(gold);labels[k]='human' if supplied.get(k) else 'existing';continue
        if c['source_suite']=='fever':continue
        terms={t for t in tokenize(' '.join(c['entities'])+' '+c['claim_text']) if len(t)>=4}
        matches=[(sum(t in text for t in terms),doc) for doc,text in documents]
        ranked=sorted((m for m in matches if m[0]>=2),key=lambda m:m[0],reverse=True)
        if ranked:sources[k]={doc for _,doc in ranked[:3]};labels[k]='silver'
    return sources,labels
def retrieval(row,gold):
    docs=list(dict.fromkeys(row['retrieved_doc_ids']))[:10]
    hits=[i for i,d in enumerate(docs,1) if d in gold]
    ideal=sum(1/math.log2(k+1) for k in range(1,min(10,len(gold))+1))
    return {'recall@5':int(bool(hits and hits[0]<=5)),'recall@10':int(bool(hits)),
            'mrr@10':1/hits[0] if hits else 0,'ndcg@10':sum(1/math.log2(k+1) for k in hits)/ideal,
            'context_precision':sum(k<=5 for k in hits)/max(1,min(len(docs),5))}
def summary(raw,gt,gold,provenance):
    scored=[r for r in raw if r['claim_id'] in gt];result={}
    def interval(name,values,fn='mean',den=None):
        if not values:
            result[name]={'n':0,'point':None,'ci95':None};return
        x=np.asarray(values,dtype=float)
        if not np.isfinite(x).all():raise ValueError('invalid '+name)
        sample=np.random.default_rng(42).integers(0,len(x),size=(1000,len(x)))
        if fn=='mean':
            point=x.mean();rep=x[sample].mean(1)
        elif fn in ('p50','p95'):
            k=int(fn[1:])
            point=np.percentile(x,k);rep=np.percentile(x[sample],k,axis=1)
        elif fn=='ratio':
            y=np.asarray(den,dtype=float)
            if not np.isfinite(y).all() or (x>y).any() or (x<0).any():raise ValueError('invalid counts '+name)
            total=y[sample].sum(1)
            # Cell 9 uses 1 for a judged pool with no checked citations. A zero-denominator interval is not informative.
            point=x.sum()/y.sum() if y.sum() else 1.0
            rep=x[sample].sum(1)[total>0]/total[total>0]
        result[name]={'n':len(values),'point':float(point),'valid_resamples':len(rep),'ci95':np.percentile(rep,[2.5,97.5]).tolist() if len(rep) else None}
    for flag,name in [(True,'false_nei_rate'),(False,'nei_recall')]:
        interval(name,[r['verdict']=='Not Enough Info' for r in scored if r['kb_answerable']==flag])
    interval('coverage',[r['verdict']!='Not Enough Info' for r in scored])
    interval('accuracy',[r['verdict']==gt[r['claim_id']] for r in scored])
    interval('mean_latency_ms',[r['latency_ms'] for r in raw])
    interval('p50_latency_ms',[r['latency_ms'] for r in raw],'p50')
    interval('avg_rewrites',[r.get('rewrites',0) for r in raw])
    interval('guardrail_block_rate',[bool(r.get('blocked')) for r in raw])
    interval('citation_existence',[r.get('citation_existence_rate',1.0) for r in scored])
    result['citation_existence_defaults']=sum('citation_existence_rate' not in r for r in scored)
    interval('p95_latency_ms',[r['latency_ms'] for r in raw],'p95')
    interval('schema_failure_rate',[bool(r['schema_failure']) for r in raw])
    interval('retry_recovery_rate',[bool(r.get('recovered_by_rewrite')) for r in raw if r.get('rewrites',0)>=1])
    judges=[r['judge'] for r in scored if isinstance(r.get('judge'),dict)]
    interval('answer_relevancy',[bool(j['answer_relevant']) for j in judges])
    interval('faithfulness',[bool(j['faithful']) for j in judges])
    interval('citation_precision',[j.get('citation_supported_count',0) for j in judges],'ratio',[j.get('total_citations_checked',0) for j in judges])
    eligible=[r for r in scored if r['kb_answerable'] and r['claim_id'] in gold]
    rr=[retrieval(r,gold[r['claim_id']]) for r in eligible]
    for name in ['recall@5','recall@10','mrr@10','ndcg@10','context_precision']:interval(name,[v[name] for v in rr])
    result['reference_counts']={v:sum(provenance[r['claim_id']]==v for r in eligible) for v in ['existing','silver','human']}
    return result
