"""Capture two real local retrieval passes, without model generation or an evaluation split."""
import sys,os,json,datetime,hashlib
from pathlib import Path
from demo_control import ROOT,environment,preflight,C1,HERE
from smoke_demo import safe_examples,CLAIMS
from audit_project import check,config
def capture():
    safe_examples();preflight();os.environ.update(environment());sys.path.insert(0,str(ROOT/'export'))
    import runtime_loader as rt
    cfg=config()
    r=rt.HybridRetriever(C1,ROOT/'bm25_index'/(C1+'_bm25.pkl'),cfg['default_embedding_model'],cfg['reranker_model'],ROOT/'chroma_db','cuda',cfg)
    output={'scope':'Local demonstration only. Saved raw-query retrieval with no LLM or verdict.',
        'created':datetime.datetime.now().astimezone().isoformat(timespec='seconds'),
        'source_sha256':hashlib.sha256((ROOT/'export/runtime_loader.py').read_bytes()).hexdigest(),
        'bm25':json.loads((ROOT/'kb_v1/kb_v1_manifest.json').read_text())['index_sha256'],'runs':[]}
    for q in CLAIMS[:2]:
        tr=r.retrieve_with_trace(q)
        ev,_,_=rt.assemble_evidence_context(tr['ranked_top10'])
        check(ev and len(ev)<=6,'empty evidence')
        rec=dict(query=q,raw_hits=len(tr['candidates']),fused=len(tr['fused']),passages=[])
        for c in ev:
            raw=r.chunks_by_id[c.id]
            check(raw.doc_id==c.doc_id and raw.text,'passage does not map to KB')
            rec['passages'].append(dict(chunk_id=c.id,doc_id=c.doc_id,title=raw.metadata['title'],
                url=raw.metadata.get('url',''),excerpt=raw.text[:390],rank_score=c.rerank_score,
                text_sha256=hashlib.sha256(raw.text.encode()).hexdigest()))
        output['runs'].append(rec)
        print(rec['raw_hits'],rec['fused'],len(rec['passages']),rec['passages'][0]['chunk_id'])
    file=HERE/'logs'/('evidence_demo_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'.json')
    with file.open('x',encoding='utf8') as f:json.dump(output,f,indent=2,ensure_ascii=False)
    print(file.name)
if __name__=='__main__':capture()
