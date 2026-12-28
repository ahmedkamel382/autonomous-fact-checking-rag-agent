"""Compare trusted C1 archives on a single frozen local retrieval stack.
Never open an archived Chroma database in place. Use only an offline, quiescent,
trusted copy. A local probe match is not evidence of official index acceptance.
"""
from pathlib import Path
import argparse,hashlib,sys,os,datetime,json,shutil
from audit_project import check,config,HERE,sha
from index_verification import C1,digest,verify,environment as versions
from demo_control import preflight,environment,ROOT
from smoke_demo import CLAIMS,safe_examples
from archive_inventory import tree,receipt

def snapshot(root):
    safe_examples()
    preflight()
    cfg=config()
    lex=verify(root,True)
    check(set(lex['issues'])<={'original C1 fingerprint'},'Archive structure or manifest failed')
    stamp=datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    sub=HERE/'.cache'/('chroma_probe_'+stamp)
    base=root/'chroma_db'
    check(not sub.resolve().is_relative_to(base.resolve()),'scratch must differ')
    paths=tree(base)
    check(not any(x.name.endswith(('-wal','-shm','-journal')) for x in paths),'active/uncheckpointed database')
    inv=receipt(paths,base,True)
    pk=root/'bm25_index'/(C1+'_bm25.pkl')
    total=sum(r['bytes'] for r in inv.values())+pk.stat().st_size
    check(shutil.disk_usage(HERE).free>total+2*10**9,'not enough space for a private workspace snapshot')
    sub.mkdir(parents=True)
    for rel,v in inv.items():
        dest=sub/'chroma_db'/rel;dest.parent.mkdir(exist_ok=True,parents=True)
        shutil.copyfile(base/rel,dest)
        check(sha(dest)==v['sha256'],'copy hash mismatch')
    shutil.copyfile(pk,sub/pk.name)
    check(sha(sub/pk.name)==lex['index_sha256'],'BM25 digest changed')
    os.environ.update(environment())
    sys.path.insert(0,str(ROOT/'export'))
    import numpy as np
    import runtime_loader as rt
    r=rt.HybridRetriever(C1,sub/pk.name,cfg['default_embedding_model'],cfg['reranker_model'],sub/'chroma_db','cuda',cfg)
    ids=sorted(r.chunk_ids)
    check(len(ids)==r.collection.count()==25020,'C1 count')
    vectors=[];meta=[]
    for off in range(0,len(ids),512):
        keys=ids[off:off+512]
        rows=r.collection.get(ids=keys,include=['documents','metadatas','embeddings'])
        ordered=dict(zip(rows['ids'],zip(rows['documents'],rows['metadatas'],rows['embeddings'])))
        check(set(ordered)==set(keys),'C1 ID mismatch')
        for cid in keys:
            doc,md,v=ordered[cid];c=r.chunks_by_id[cid]
            check(doc==c.text and c.doc_id==md.get('doc_id'),'C1 text or document mismatch')
            vectors.append(v);meta.append((cid,md))
    x=np.ascontiguousarray(vectors,dtype='<f4');norms=np.linalg.norm(x,axis=1,keepdims=True)
    check(x.shape==(25020,384) and np.isfinite(x).all() and np.all(norms>0),'vector shape or value')
    def raw(a):return hashlib.sha256(np.ascontiguousarray(a,dtype='<f4').tobytes()).hexdigest()
    xn=x/norms
    result=dict(scope='LOCAL DIAGNOSTIC ONLY. Raw non-benchmark queries, same local models for both sides. No verdicts or evaluation.',
        stamp=stamp,bytes_copied=total,archives=inv,stack=versions(),runtime_sha256=sha(ROOT/'export/runtime_loader.py'),
        original_bm25_prefix_issues=lex['issues'],bm25=lex['index_sha256'],semantics=lex['semantics'],
        id_order=digest(ids),metadata=digest(meta),shape=list(x.shape),stored=raw(x),normalized=raw(xn),probes=[])
    for q in CLAIMS:
        v=r.embedder.embed_queries([q])[0]
        score=xn@(v/np.linalg.norm(v))
        arg=np.argsort(-score,kind='stable')[:50]
        t=r.retrieve_with_trace(q)
        rec=dict(query_sha256=digest(q),query_vector=raw(v),exact=[ids[i] for i in arg],
                 exact_scores=[float(score[i]) for i in arg],dense=[c.id for c in t['candidates'] if c.dense_rank is not None],
                 bm25=[c.id for c in t['candidates'] if c.bm25_rank is not None],fused=[c.id for c in t['fused']],
                 reranked=[c.id for c in t['ranked_top10']],rerank_scores=[float(c.rerank_score) for c in t['ranked_top10']])
        ev,_,_=rt.assemble_evidence_context(t['ranked_top10'])
        rec['evidence']=[c.id for c in ev]
        check(rec['dense'] and rec['bm25'] and rec['evidence'],'missing retrieval stage')
        result['probes'].append(rec)
    check(inv==receipt(tree(base),base,True) and sha(pk)==lex['index_sha256'],'source changed')
    result['source_unchanged']=True
    return result

def differences(a,b):
    check(a['scope']==b['scope'] and len(a['probes'])==len(b['probes'])==3,'need two compatible receipts')
    changed=[k for k in ['archives','runtime_sha256','stack','bm25','semantics','id_order','metadata','shape','stored','normalized'] if a[k]!=b[k]]
    probes=[]
    for x,y in zip(a['probes'],b['probes']):
        check(x['query_sha256']==y['query_sha256'],'probe mismatch')
        stages={}
        for stage in ['exact','dense','bm25','fused','reranked','evidence']:
            left,right=x[stage],y[stage]
            stages[stage]=dict(same_order=left==right,common=len(set(left)&set(right)),counts=[len(left),len(right)])
        probes.append(dict(stages=stages,changed=[k for k in x if x[k]!=y[k]]))
    return dict(changed=changed,probes=probes)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',required=True,type=Path,help='verified trusted local folder only')
    p.add_argument('--against',type=Path,help='earlier JSON from this script')
    p.add_argument('--trusted-copy',action='store_true',required=True)
    a=p.parse_args()
    r=snapshot(a.root.resolve())
    diff=False
    if a.against:
        d=r['comparison']=differences(json.loads(a.against.read_bytes()),r)
        diff=bool(d['changed'] or any(x['changed'] for x in d['probes']))
        print('Different components',d['changed'],[x['changed'] for x in d['probes']])
    save=HERE/'logs'/('chroma_snapshot_'+r['stamp']+'.json')
    with save.open('x',encoding='utf-8') as f:json.dump(r,f,indent=2,allow_nan=False)
    print(save.name,r['shape'],r['normalized'],r['original_bm25_prefix_issues'],'No evaluation clearance.')
    return int(diff or bool(r['original_bm25_prefix_issues']))
if __name__=='__main__':
    try:sys.exit(main())
    except (ValueError,RuntimeError,KeyError,OSError) as exc:print('STOP',exc);sys.exit(2)
