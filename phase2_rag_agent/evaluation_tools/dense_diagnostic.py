"""Isolated Chroma rebuild using a single fixed embedding matrix and demonstration probes."""
import os,json,datetime,hashlib,sys
from demo_control import preflight,environment,ROOT,C1,HERE
from smoke_demo import CLAIMS,safe_examples
from audit_project import config,check
def digest(v):return hashlib.sha256(v).hexdigest()
def main():
    os.environ.update(environment());safe_examples();preflight()
    sys.path.insert(0,str(ROOT/'export'))
    import numpy as np,chromadb,runtime_loader as rt
    from prepare_demo import definitions
    cfg=config()
    r=rt.HybridRetriever(C1,ROOT/'bm25_index'/(C1+'_bm25.pkl'),cfg['default_embedding_model'],cfg['reranker_model'],ROOT/'chroma_db','cuda',cfg)
    ids=r.chunk_ids;parts=[]
    for off in range(0,len(ids),1000):
        keys=ids[off:off+1000];data=r.collection.get(ids=keys,include=['embeddings'])
        v=dict(zip(data['ids'],data['embeddings']));parts.extend(v[k] for k in keys)
    mat=np.asarray(parts,dtype=np.float32)
    check(mat.shape==(25020,384),'embedding shape')
    q=definitions()['Embedder'](cfg['default_embedding_model'],device='cuda').embed_queries(CLAIMS)
    prod=(q/np.linalg.norm(q,axis=1,keepdims=True))@(mat/np.linalg.norm(mat,axis=1,keepdims=True)).T
    gold=[[ids[j] for j in line] for line in np.argsort(-prod,axis=1,kind='stable')[:,:50]]
    res={'purpose':'local diagnostic with three non-benchmark queries','vectors':digest(mat.tobytes()),'queries':digest(q.tobytes()),'exact':gold}
    def test(c):
        rows=c.query(query_embeddings=q.tolist(),n_results=50,include=['distances'])['ids']
        return {'top50':rows,'exact_hits':[len(set(x)&set(y)) for x,y in zip(rows,gold)]}
    res['demo']=test(r.collection)
    client=chromadb.EphemeralClient()
    for name in ['build1','build2']:
        new=client.create_collection(name=name,metadata=r.collection.metadata)
        for k in range(0,len(ids),500):
            sub=ids[k:k+500];items=[r.chunks_by_id[i] for i in sub]
            new.upsert(ids=sub,embeddings=mat[k:k+500].tolist(),documents=[c.text for c in items],metadatas=[c.metadata for c in items])
        res[name]=test(new)
    res['overlap_between_rebuilds']=[len(set(x)&set(y)) for x,y in zip(res['build1']['top50'],res['build2']['top50'])]
    res['identical_ranks']=[x==y for x,y in zip(res['build1']['top50'],res['build2']['top50'])]
    p=HERE/'logs'/('dense_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'.json')
    with p.open('x') as f:json.dump(res,f,indent=2)
    print(p.name,[(k,res[k]['exact_hits']) for k in ['demo','build1','build2']],res['overlap_between_rebuilds'],res['identical_ranks'])
if __name__=='__main__':main()
