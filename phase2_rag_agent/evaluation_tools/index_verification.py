"""Read-only locked C1 checks. No notebook execution or evaluation. Python 3.11+.
--inspect is for your own trusted pickle only. Default never deserializes a pickle.
--probe uses document excerpts in memory only and cannot certify an index.
--fingerprint PKL [--chroma DIR]: CONTENT fingerprint of a C1 BM25 pickle (restricted unpickler,
  rank_bm25.BM25Okapi only) compared with the original v6 values below. Runs in Colab after Cell 5
  from the Terminal without touching the notebook:
    python index_verification.py --fingerprint /content/phase2_rag_agent/bm25_index/kb_v1_c1_baai_bge_small_en_v1_5_bm25.pkl --chroma /content/phase2_rag_agent/chroma_db
  Exit 0 = BM25 content identical to v6 (and dense top-5 identical if --chroma), 1 = differs, 2 = input problem.
  The byte SHA-256 is reported but NOT used for the verdict: v6 vs a local rebuild had equal content
  with different bytes (see INDEX_DRIFT_ANALYSIS.md, 19 Dec).
"""
from pathlib import Path
import hashlib, json, argparse, re, sys, collections, zipfile, os, math, pickle, io
from importlib.metadata import version, PackageNotFoundError
C1='kb_v1_c1_baai_bge_small_en_v1_5'
LOCK='cacc75fde9ee0257'
RESTORE='3ca4dfa99218996b'
# Content digests of the ORIGINAL v6 pickle (sha256 cacc75fd...046d), computed 2026-12-19 with structure().
# The local Windows rebuild (66925f6b...) gives exactly the same values.
REF_V6={'chunk_count':25020,'max_chunk_tokens':323,
 'doc_order':'6325d6c7beb2424f7d502058ff705756ebeff430f5190ccf16a99878a9565d84',
 'chunk_order':'5dd98fab25759e5c306ea0fcdce664fa9bed4c6abb88978c95779ffdf6624d6f',
 'chunk_values':'bff3ef2328bb3799f562aff16b91aaa23ad8e41759c9019e356979f205a2b511',
 'unordered_chunks':'5af51490639d4d87450f0d045912af68a37deadb9372002414b4e3f9a04e3fcd',
 'term_frequencies':'9a78e92c518e948bae38e28ad4eea2bbc506d7cd5e4aaab7f86af26d7e208c89',
 'idf':'5b662ad1a17e750cca1a7e8effcd9e0e038d3560bb74036ee42415658ac8376d',
 'parameters':[1.5,0.75,0.25,222.93956834532375],
 'probe_top50':'91dba059c02292c6a88a28d008ce023d971484b38b67e1fa849619a30ae05974',
 'chunker':'C1','embedding_model':'BAAI/bge-small-en-v1.5'}
# Dense (Chroma HNSW) top-5 of the original v6 C1 collection for 5 neutral probes (not claims).
DENSE_TOP5_V6={
 'Eiffel Tower construction 1889':['doc_wiki_72cc396134fc__c011','doc_wiki_72cc396134fc__c000','doc_wiki_72cc396134fc__c002','doc_wiki_72cc396134fc__c004','doc_wiki_72cc396134fc__c010'],
 'insulin discovery Banting':['doc_wikinews_27ba0fe00acf__c000','doc_hfnews_e61d144a9f7a__c003','doc_wiki_55b5e29193c2__c003','doc_pubmed_32205204__c004','doc_hfnews_e61d144a9f7a__c004'],
 'Apollo 11 moon landing':['doc_wiki_e207a61f8397__c000','doc_wiki_f7f95cf43b75__c000','doc_wiki_102aa735fd0f__c000','doc_wiki_4e06ab0fb552__c000','doc_wiki_98db7df068a6__c000'],
 'World Health Organization headquarters Geneva':['doc_wiki_b9b408982cd9__c000','doc_wiki_b9b408982cd9__c001','doc_wiki_b9b408982cd9__c004','doc_wiki_b9b408982cd9__c006','doc_wiki_b9b408982cd9__c003'],
 'Python programming language creator':['doc_wiki_96282050a258__c015','doc_wiki_a6fdc4fb749f__c000','doc_wiki_164d046945c7__c000','doc_wiki_438a9f7d6b6d__c000','doc_wiki_6cb5f5a9f8c0__c000']}
KB='d7fd5071af9630db11d04614e4c5a3d052ec2b9348addb34d97b96194c76be72'
def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def digest(x):
    return hashlib.sha256(json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def require(ok,msg):
    if not ok:raise ValueError(msg)
def environment():
    d={'Python':sys.version.split()[0],'pickle_protocol':pickle.HIGHEST_PROTOCOL,'PYTHONHASHSEED':os.getenv('PYTHONHASHSEED','unset')}
    for p in ('rank-bm25','tiktoken','pydantic','pydantic-core','numpy','chromadb','torch','transformers','sentence-transformers','tokenizers','langgraph'):
        try:d[p]=version(p)
        except PackageNotFoundError:d[p]='missing'
    return d
def tokenize(text):
    return re.findall(r"\$?\d+(?:[.,]\d+)*%?|covid-19|sars-cov-2|[a-z0-9]+(?:-[a-z0-9]+)*",(text or '').lower())
def structure(data):
    import numpy as np
    bm=data['bm25'];chunks=data['chunks'];ids=data['chunk_ids']
    require(len(set(ids))==len(ids)==bm.corpus_size==len(chunks) and ids==[c['id'] for c in chunks],'misaligned chunk IDs')
    q={}
    for query in ['Eiffel Tower construction 1889','COVID-19 pandemic March 2020','Marie Curie Nobel Prize','ZXQ nonentity 90634']:
        scores=np.asarray(bm.get_scores(tokenize(query)),dtype=np.float32)
        q[query]=[(ids[i],float(scores[i])) for i in np.argsort(-scores)[:50] if scores[i]>0]
    return dict(chunk_count=len(ids),max_chunk_tokens=max(c['token_count'] for c in chunks),
        doc_order=digest(list(dict.fromkeys(c['doc_id'] for c in chunks))),chunk_order=digest(ids),
        chunk_values=digest(chunks),unordered_chunks=digest(sorted(chunks,key=lambda c:c['id'])),
        term_frequencies=digest(bm.doc_freqs),idf=digest(bm.idf),parameters=[bm.k1,bm.b,bm.epsilon,bm.avgdl],
        probe_top50=digest(q),chunker=data['chunker'],embedding_model=data['embedding_model'])
class Restricted(pickle.Unpickler):
    def find_class(self,module,name):
        if (module,name)==('rank_bm25','BM25Okapi'):
            from rank_bm25 import BM25Okapi
            return BM25Okapi
        raise pickle.UnpicklingError('unexpected pickle class')
def inspect(path):
    with path.open('rb') as f:return structure(Restricted(f).load())
def diagnose():
    from rank_bm25 import BM25Okapi
    from audit_project import BUNDLE,config,cell_texts,B2
    import ast
    cfg=config()
    node=next(x for x in ast.parse(cell_texts(B2)[5]['src']).body if isinstance(x,ast.FunctionDef) and x.name=='bm25_tokenize')
    require(ast.literal_eval(node.body[-1].value.args[0])==tokenize.__code__.co_consts[1],'tokenizer changed')
    with zipfile.ZipFile(BUNDLE) as z:raw=z.read(next(n for n in z.namelist() if n.endswith('documents.jsonl')))
    require(hashlib.sha256(raw).hexdigest()==KB,'local KB digest')
    rows=[json.loads(x) for x in raw.splitlines()][:128]
    docs=[dict(id=r['doc_id']+'__probe',doc_id=r['doc_id'],text=r['text'][:400],token_count=None) for r in rows]
    for c in docs:c['token_count']=len(tokenize(c['text']))
    def package(cs):
        return dict(bm25=BM25Okapi([tokenize(c['text']) for c in cs],k1=cfg['bm25_k1'],b=cfg['bm25_b']),
            chunk_ids=[c['id'] for c in cs],chunks=cs,chunker='diagnostic only',embedding_model='none')
    a=package(docs);r={};ref=structure(a)
    # Rebuild equal string values with a different sharing graph, leaving order and scoring unchanged.
    b=dict(a);b['chunk_ids']=[v.encode().decode() for v in a['chunk_ids']]
    for key,data,protocol in [('base',a,5),('repeat',package(docs),5),('protocol4',a,4),('different_aliases',b,5),('reversed',package(docs[::-1]),5)]:
        buf=pickle.dumps(data,protocol=protocol);v=structure(Restricted(io.BytesIO(buf)).load())
        r[key]={'sha256':hashlib.sha256(buf).hexdigest(),'changes':[k for k in ref if v[k]!=ref[k]]}
    require(r['base']==r['repeat'] and r['different_aliases']['sha256']!=r['base']['sha256'] and not r['different_aliases']['changes'],'control failed')
    return {'scope':'diagnostic only, first 128 document excerpts, no C1 build, no agent or evaluation','controls':r}
def verify(root,inspect_pickle=False,reference=None):
    root=Path(root);mp=root/'kb_v1/kb_v1_manifest.json';m=json.loads(mp.read_text(encoding='utf8'))
    path=root/'bm25_index'/(C1+'_bm25.pkl');bad=[]
    def test(ok,why):
        if not ok:bad.append(why)
    tests={'pipeline_version':'2.5.0','document_count':3477,'collection_name':C1,'chunking_strategy':'C1',
           'chunk_count':25020,'max_chunk_tokens':323,'embedding_model':'BAAI/bge-small-en-v1.5','documents_jsonl_sha256':KB}
    for k,v in tests.items():test(m.get(k)==v,k)
    test(Path(m.get('bm25_path','')).name==path.name,'BM25 filename')
    doc=root/'kb_v1/documents.jsonl'
    if doc.exists():test(sha(doc)==KB,'KB bytes')
    else:bad.append('missing documents.jsonl')
    h=sha(path) if path.is_file() else None
    test(h is not None and h==m.get('index_sha256'),'BM25 full digest vs manifest')
    test(bool(h and h.startswith(LOCK)),'original C1 fingerprint')
    if reference:
        orig=json.loads(Path(reference).read_text(encoding='utf8'))
        test(h and orig.get('index_sha256')==h,'original full digest')
    db=root/'chroma_db/chroma.sqlite3'
    test(db.is_file() and db.stat().st_size>0,'Chroma SQLite missing')
    result={'manifest_sha256':sha(mp),'index_sha256':h,'original_prefix':LOCK,'full_reference_supplied':bool(reference),
            'rehearsal_prefix_match':bool(h and h.startswith(RESTORE)),'issues':bad,'environment':environment(),
            'scope':'BM25 and KB identity. SQLite presence only. No dense equivalence or test approval.'}
    if inspect_pickle and h:
        require(h==m.get('index_sha256'),'refuse pickle with inconsistent digest')
        result['semantics']=inspect(path)
        for k in ['chunk_count','max_chunk_tokens','embedding_model']:test(result['semantics'][k]==tests[k],k+' in pickle')
        test(result['semantics']['chunker']=='C1','serialized chunker')
    return result
def fingerprint(pkl,chroma=None):
    pkl=Path(pkl);r={'file':str(pkl),'bytes':pkl.stat().st_size,'sha256':sha(pkl),'environment':environment()}
    r['byte_hash_matches_v6_prefix']=r['sha256'].startswith(LOCK)
    sem=inspect(pkl);r['content']=sem
    r['content_diffs']=[k for k in REF_V6 if sem.get(k)!=REF_V6[k]]
    r['bm25_content_identical_to_v6']=not r['content_diffs']
    if chroma:
        import chromadb,numpy as np
        from chromadb.config import Settings
        from sentence_transformers import SentenceTransformer
        col=chromadb.PersistentClient(path=str(chroma),settings=Settings(anonymized_telemetry=False)).get_collection(C1)
        dev='cuda' if __import__('torch').cuda.is_available() else 'cpu'
        m=SentenceTransformer('BAAI/bge-small-en-v1.5',device=dev)
        qs=list(DENSE_TOP5_V6);Q=m.encode(['Represent this sentence for searching relevant passages: '+q for q in qs],normalize_embeddings=True)
        d={}
        for q,v in zip(qs,Q):
            got=col.query(query_embeddings=[np.asarray(v,dtype=np.float32).tolist()],n_results=5)['ids'][0]
            d[q]={'overlap_at_5':len(set(got)&set(DENSE_TOP5_V6[q])),'same_order':got==DENSE_TOP5_V6[q]}
        r['dense']={'count':col.count(),'probes':d}
        r['dense_top5_identical_to_v6']=col.count()==25020 and all(x['overlap_at_5']==5 for x in d.values())
    return r
def main():
    p=argparse.ArgumentParser(description=__doc__);g=p.add_mutually_exclusive_group(required=True)
    g.add_argument('--root',type=Path);g.add_argument('--probe',action='store_true');g.add_argument('--env',action='store_true');g.add_argument('--fingerprint',type=Path,help='C1 BM25 pickle to fingerprint by content')
    p.add_argument('--chroma',type=Path,help='with --fingerprint: chroma_db folder for dense top-5 probes')
    p.add_argument('--original-manifest',type=Path);p.add_argument('--inspect',action='store_true',help='trusted team pickle only')
    p.add_argument('--compare-root',type=Path);p.add_argument('--out',type=Path)
    a=p.parse_args()
    if a.fingerprint:
        r=fingerprint(a.fingerprint,a.chroma)
        ok=r['bm25_content_identical_to_v6'] and r.get('dense_top5_identical_to_v6',True)
        print(json.dumps(r,indent=2))
        print(f"BYTE HASH {r['sha256'][:16]} (v6 {LOCK}) match={r['byte_hash_matches_v6_prefix']} | BM25 CONTENT identical to v6: {r['bm25_content_identical_to_v6']} {r['content_diffs'] or ''}"
              + (f" | DENSE top-5 identical: {r['dense_top5_identical_to_v6']}" if a.chroma else ''))
        if a.out:
            with a.out.open('x',encoding='utf8') as f:f.write(json.dumps(r,indent=2)+'\n')
        return 0 if ok else 1
    if a.probe:r={'environment':environment(),**diagnose()}
    elif a.env:r=environment()
    else:
        r=verify(a.root,a.inspect,a.original_manifest)
        if a.compare_root:
            v=verify(a.compare_root,a.inspect);r['second']=v
            if a.inspect:r['changed_semantics']=[k for k,x in r['semantics'].items() if v['semantics'][k]!=x]
            if v['issues'] or r.get('changed_semantics'):r['issues'].append('second index differs or is incomplete')
    s=json.dumps(r,indent=2);print(s)
    if a.out:
        with a.out.open('x',encoding='utf8') as f:f.write(s+'\n')
    return int(bool(r.get('issues')))
if __name__=='__main__':
    try:sys.exit(main())
    except Exception as e:print('STOP:',e,file=sys.stderr);sys.exit(2)
