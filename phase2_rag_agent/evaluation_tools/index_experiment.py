"""Isolated BM25 reproduction using v6 definitions, no dense query or evaluation.
Compares Pydantic restore with Python object loading. Outputs diagnostics only.
"""
from prepare_demo import definitions,documents
from index_verification import structure,environment,LOCK,RESTORE
from pathlib import Path
import hashlib,json,pickle,sys,gc,ast
from audit_project import B2,cell_texts
def experiment(mode):
    e=definitions();cfg=e['PHASE2_CONFIG']
    rec=e['DocumentRecord'];lines=documents().decode().splitlines()
    if mode=='restore':docs=[rec.model_validate_json(x) for x in lines if x.strip()]
    elif mode=='objects':docs=[rec.model_validate(json.loads(x)) for x in lines if x.strip()]
    else:raise ValueError(mode)
    chunker=e['C1FixedTokenChunker'](cfg['c1_window_tokens'],cfg['c1_overlap_tokens'])
    chunks=[c for d in docs for c in chunker.chunk_document(d)]
    # Preserve exactly the frozen builder's tokenization, scoring and pickle dictionary.
    f=next(x for x in ast.parse(cell_texts(B2)[5]['src']).body if isinstance(x,ast.FunctionDef) and x.name=='build_hybrid_index')
    start=next(i for i,n in enumerate(f.body) if isinstance(n,ast.Assign) and getattr(n.targets[0],'id',None)=='tokenized_corpus')
    statement=next(n for n in f.body if isinstance(n,ast.With))
    expr=statement.body[0].value.args[0]
    from types import SimpleNamespace
    e.update(all_chunks=chunks,chunker=chunker,embedder=SimpleNamespace(model_name=cfg['default_embedding_model']))
    exec(compile(ast.Module(body=f.body[start:start+3],type_ignores=[]),'Cell5 lexical operations','exec'),e)
    obj=eval(compile(ast.Expression(expr),'Cell5 payload','eval'),e)
    buf=pickle.dumps(obj,protocol=pickle.HIGHEST_PROTOCOL);h=hashlib.sha256(buf).hexdigest()
    return {'purpose':'local lexical diagnostic only','mode':mode,'env':environment(),'size':len(buf),'sha256':h,
        'prefix_matches_original':h.startswith(LOCK),'prefix_matches_rehearsal':h.startswith(RESTORE),'semantics':structure(obj)}
if __name__=='__main__':
    result=experiment(sys.argv[1])
    with Path(sys.argv[2]).open('x',encoding='utf8') as out:json.dump(result,out,indent=2)
    print(result['mode'],result['size'],result['sha256'])
