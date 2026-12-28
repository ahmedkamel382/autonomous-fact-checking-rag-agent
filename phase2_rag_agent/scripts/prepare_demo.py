"""Offline local demonstration build. No evaluation, labels, downloads or notebook writes."""
import ast, os, sys, json, zipfile, hashlib, re, time, pickle, abc, math, argparse, base64
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Tuple, Set, Sequence
from audit_project import B2, HERE, BUNDLE, KB, sha, config, check, CFG, cell_texts
from index_verification import C1, LOCK
ENC='223921b76ee99bde995b7ff738513eef100fb51d18c93597a113bcffe865b2a7'
CACHE=HERE/'.cache/tiktoken'
ASSET=CACHE/'9b5ad71b2ce5302211f9c61530b329a4922fc6a4'
def offline():
    os.environ.update(HF_HUB_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',ANONYMIZED_TELEMETRY='False',
        HF_HOME=str(HERE/'.cache/huggingface'),TIKTOKEN_CACHE_DIR=str(CACHE),TOKENIZERS_PARALLELISM='false')
def encoding():
    """Use a local varint-length token table only if it produces the exact vendor digest."""
    if not ASSET.exists():
        for p in (Path.home()/'AppData/Local/Programs/Microsoft VS Code').glob('*/resources/app/extensions/copilot/dist/cl100k_base.tiktoken'):
            raw=p.read_bytes();i=0;tokens=[]
            while i<len(raw):
                size=raw[i];i+=1
                if size>=128:size=size-128+128*raw[i];i+=1
                tokens.append(raw[i:i+size]);i+=size
            data=b''.join(base64.b64encode(v)+b' '+str(n).encode()+b'\n' for n,v in enumerate(tokens))
            if hashlib.sha256(data).hexdigest()==ENC:
                CACHE.mkdir(exist_ok=True,parents=True)
                with ASSET.open('xb') as f:f.write(data)
                break
    check(ASSET.is_file() and sha(ASSET)==ENC,'Missing or invalid offline cl100k_base cache')
def exports():
    config()
    names={'RUNTIME_LOADER_PY_CODE':'runtime_loader.py','API_PY_CODE':'api.py','APP_PY_CODE':'app.py','README_RUN_MD':'README_RUN.md'}
    d={names[n.targets[0].id]:ast.literal_eval(n.value) for n in ast.parse(cell_texts(B2)[10]['src']).body if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name) and n.targets[0].id in names}
    check(len(d)==4,'missing export literals')
    for name,s in d.items():
        if name.endswith('.py'):compile(s,name,'exec')
    return d
def definitions():
    offline();encoding()
    import tiktoken, numpy as np, torch, chromadb
    from pydantic import BaseModel,ConfigDict,Field
    from rank_bm25 import BM25Okapi
    from sentence_transformers import SentenceTransformer
    cfg=config()
    env={**globals(),**locals(),'PHASE2_CONFIG':cfg,'TOKENIZER':tiktoken.get_encoding('cl100k_base'),
         'DEVICE':'cuda','CHROMA_DIR':None,'BM25_DIR':None}
    check(torch.cuda.is_available(),'CUDA unavailable')
    torch.manual_seed(cfg['seed']);np.random.seed(cfg['seed'])
    for i,names in [(2,{'DocTypeLabel','DocumentRecord','Chunk'}),(5,{'BGE_QUERY_INSTRUCTION','bm25_tokenize','count_tokens','Embedder','BaseChunker','C1FixedTokenChunker','build_hybrid_index'})]:
        nodes=[]
        for n in ast.parse(cell_texts(B2)[i]['src']).body:
            name=n.name if isinstance(n,(ast.ClassDef,ast.FunctionDef)) else n.target.id if isinstance(n,ast.AnnAssign) and isinstance(n.target,ast.Name) else n.targets[0].id if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name) else None
            if name in names:nodes.append(n)
        check(len(nodes)==len(names),'source definition mismatch')
        exec(compile(ast.Module(body=nodes,type_ignores=[]),f'v6 definitions Cell {i}','exec'),env)
    return env
def documents():
    with zipfile.ZipFile(BUNDLE) as z:raw=z.read(next(n for n in z.namelist() if n.endswith('documents.jsonl')))
    check(hashlib.sha256(raw).hexdigest()==KB,'KB digest mismatch')
    return raw
def build(dest):
    check(dest.resolve().parent==HERE and dest.name.startswith('demo_bundle'),'new project-local demo_bundle* folder required')
    check(not dest.exists(),'Destination exists. Refusing to replace any bundle. Use a new name.')
    e=definitions();cfg=e['PHASE2_CONFIG'];raw=documents()
    docs=[e['DocumentRecord'].model_validate_json(l) for l in raw.decode().splitlines() if l.strip()]
    check(len(docs)==3477,'document count')
    for folder in ('export','kb_v1','chroma_db','bm25_index'): (dest/folder).mkdir(parents=True)
    for name,data in exports().items():(dest/'export'/name).write_bytes(data.encode())
    (dest/'kb_v1/documents.jsonl').write_bytes(raw)
    print('LOCAL DEMO ONLY. Building C1 from verified KB on CUDA. No evaluation.',flush=True)
    chunker=e['C1FixedTokenChunker'](cfg['c1_window_tokens'],cfg['c1_overlap_tokens'])
    embed=e['Embedder'](cfg['default_embedding_model'],device='cuda')
    info=e['build_hybrid_index'](docs,chunker,embed,C1,dest/'chroma_db',dest/'bm25_index')
    m={**info,'bm25_path':Path(info['bm25_path']).name,'chunking_strategy':info['chunker'],'document_count':len(docs),
       'documents_jsonl_sha256':KB,'pipeline_version':cfg['pipeline_version'],'scope':'LOCAL DEMONSTRATION ONLY'}
    check(m['chunk_count']==25020 and m['max_chunk_tokens']==323,'C1 layout differs')
    (dest/'kb_v1/kb_v1_manifest.json').write_text(json.dumps(m,indent=2),encoding='utf8')
    meta={'scope':'LOCAL DEMONSTRATION ONLY. Not a release manifest.','config':cfg,'config_hash':CFG,'pipeline_version':cfg['pipeline_version'],
          'original_prefix_match':m['index_sha256'].startswith(LOCK),'index_sha256':m['index_sha256']}
    (dest/'phase2_reproducibility_manifest.json').write_text(json.dumps(meta,indent=2),encoding='utf8')
    print(json.dumps(m,indent=2))
    if not meta['original_prefix_match']:print('DRIFT: original digest prefix differs. Block official use.')
    print('Finished local build only. Check loaded collection and Ollama before presenting.')
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--dest',type=Path,default=HERE/'demo_bundle')
    build(p.parse_args().dest.resolve())
