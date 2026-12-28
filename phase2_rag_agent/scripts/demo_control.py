"""Manage only this local launcher's child processes. No external network or evaluation."""
from pathlib import Path
import json, sys, socket, http.client, os, time, subprocess, argparse, datetime, uuid, threading
from prepare_demo import offline, encoding, exports
from audit_project import HERE, config, check, CFG, sha
from index_verification import verify, C1, LOCK
ROOT=HERE/'demo_bundle'
LOG=HERE/'logs'
MODEL='qwen2.5:7b'
MODEL_SHA='845dbda0ea48ed749caafd9e6037047aa19acfcfd82e704d7ca97d631a0b697e'
# KIT: official qwen2.5:7b weights layer (registry.ollama.ai manifest, checked 21 Dec 2026). A fresh `ollama pull`
# is accepted if its manifest differs from MODEL_SHA but still points to exactly these weights.
MODEL_BLOB='2bada8a7450677000f678be90653b85d364de7db25eb5ea54136ada5f3933730'
MODEL_BLOB_SIZE=4683073952
def model_manifest():
    """KIT: return (manifest path, manifest sha256) for qwen2.5:7b, pinned manifest or official weights."""
    store=HERE/'ollama_models'
    m=next((p for p in (store/'manifests-v2/ollama.com/library/qwen2.5/7b',store/'manifests/registry.ollama.ai/library/qwen2.5/7b') if p.is_file()),None)
    check(m is not None,'qwen2.5:7b missing: run SETUP_KIT.bat')
    h=sha(m)
    if h==MODEL_SHA:return m,h
    w=[l for l in json.loads(m.read_bytes())['layers'] if l.get('mediaType')=='application/vnd.ollama.image.model']
    check(len(w)==1 and w[0]['digest']=='sha256:'+MODEL_BLOB and w[0]['size']==MODEL_BLOB_SIZE,'model manifest: not the official qwen2.5:7b weights')
    b=store/'blobs'/('sha256-'+MODEL_BLOB)
    check(b.is_file() and b.stat().st_size==MODEL_BLOB_SIZE,'qwen2.5:7b weights missing or incomplete')
    print('Model manifest differs from the pinned one; accepted: it points to the official qwen2.5:7b weights (full hash: SETUP_KIT and CHECK_DEMO).')
    return m,h
def kit_device():
    """KIT: 'cpu' only if SETUP_KIT.bat --cpu was used, otherwise 'cuda' as in the original demo."""
    f=HERE/'kit_device.txt'
    return 'cpu' if f.is_file() and f.read_text().strip()=='cpu' else 'cuda'
PORTS=(11434,8000,8501)
def request(port,path,body=None,timeout=4):
    h=http.client.HTTPConnection('127.0.0.1',port,timeout=timeout)
    try:
        h.request('POST' if body is not None else 'GET',path,json.dumps(body) if body is not None else None,{'Content-Type':'application/json'})
        r=h.getresponse();data=r.read()
        try:data=json.loads(data)
        except ValueError:data=data.decode('utf8','replace')[:120]
        return r.status,data
    finally:h.close()
def busy(port):
    try:
        with socket.create_connection(('127.0.0.1',port),timeout=.25):return True
    except OSError:return False
def environment():
    offline()
    e=os.environ.copy()
    e.update(OLLAMA_HOST='127.0.0.1:11434',OLLAMA_MODELS=str(HERE/'ollama_models'),OLLAMA_CONTEXT_LENGTH='4096',
             OLLAMA_FLASH_ATTENTION='1',OLLAMA_NUM_PARALLEL='1',OLLAMA_NO_CLOUD='1',OLLAMA_NOPRUNE='1',
             PHASE2_WORK_ROOT=str(ROOT),PHASE2_API_URL='http://127.0.0.1:8000',PHASE2_PRIMARY_LLM=MODEL,PHASE2_DEVICE=kit_device(),
             PHASE2_KB_VERSION='kb_v1',PHASE2_EXPORT_DIR=str(ROOT/'export'),HF_HOME=str(HERE/'.cache/huggingface'),NO_PROXY='127.0.0.1,localhost',
             no_proxy='127.0.0.1,localhost',STREAMLIT_BROWSER_GATHER_USAGE_STATS='false',PYTHONDONTWRITEBYTECODE='1',
             PYTHONUTF8='1',PYTHONNOUSERSITE='1',USERPROFILE=str(HERE/'ollama_home'),HOME=str(HERE/'ollama_home'))
    return e
def preflight():
    print('LOCAL DEMONSTRATION ONLY • Excluded from all evaluation.')
    encoding()
    for n,s in exports().items():
        if n.endswith('.py'):check((ROOT/'export'/n).read_bytes()==s.encode(),'Cell 10 source differs: '+n)
    check(not (ROOT/'reports/phase2_reproducibility_manifest.json').exists(),'unexpected overriding report manifest')
    m=json.loads((ROOT/'phase2_reproducibility_manifest.json').read_bytes())
    check(m.get('config')==config() and m.get('config_hash')==CFG,'configuration mismatch')
    r=verify(ROOT)
    if 'original C1 fingerprint' in r['issues']:
        print('INDEX DRIFT • official use blocked • local BM25 SHA-256',r['index_sha256'])
        r['issues'].remove('original C1 fingerprint')
    else:print('Local BM25 prefix matches. This does not verify dense behavior.')
    check(not r['issues'],str(r['issues']))
    check(m.get('index_sha256')==r['index_sha256']=='66925f6bab333dabe719f6c0f4bb587f55f7ae9c5249815ca09cf65a7a08284e','local-only build receipt mismatch, review before trusting a different pickle')
    check((ROOT/'kb_v1/kb_v1_manifest.json').is_file() and json.loads((ROOT/'kb_v1/kb_v1_manifest.json').read_bytes())['bm25_path']==C1+'_bm25.pkl','local BM25 path')
    check(not (ROOT/'export'/(C1+'_bm25.pkl')).exists(),'unexpected shadow BM25 file')
    check((HERE/'tools/ollama/ollama.exe').is_file(),'portable Ollama missing')
    model_manifest()
    check(any((ROOT/'chroma_db').glob('*/header.bin')),'missing Chroma HNSW files')
    for model in ['bge-small-en-v1.5','bge-reranker-base']:
        base=HERE/'.cache/huggingface/hub'/('models--BAAI--'+model)
        check(any(base.glob('snapshots/*/model.safetensors')),model+' not cached')
    print('Checked frozen export, config, KB, tokenizer, BM25 and local assets.')
def runs():
    return sorted(LOG.glob('demo_run_*'),reverse=True)
def stop():
    active=[p for p in runs() if (p/'started').is_file() and not (p/'closed').exists()]
    if not active:
        print('No launch managed by START_DEMO is active.');return 0
    for p in active:
        (p/'stop').touch(exist_ok=True)
    for _ in range(40):
        if all((p/'closed').exists() for p in active) or not any(busy(i) for i in PORTS):break
        time.sleep(.5)
    remaining=[i for i in PORTS if busy(i)]
    if remaining:print('Still occupied, no unrelated process stopped:',remaining);return 1
    print('Stopped. Ports 11434, 8000 and 8501 are closed.');return 0
def manage(component_check=False,no_browser=False):
    preflight()
    check(not any(busy(p) for p in PORTS),'Ports already occupied. Never stop unrelated services.')
    d=LOG/('demo_run_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f'));d.mkdir()
    (d/'started').write_text(str(os.getpid()))
    env=environment();kids=[];print('Logs:',d,flush=True)
    py=[sys.executable]+(['-S'] if sys.flags.no_site else [])+['-B','-u','-m']
    def launch(name,cmd,cwd):
        # Suppress Ollama's configuration dump. It can include proxy settings.
        with (d/(name+'.log')).open('xb') as log:
            p=subprocess.Popen(cmd,cwd=cwd,env=env,stdout=log if name!='ollama' else subprocess.DEVNULL,
                stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NEW_PROCESS_GROUP',0))
        kids.append((name,p))
    def watch():
        if (d/'stop').exists():raise KeyboardInterrupt()
        for name,p in kids:check(p.poll() is None,name+' exited. Inspect '+str(d))
    def wait(port,path,timeout):
        end=time.monotonic()+timeout
        while time.monotonic()<end:
            watch()
            try:
                status,data=request(port,path)
                if status==200:return data
            except (OSError,http.client.HTTPException):pass
            time.sleep(.65)
        raise RuntimeError(f'Timed out on {port} {path}')
    try:
        launch('ollama',[str(HERE/'tools/ollama/ollama.exe'),'serve'],HERE)
        tags=wait(11434,'/api/tags',75)
        ok=any(m.get('name')==MODEL and m.get('digest','') in (MODEL_SHA,model_manifest()[1]) for m in tags['models'])
        if not ok:
            status,data=request(11434,'/api/show',{'model':MODEL})
            print('Qwen could not be confirmed',status,data.get('error','model ID differs'))
            check(component_check,'Startup halted before accepting claims. See DEMO_START.md.')
        else:
            status,warm=request(11434,'/api/generate',dict(model=MODEL,stream=False,keep_alive='30m',options={'num_ctx':4096}),180)
            check(status==200 and warm.get('done'),'model did not load')
        launch('api',py+['uvicorn','api:app','--host','127.0.0.1','--port','8000'],ROOT/'export')
        h=wait(8000,'/health',240);print('API health:',h)
        check(h.get('agent_bound') and h.get('pipeline_version')=='2.5.0' and h.get('model')==MODEL,'API not ready')
        launch('ui',py+['streamlit','run',str(HERE/'demo_ui_wrapper.py'),'--server.address','127.0.0.1','--server.port','8501','--server.headless','true','--browser.gatherUsageStats','false'],ROOT/'export')
        wait(8501,'/_stcore/health',100)
        print('Streamlit health OK.')
        if component_check:
            from smoke_demo import exercise
            exercise(complete=ok)
            if not ok:print('COMPONENT CHECK ONLY. No end-to-end inference.');return 1
            return 0
        print('LOCAL DEMONSTRATION ONLY - not official evaluation • http://127.0.0.1:8501 • Keep this window open. Stop with STOP_DEMO.bat.')
        if not no_browser:
            import webbrowser
            webbrowser.open('http://127.0.0.1:8501')
        while True:watch();time.sleep(.6)
    except KeyboardInterrupt:print('Stop requested.');return 0
    finally:
        for name,p in reversed(kids):
            if p.poll() is None:
                if name=='ollama' and busy(11434):
                    try:
                        if any(m['name']==MODEL for m in request(11434,'/api/ps')[1]['models']):
                            request(11434,'/api/generate',{'model':MODEL,'stream':False,'keep_alive':0},10)
                    except Exception:pass
                if os.name=='nt':
                    # Limit the shutdown to the process tree we started, including a venv redirector.
                    subprocess.run(['taskkill','/PID',str(p.pid),'/T','/F'],capture_output=True)
                if p.poll() is None:p.terminate()
                p.wait(timeout=12)
        for _ in range(30):
            if not any(busy(p) for p in PORTS):break
            time.sleep(.5)
        (d/'closed').touch()
        print('Ports still occupied after shutdown (waited up to 15 s):',[p for p in PORTS if busy(p)] or 'none')
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('action',choices=['start','stop','check','smoke']);ap.add_argument('--no-browser',action='store_true')
    a=ap.parse_args()
    try:
        if a.action=='stop':sys.exit(stop())
        if a.action=='check':preflight()
        else:sys.exit(manage(a.action=='smoke',a.no_browser))
    except Exception as exc:print('STOP:',type(exc).__name__,exc,'(see TEAM_README.md, Troubleshooting)');sys.exit(2)
