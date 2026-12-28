"""On-machine readiness receipt for the existing portable demo, never a project evaluation."""
import sys,os,ctypes,datetime,json,subprocess
from pathlib import Path
from demo_control import HERE,MODEL_SHA,PORTS,busy,preflight,sha,check,model_manifest
from smoke_demo import safe_examples,validate_citations
def main():
    dest=HERE/'logs'/('presentation_check_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    dest.mkdir(parents=True);print('Private receipt',dest.name)
    state={'scope':'LOCAL DEMO ONLY','complete':False}
    try:
        preflight();safe_examples()
        store=HERE/'ollama_models';m,manifest_sha=model_manifest()  # KIT: pinned or official-weights manifest
        if sys.platform=='win32':
            k=ctypes.WinDLL('kernel32',use_last_error=True);k.FindFirstFileW.restype=ctypes.c_void_p
            checks=[]
            # Only query the exact path components. No wildcard directory listing or permission changes.
            for ix,p in enumerate([*list(reversed(m.parents))[1:],m],1):
                h=k.FindFirstFileW(str(p),ctypes.create_string_buffer(1024))
                if h==ctypes.c_void_p(-1).value:checks.append({'level':ix,'winerror':ctypes.get_last_error()})
                else:k.FindClose(ctypes.c_void_p(h))
            state['directory_lookup_errors']=checks
            if checks:print('Windows path lookup warning',checks)
        manifest=json.loads(m.read_bytes())
        blobs=[m for m in [manifest['config'],*manifest['layers']]]
        state['blobs']=[]
        mblob=store/'blobs'/('sha256-'+manifest_sha)  # KIT: some Ollama versions do not keep the manifest as a blob
        for b in blobs+([{'digest':'sha256:'+manifest_sha,'size':m.stat().st_size}] if mblob.is_file() else []):
            h=b['digest'].split(':',1)[-1]
            check(len(h)==64 and all(k in '0123456789abcdef' for k in h),'bad layer name')
            f=store/'blobs'/('sha256-'+h)
            check(f.stat().st_size==b['size'] and sha(f)==h,'model layer checksum failed')
            state['blobs'].append(dict(sha256=h,bytes=f.stat().st_size))
        print('Model layer hashes and manifest blob verified',len(state['blobs']))
        capture=next(iter(sorted((HERE/'logs').glob('evidence_demo_*.json'),reverse=True)),None)
        if capture:
            rows=json.loads(capture.read_bytes())['runs']
            for r in rows:validate_citations(r['passages'])
            state['saved_local_passages_resolved']=sum(len(r['passages']) for r in rows)
        check(not any(busy(p) for p in PORTS),'unrelated application on a required port')
        for name,cmd in [('retrieval',['smoke_demo.py']),('application',['demo_control.py','smoke'])]:
            print('Testing',name,flush=True)
            with (dest/(name+'.txt')).open('xb') as log:
                rc=subprocess.run([sys.executable,*(["-S"] if sys.flags.no_site else []),'-B','-u',*cmd],cwd=HERE,stdout=log,stderr=subprocess.STDOUT).returncode
            state[name+'_exit']=rc
            print(name,'exit',rc)
            if rc:return rc
        state['complete']=True;print('Local smoke passed. Check passage meaning and rehearse without internet before presenting.');return 0
    except (OSError,ValueError,KeyError) as e:
        state['error_type']=type(e).__name__;print('STOP',e,'(see TEAM_README.md, Troubleshooting)');return 2
    finally:
        state['busy_ports_after']=[p for p in PORTS if busy(p)]
        if not state['complete']:print('Live demo not confirmed. Open OFFLINE_EVIDENCE_DEMO.html for the saved retrieval demonstration.')
        (dest/'receipt.json').write_text(json.dumps(state,indent=2),encoding='utf8')
if __name__=='__main__':sys.exit(main())
