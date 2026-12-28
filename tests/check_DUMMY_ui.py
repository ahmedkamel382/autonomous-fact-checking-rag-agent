"""Transport and rendering unit test. Purely local DUMMY input. No human or model response."""
from pathlib import Path
import datetime,sys,os,json,hashlib
from unittest.mock import patch
H=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(H))
from prepare_demo import exports,offline
from audit_project import sha,check
def main():
    src=H/'demo_bundle/export'
    for name,s in exports().items():
        check((src/name).read_bytes()==s.encode(),'export mismatch')
    d=H/'_selftest'/('DUMMY_ui_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    d.mkdir()
    offline()
    os.environ.update(USERPROFILE=str(d),HOME=str(d),PHASE2_WORK_ROOT=str(d),STREAMLIT_BROWSER_GATHER_USAGE_STATS='false',
                      PHASE2_API_URL='http://127.0.0.1:8000')
    sys.path.insert(0,str(src))
    import api,requests
    from streamlit.testing.v1 import AppTest
    from fastapi.testclient import TestClient
    calls=[]
    def dummy(claim,thread_id,session_id):
        check(claim.startswith('DUMMY'),'non-DUMMY input')
        calls.append((claim,thread_id))
        if claim=='DUMMY_REJECT':return dict(final_payload=dict(blocked=True,summary='DUMMY ONLY',block_status_code=422))
        cur=claim=='DUMMY_EMPTY_EVIDENCE'
        # Literal sentinels exercise only the existing UI fields. There is no factual content.
        t=dict(verdict='DUMMY_UI',confidence=0,summary='DUMMY_ONLY_TEXT',guard_flags=['DUMMY_FLAG'],
               trace=dict(grade='DUMMY_GRADE',query='DUMMY_QUERY',rewrites=0,latency_ms=0),
               citations=[] if cur else [dict(doc_id='DUMMY_DOC',chunk_id='DUMMY_CHUNK',title='DUMMY_TITLE')],
               ne_reason='DUMMY_MISSING' if cur else None)
        return {'final_payload':t}
    api.register_agent_runner(dummy,d/'DUMMY_no_database.sqlite')
    check(api.__file__ and Path(api.__file__).resolve()==(src/'api.py').resolve(),'wrong API')
    with TestClient(api.app) as client:
        def post(url,json,timeout):
            check(url=='http://127.0.0.1:8000/verify' and timeout==60,'unexpected UI endpoint')
            return client.post('/verify',json=json)
        def get(url,timeout):
            check(url=='http://127.0.0.1:8000/health','health endpoint')
            return client.get('/health')
        check(client.get('/trace/DUMMY_NONE').status_code==404,'unknown trace')
        check(client.post('/verify/batch',json={'claims':[]}).status_code==422,'empty batch')
        res=client.post('/verify/batch',json={'claims':[{'claim':'DUMMY_TRANSPORT'},{'claim':'DUMMY_REJECT'}]})
        s=res.json();check(res.status_code==200 and s['count']==2 and s['results'][0]['verdict']=='DUMMY_UI' and s['results'][1]['status_code']==422,'mixed batch')
        with patch.object(requests,'post',post),patch.object(requests,'get',get):
            ui=AppTest.from_file(str(src/'app.py'),default_timeout=15).run()
            def click(label):next(b for b in ui.button if b.label==label).click().run()
            click('Check API Health')
            check(ui.json and not ui.exception,'health')
            ui.text_input[0].set_value('DUMMY_one')
            ui.text_area[0].set_value('DUMMY_DISPLAY')
            click('Verify Claim')
            check(not ui.error and not ui.exception and len(ui.metric)==4 and ui.metric[0].value=='DUMMY_UI','display')
            txt=' '.join(str(z.value) for z in ui.markdown)
            check(all(w in txt for w in ('DUMMY_CHUNK','DUMMY_TITLE','DUMMY_GRADE','DUMMY_QUERY','DUMMY_ONLY_TEXT')),'display fields')
            check(calls[-1]==('DUMMY_DISPLAY','DUMMY_one'),'first thread')
            ui.run()
            ui.text_input[0].set_value('DUMMY_two').run()
            check(ui.text_input[0].value=='DUMMY_two','confirm input before verify')
            ui.text_area[0].set_value('DUMMY_EMPTY_EVIDENCE')
            click('Verify Claim')
            print('DUMMY thread diagnostic',calls[-2:],ui.text_input[0].value,[x.value for x in ui.info])
            check(calls[-1]==('DUMMY_EMPTY_EVIDENCE','DUMMY_two') and 'DUMMY_MISSING' in ui.info[0].value,'second thread')
            check(len(ui.session_state['history'])==2,'browser session history')
            ui.text_area[0].set_value('DUMMY_REJECT');click('Verify Claim')
            check(ui.error and '422' in ui.error[0].value and len(ui.session_state['history'])==2,'blocked response entered history')
    result={'scope':'DUMMY software test with in-process TestClient. No graph, no inference, no human data.',
        'api_sha256':sha(src/'api.py'),'app_sha256':sha(src/'app.py'),'mixed_batch':'pass','render_fields':'pass',
        'missing_reason':'pass','separate_request_thread_ids':'pass','session_history_keeps_both_threads':True,
        'blocked_item_excluded_from_history':'pass','live_agent_verified':False}
    (d/'DUMMY_ui_checks.json').write_text(json.dumps(result,indent=2))
    print('PASS DUMMY rendering contract',d.name)
if __name__=='__main__':main()
