"""No training, model calls or real human data. Reuse inherited random fixture labels only."""
import csv,datetime,hashlib,json,os,shutil,subprocess,sys
from pathlib import Path
H=Path(__file__).resolve().parents[1];S=H/'_selftest'
sys.path.insert(0,str(H))
import audit_project,verify_bundle_manifest as manifest,preflight_check as pre
D=S/('DUMMY_QA_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f'));D.mkdir()
log=D/'DUMMY_checks.txt'
def note(text):
    print(text,flush=True)
    with log.open('a',encoding='utf-8') as f:print(text,file=f)
note(str(D)+' DUMMY SOFTWARE CHECKS ONLY')
def run(name,want,*args):
    cmd=[sys.executable,*(["-S"] if sys.flags.no_site else []),"-B",*map(str,args)]
    r=subprocess.run(cmd,cwd=H,capture_output=True,encoding='utf-8',errors='replace')
    (D/('DUMMY_'+name+'.log')).write_text(r.stdout+r.stderr,encoding='utf8')
    note(f'{name} expected {want} got {r.returncode}')
    if r.returncode!=want:raise RuntimeError((r.stdout+r.stderr)[-600:])
def csvread(path):
    with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def csvwrite(path,rows):
    with path.open('x',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def jsonl(path,rows):path.write_text(''.join(json.dumps(r)+'\n' for r in rows),encoding='utf8')
def fixture(dest,source='DUMMY_returned',adj=True):
    dest.mkdir()
    for src in (S/source).glob('DUMMY_*.csv'):
        if 'adjudication' in src.name and not adj:continue
        rows=csvread(src)
        for r in rows:
            key='adjudicated_' if 'adjudicated_label' in r else ''
            # Synthetic protocol plumbing only. Keep every legacy fixture label unchanged.
            if r[key+'label'] in ('real','fake'):
                r[key+'gold_doc_ids']='doc_wiki_1834051ac0e0;doc_pubmed_35636908'
        csvwrite(dest/src.name,rows)
ok=D/'DUMMY_good';fixture(ok)
for stage in ['pilot','fallback','full']:run(stage,int(stage=='fallback'),'audit_intake.py',stage,ok)
ready=next(ok.rglob('DUMMY_claims_audit_sheet_completed.csv'))
run('skip_kb',1,'preflight_check.py','--csv',ready,'--no-kb')
run('two_wiki',2,'audit_intake.py','pilot',S/'DUMMY_returned')
for name,rc in [('all_nei_liar',1),('missing_row',2),('invalid_label',2),('open_disagreement',1)]:
    dest=D/('DUMMY_'+name)
    fixture(dest,'DUMMY_returned_FAIL_'+name if name!='open_disagreement' else 'DUMMY_returned',adj=name!='open_disagreement')
    run(name,rc,'audit_intake.py','full',dest)
    assert not list(dest.rglob('*claims_audit_sheet_completed.csv'))
adj=D/'DUMMY_adj';fixture(adj,adj=False)
rows=csvread(ok/'DUMMY_adjudication.csv');csvwrite(adj/'DUMMY_adjudication.csv',rows+rows[:1])
run('dup_decision',2,'audit_intake.py','full',adj)
fev=S/'DUMMY_grounding'
def make(tag,folder,trace,claims,rc=0):
    run(folder.name,rc,'make_grounding_spotcheck_sheets.py','--tag',tag,'--traces',trace,'--claims',claims,'--out-dir',folder)
    if rc:return
    sheets=sorted(folder.glob('*RATER*.csv'))
    assert len(sheets)==2 and sheets[0].read_bytes()==sheets[1].read_bytes()
    r=csvread(sheets[0]);assert len(r)==100 and all(not any(row[k] for k in ['faithful','supported_citations','note']) for row in r)
    assert not set(r[0]) & {'claim_id','source_suite','audited_label','judge','llm_judge_faithful','original_label'}
    return sheets[0].read_bytes()
ft=fev/'DUMMY_fever_traces.jsonl';fc=fev/'DUMMY_fever_claims.jsonl'
assert make('fever',D/'DUMMY_f1',ft,fc)==make('fever',D/'DUMMY_f2',ft,fc)
make('test',D/'DUMMY_wrong_split',ft,fc,1)
tr,cl=D/'DUMMY_test_traces.jsonl',D/'DUMMY_test_claims.jsonl'
pool=[dict(claim_id=f'DUMMY_{i}',source_suite=pre.SUITES[i%5],split='test') for i in range(350)]
jsonl(tr,[dict(**r,verdict='Not Enough Info',citations=[],summary='DUMMY sample for parser only') for r in pool])
jsonl(cl,[dict(**r,claim_text='DUMMY input number '+str(i)) for i,r in enumerate(pool)])
make('test',D/'DUMMY_test',tr,cl)
short=D/'DUMMY_dup.jsonl';short.write_bytes(ft.read_bytes()+ft.read_bytes().splitlines(keepends=True)[0])
make('fever',D/'DUMMY_duplicate_trace',short,fc,1)
rated=fev/'out';r1=rated/'DUMMY_RATED_fever_RATER1.csv';r2=rated/'DUMMY_RATED_fever_RATER2.csv'
base=['grounding_kappa.py','--r1',r1,'--key',rated/'DUMMY_grounding_fever_KEY_coordinator_only.csv','--r2']
run('ground_open',1,*base,r2)
run('ground_consensus',0,*base,r2,'--adjudication',rated/'DUMMY_grounding_fever_adjudication.csv')
run('ground_bad',2,*base,rated/'DUMMY_RATED_fever_RATER2_INVALID.csv')
dup=D/'DUMMY_duplicate.csv';rows=csvread(r2);csvwrite(dup,rows+rows[:1]);run('duplicate_rating',2,*base,dup)
bundle=D/'DUMMY_bundle';bundle.mkdir()
m=dict(config=audit_project.config(),config_hash=audit_project.CFG,active_llm='qwen2.5:7b',seed=42,pipeline_version='2.5.0',eval_split_executed='dev',RUN_TEST_SPLIT=False,artifact_sha256={})
for k in manifest.V6_ENTRIES:
    p=bundle/k;p.parent.mkdir(exist_ok=True,parents=True);p.write_bytes(b'DUMMY fixture content '+k.encode())
    m['artifact_sha256'][k]=manifest.sha256(p)
def verify(tag,rc,mm):
    path=bundle/('DUMMY_'+tag+'.json');path.write_text(json.dumps(mm))
    run(tag,rc,'verify_bundle_manifest.py','--bundle',bundle,'--manifest',path,'--expect-split','dev')
verify('bundle',0,m);verify('empty',1,dict(m,artifact_sha256={}));verify('flag',1,dict(m,RUN_TEST_SPLIT=True))
verify('unsafe',1,dict(m,artifact_sha256={'../DUMMY_outside':'x'}))
verify('bad_sha',1,dict(m,artifact_sha256=dict(m['artifact_sha256'],**{'api.py':'0'*64})))
for label,rc in [('PASS',0),('FAIL',1)]:
    r=S/'DUMMY_rehearsal';run('rehearsal_'+label,rc,'check_rehearsal.py','--notebook',r/('DUMMY_rehearsal_'+label+'.ipynb'),'--metrics',r/('DUMMY_metrics_'+label+'.json'))
old=S/'DUMMY_rescore_run';clone=D/'DUMMY_clone'
shutil.copytree(old,clone)
run('comparison',0,'compare_evaluation_results.py','--original',old,'--audited',clone,'--out',D/'DUMMY_same')
p=next(clone.rglob('DUMMY_A0_Full_Agent_dev.jsonl'))
with p.open('ab') as f:f.write(p.read_bytes().splitlines(keepends=True)[0])
run('bad_comparison',2,'compare_evaluation_results.py','--original',old,'--audited',clone,'--out',D/'DUMMY_different')
import archive_inventory as inv
cloud=D/'DUMMY_cloud'
for n,items in enumerate([inv.P1,inv.P2],1):
    for rel in items:
        dest=cloud/'_shared_src'/f'FactChecking_RAG_Phase{n}_Outputs'/rel
        if rel in ['kb_v1','raw_cache','eval_runs/v2_5']:dest=dest/'DUMMY_file'
        dest.parent.mkdir(exist_ok=True,parents=True)
        dest.write_text("DUMMY")
args=['--root',cloud]
run('plan_copy',0,'archive_inventory.py','prepare',*args)
run('first_copy',0,'archive_inventory.py','copy-private',*args,'--out',D/'DUMMY_copy.json')
run('no_overwrite',2,'archive_inventory.py','copy-private',*args)
rr=D/'DUMMY_saved_development';rr.mkdir()
for f in old.rglob('DUMMY_*jsonl'):
    dest=rr/f.relative_to(old).parent/f.name.removeprefix('DUMMY_')
    dest.parent.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(f,dest)
    if 'A0_Full_Agent' in f.name:
        out=rr/'reports'/('phase2_fever_traces.jsonl' if 'fever' in f.name else 'phase2_traces.jsonl')
        out.parent.mkdir(exist_ok=True);shutil.copyfile(f,out)
import extract_eval_metrics as em
(rr/'phase2_reproducibility_manifest.json').write_text(json.dumps(dict(m,completed_systems_ood=em.SYSTEMS,completed_systems_fever=em.SYSTEMS)))
run('archived_dev',0,'validate_run_rows.py','--root',rr,'--split','dev')
run('partial_never_passes',1,'validate_run_rows.py','--root',rr,'--split','dev','--partial')
import evaluation_diagnostics as ed
synthetic=[dict(claim_id="DUMMY_"+str(i),entities=["quartz"],claim_text="DUMMY crystal",source_suite="liar",kb_answerable=i<2,gold_evidence_ids=["doc_DUMMY_1"] if i==0 else []) for i in range(3)]
docs=[dict(doc_id="doc_DUMMY_1",entities=[],title="Quartz",text="Crystal")]
refs,kinds=ed.relevance(synthetic,docs)
assert kinds=={'DUMMY_0':'existing','DUMMY_1':'silver'}
refs2,kinds2=ed.relevance(synthetic,docs,[dict(claim_id="DUMMY_1",adjudicated_gold_doc_ids="doc_DUMMY_1")])
assert refs==refs2 and kinds2["DUMMY_1"]=="human"
raw=[dict(**r,verdict='Real' if i==0 else 'Not Enough Info',judge=dict(faithful=i!=0,answer_relevant=i==0,citation_supported_count=1,total_citations_checked=2),schema_failure=False,latency_ms=100*i,rewrites=0,retrieved_doc_ids=['doc_DUMMY_1'] if i==0 else []) for i,r in enumerate(synthetic)]
metrics=ed.summary(raw,{r['claim_id']:r['verdict'] for r in raw},refs,kinds)
assert metrics['accuracy']['point']==1 and metrics['false_nei_rate']['point']==.5 and metrics['recall@5']['point']==.5 and metrics['citation_precision']['point']==.5
assert metrics['p50_latency_ms']['point']==metrics['mean_latency_ms']['point']==100
assert metrics['avg_rewrites']['point']==0 and metrics['citation_existence_defaults']==3 and metrics['answer_relevancy']['point']==1/3
assert metrics['p95_latency_ms']['point']==190 and metrics['retry_recovery_rate']['ci95'] is None and metrics['faithfulness']['valid_resamples']==1000
raw[0].update(rewrites=2,recovered_by_rewrite=True)
raw[1].update(rewrites=1,recovered_by_rewrite=False)
again=ed.summary(raw,{r['claim_id']:r['verdict'] for r in raw},refs,kinds)
assert again['retry_recovery_rate']['point']==.5 and again['retry_recovery_rate']['n']==2 and again['avg_rewrites']['point']==1
note('PASS synthetic silver, supplied ID, ranking, recovery, operational and bootstrap checks')
args=["extract_eval_metrics.py","--run-dir",old,"--claims",old/"DUMMY_claims_v1.jsonl","--fever-claims",old/"DUMMY_fever_ext_claims_v1.jsonl","--out-json",D/"DUMMY_metrics.json","--fill-template",H/"dev_rescore_report_TEMPLATE.md","--out",D/"DUMMY_filled.md","--label","DUMMY_ONLY"]
run("extract",0,*args)
run("repeat_extraction",2,*args)
run("missing_sheet",1,"preflight_check.py","--csv",ready,"--min-kappa","0.5")
note('PASS all checks. DUMMY only. No human outcome, model score or approval.')
