"""Read only two development archives. No evaluation or model calls. Never reads test prediction files."""
import argparse,csv,hashlib,json,math,re,subprocess,sys
from pathlib import Path
import numpy as np
import extract_eval_metrics as e
import evaluation_diagnostics as extra
from audit_project import matrix
from verify_bundle_manifest import sha256
H=Path(__file__).resolve().parent
def check(v,msg):
    if not v:raise ValueError(msg)
def validate(tool,*args):
    code=subprocess.run([sys.executable,*(["-S"] if sys.flags.no_site else []),"-B",str(H/tool),*map(str,args)]).returncode
    check(code==0,tool+' failed')
def stats(ids,gt,pm):
    pairs=np.array([[e.LABELS3.index(gt[k]),e.LABELS3.index(pm[k])] for k in ids],dtype=np.int64)
    seq=pairs[:,0]*3+pairs[:,1];n=len(seq)
    d=matrix(np.bincount(seq,minlength=9).reshape(3,3).tolist())
    d['macro_precision']=sum(d['precision'])/3;d['macro_recall']=sum(d['recall'])/3
    # 1000 independent n-out-of-n samples, same order and generator as Cell 9
    samp=seq[np.random.default_rng(42).integers(0,n,size=(1000,n))]
    counts=np.stack([(samp==i).sum(1) for i in range(9)],axis=1).reshape(-1,3,3)
    tp=np.diagonal(counts,axis1=1,axis2=2);den=counts.sum(1)+counts.sum(2)
    f1=2*tp/np.maximum(1,den)
    for name,x in [('macro_f1',f1.mean(1)),('f1_fake',f1[:,1]),('accuracy',tp.sum(1)/n)]:
        d[name+'_ci95']=np.percentile(x,[2.5,97.5]).tolist()
    return d
def values(row,fields):
    return [row.get(x) for x in fields]
def run(root,audit,before,dummy,issues):
    if not dummy:validate('verify_bundle_manifest.py','--bundle',root,'--expect-split','dev')
    reports=root/'reports';ev=root/'eval_runs/v2_5'
    def get(folder,name):
        path=folder/(('DUMMY_' if dummy else '')+name)
        check(path.resolve().is_relative_to(root) and path.name==('DUMMY_' if dummy else '')+name,'unexpected file '+path.name)
        return path
    result={};pred={};identities={}
    docs=[] if dummy else e.load_jsonl(root/'kb_v1/documents.jsonl')
    for fever in [True,False]:
        split='fever_dev' if fever else 'dev'
        prefix='phase2_fever_' if fever else 'phase2_'
        path=get(root,('fever_ext_' if fever else '')+'claims_v1.jsonl')
        claims=[c for c in e.load_jsonl(path) if c.get('split')=='dev']
        idx={c['claim_id']:c for c in claims}
        check(len(idx)==len(claims)==150,'incomplete/duplicate dev pool')
        identities[split]={k:values(c,['source_suite','claim_text','kb_answerable','original_label','source_row_id']) for k,c in idx.items()}
        if not dummy and not fever:
            check(all(r['claim_id'] in idx and idx[r['claim_id']]['claim_text']==r['claim_text'] for r in audit if r['split']=='dev'),'audit and run differ')
        gt,provisional=e.gt_map(claims,None if before or fever else audit)
        if not dummy:gold,kinds=extra.relevance(claims,docs,None if before or fever else audit)
        expected=(150,0) if fever or (not before and not dummy) else (125,100)
        check((len(gt),provisional)==expected,f'{split}: expected n and provisional {expected}, got {len(gt)}, {provisional}')
        rows=e.read_csv(get(reports,prefix+'ablation_report.csv'))
        tests=e.read_csv(get(reports,prefix+'mcnemar_tests.csv'))
        table={r['system']:r for r in rows}
        check(len(rows)==8 and set(table)==set(e.SYSTEMS) and all(r['split']==split for r in rows),'wrong system matrix or split')
        d=result[split]={'provisional':provisional,'n':len(gt),'systems':{},'mcnemar':{}}
        maps=pred[split]={}
        def compare(name,expected,actual,tol=.000051):
            ok=expected==actual if expected is None else isinstance(actual,(int,float)) and abs(expected-actual)<tol
            if not ok:issues.append(f"{'original' if before else 'second'} {split} {name}: calculated {expected}, report {actual}")
        for system,row in table.items():
            name=e.SHORT[system]
            path=get(ev,system+'_'+split+'.jsonl');raw=e.load_jsonl(path)
            pm=maps[name]={r['claim_id']:r['verdict'] for r in raw}
            check(len(raw)==len(pm)==150 and pm.keys()==idx.keys() and set(pm.values())<=set(e.LABELS3),'incomplete prediction set '+name)
            bad=[r for r in raw if e.corrupted(r)]
            known=before and not fever and name=='A5' and len(bad)==1 and bad[0]['claim_id']=='C0390' and bad[0].get('errors')==['supervisor_fallback:ResponseError'] and not bad[0].get('schema_failure')
            check(not bad or known,'unexpected errored record '+name)
            scored=[r for r in raw if r['claim_id'] in gt]
            x=stats([r['claim_id'] for r in scored],gt,pm)
            x.update(export=row,input_sha256=sha256(path),original_A5_exception=bool(known))
            d['systems'][name]=x
            compare(name+' n',x['n'],row['n_scored']);compare(name+' Macro-F1',x['macro_f1'],row['macro_f1_3class'])
            compare(name+' Fake F1',x['f1'][1],row['f1_fake'])
            for key in ['macro_f1_ci95','f1_fake_ci95']:
                ci=row.get(key)
                if dummy:continue # inherited synthetic intervals are placeholders
                bounds=json.loads(ci)
                check(len(bounds)==2,'bad interval')
                for calc,val in zip(x[key],bounds):compare(name+' '+key,calc,val)
            if not dummy:
                diag=x['diagnostics']=extra.summary(raw,gt,gold,kinds)
                for metric in ['recall@5','recall@10','mrr@10','ndcg@10','context_precision','schema_failure_rate',
                               'answer_relevancy','citation_existence','retry_recovery_rate','guardrail_block_rate']:
                    compare(name+' '+metric,diag[metric]['point'],row[metric])
                compare(name+' avg rewrites',diag['avg_rewrites']['point'],row['avg_rewrites'],.000501)
                compare(name+' median latency',diag['p50_latency_ms']['point'],row['p50_latency_ms'],.051)
                for flag,metric in [(False,'nei_recall'),(True,'false_nei_rate')]:
                    subset=[r for r in scored if bool(r['kb_answerable'])==flag]
                    compare(name+' '+metric,sum(r['verdict']==e.LABELS3[2] for r in subset)/max(1,len(subset)),row[metric])
                judges=[r['judge'] for r in scored if isinstance(r.get('judge'),dict)]
                sup=sum(j['citation_supported_count'] for j in judges)
                citations=sum(j['total_citations_checked'] for j in judges)
                x['judge_counts']=[len(judges),sup,citations]
                compare(name+' faithfulness',sum(j['faithful'] for j in judges)/len(judges) if judges else None,row['faithfulness'])
                compare(name+' citations',(sup/citations if citations else 1) if judges else None,row['citation_precision'])
                compare(name+' p95',float(np.percentile([r['latency_ms'] for r in raw],95)),row['p95_latency_ms'],.051)
            if name=='A0':
                d['gates']={title:dict(value=row[col],minimum=e.passes(row[col],lo,op),stretch=e.passes(row[col],hi,op)) for title,col,lo,hi,op in e.GATES}
        tm={r['comparison']:r for r in tests}
        check(len(tm)==len(tests)==7,'incomplete paired tests')
        for system in e.SYSTEMS:
            name=e.SHORT[system]
            if name=='A0':continue
            cmp=tm['A0 vs '+system]
            a,b=maps['A0'],maps[name]
            n10=sum(a[i]==g and b[i]!=g for i,g in gt.items())
            n01=sum(a[i]!=g and b[i]==g for i,g in gt.items())
            stat,p,exact=e.mcnemar(n10,n01)
            z=d['mcnemar'][name]=dict(n10_a_better=n10,n01_b_better=n01,statistic=stat,p_value=p,exact=exact,significant_p05=p<.05)
            for k,v in z.items():
                if isinstance(v,bool):
                    if str(v).lower()!=str(cmp[k]).lower():issues.append(name+' '+k)
                else:compare(name+' '+k,v,cmp[k],.00000051 if k=='p_value' else .000051)
    return result,pred,identities
def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('original','audited','out'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--audit',type=Path)
    a=p.parse_args();orig,new,out=[v.resolve() for v in (a.original,a.audited,a.out)]
    paths=(orig,new,out)
    dummy=any('DUMMY' in str(x).upper() or x.is_relative_to(H/'_selftest') for x in paths)
    if dummy:
        check(not a.audit and all('DUMMY' in str(x).upper() and x.is_relative_to(H/'_selftest') for x in paths),'never mix DUMMY and real files')
        audit=None
    else:
        check(a.audit and not a.audit.resolve().is_relative_to(H/'_selftest') and a.audit.name=='claims_audit_sheet_completed.csv' and orig!=new,'two real archives and a signed-off completed sheet required')
        validate('preflight_check.py','--csv',a.audit)
        with a.audit.open(encoding='utf-8-sig',newline='') as f:audit=list(csv.DictReader(f))
    check(not out.exists() and not any(out.is_relative_to(x) for x in [orig,new]),'supply a new output directory outside input archives')
    issues=[]
    x,pm,i=run(orig,audit,True,dummy,issues);y,qm,j=run(new,audit,False,dummy,issues)
    check(i==j,'claim content differs between runs')
    delta={};changes={}
    title='DUMMY SOFTWARE TEST ONLY' if dummy else 'Development comparison'
    text=['# '+title,'','The tables show original and second scores. A different label set or denominator changes the task. Paired tests compare systems within each run only.','']
    for split in x:
        a1=x[split];b1=y[split]
        text+=['## '+split,'',f"Scored {a1['n']} and {b1['n']}. Provisional {a1['provisional']} and {b1['provisional']}.",'','|System|Original F1|Second F1|Change|Second accuracy|Precision (macro)|Recall (macro)|A0 comparison p|','|---|---:|---:|---:|---:|---:|---:|---:|']
        for name in pm[split]:
            k=split+'/'+name
            changes[k]=[cid for cid,v in pm[split][name].items() if qm[split][name][cid]!=v]
            if changes[k] and not(k=='dev/A5' and changes[k]==['C0390'] and a1['systems'][name]['original_A5_exception']):issues.append(k+' changed predictions')
            l,r=a1['systems'][name],b1['systems'][name]
            delta[k]={col:val-l['export'][col] for col,val in r['export'].items() if isinstance(val,(int,float)) and isinstance(l['export'].get(col),(int,float))}
            for col in ['accuracy','macro_f1','macro_precision','macro_recall','coverage']:delta[k][col]=r[col]-l[col]
            pval='—' if name=='A0' else format(b1['mcnemar'][name]['p_value'],'.4g')
            text.append(f"|{name}|{l['macro_f1']:.4f}|{r['macro_f1']:.4f}|{delta[k]['macro_f1']:+.4f}|{r['accuracy']:.4f}|{r['macro_precision']:.4f}|{r['macro_recall']:.4f}|{pval}|")
        text+=['','|A0 measure|Original|Second|Minimum met|Stretch met|','|---|---:|---:|---|---|']
        for title2,g in b1['gates'].items():text.append(f"|{title2}|{a1['gates'][title2]['value']}|{g['value']}|{g['minimum']}|{g['stretch']}|")
        text+=['']
    data={'scope':title,'original':x,'second':y,'deltas':delta,'changed_verdicts':changes,'issues':issues,'audit_sha256':sha256(a.audit) if a.audit else None}
    text+=['## Consistency checks','',*(['STOP • '+q for q in issues] or ['Internal checks passed. Review index provenance and the saved run log separately.'])]
    out.mkdir(parents=True)
    prefix='DUMMY_' if dummy else ''
    (out/(prefix+'comparison.json')).write_text(json.dumps(data,indent=2,allow_nan=False),encoding='utf-8')
    (out/(prefix+'comparison.md')).write_text('\n'.join(text)+'\n',encoding='utf-8')
    print(title,'16 systems per archive, 14 paired tests per archive. Issues:',len(issues),issues[:4])
    return int(bool(issues))
if __name__=='__main__':
    try:sys.exit(main())
    except (ValueError,KeyError,TypeError,OSError,RuntimeError) as e1:print('STOP',e1);sys.exit(2)
