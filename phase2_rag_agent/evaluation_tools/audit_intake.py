"""Read v3 returns without modifying them. Only an adjudicated, gated full sheet gets the release name."""
import argparse,csv,datetime,hashlib,subprocess,sys,shutil
from pathlib import Path
import preflight_check as pf
H=Path(__file__).resolve().parent
def require(ok,msg):
    if not ok:raise ValueError(msg)
def read(path):
    with path.open(encoding='utf-8-sig',newline='') as fh:
        reader=csv.DictReader(fh,strict=True);fields=reader.fieldnames;rows=list(reader)
    require(fields and len(fields)==len(set(fields)) and all(None not in r and None not in r.values() for r in rows),f'{path.name}: invalid columns')
    d={r['claim_id']:r for r in rows}
    require(len(rows)==len(d) and '' not in d,f'{path.name}: blank/duplicate ID')
    return fields,d
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('stage',choices=['pilot','fallback','full']);ap.add_argument('folder',nargs='?',type=Path,default=H/'returned')
    a=ap.parse_args()
    folder=a.folder.resolve()
    dummy=folder.is_relative_to(H/'_selftest')
    require(dummy==('DUMMY' in str(folder).upper()),'Self-tests require DUMMY and _selftest')
    tag='DUMMY_' if dummy else ''
    kb=pf.load_kb_ids(pf.DEFAULT_KB_ZIP)
    seen={}
    def remember(path):
        require(path.resolve().parent==folder and path.is_file(),'Missing or linked input '+path.name)
        seen[path]=hashlib.sha256(path.read_bytes()).hexdigest()
        return path
    def unchanged():
        for p,h in seen.items():
            require(h==hashlib.sha256(p.read_bytes()).hexdigest(),'Source changed, stop and inspect')
    def batch(kind):
        suf=kind+('_400' if kind=='main' else '_25')+'.csv'
        paths=[]
        for who in 'AB':
            name='annotator_'+who+'_'+suf
            t=pf.PKG/'team_send'
            if kind!='pilot':t=t/'after_pilot'
            p=remember(folder/(tag+name))
            cols,rows=read(p);ref,base=read(t/name)
            require(cols==ref and rows.keys()==base.keys(),name+': incorrect header or assigned batch')
            for cid,r in rows.items():
                require(all(r[k]==base[cid][k] for k in pf.FIXED),f'{name} {cid}: fixed fields changed')
                label=pf.lab(r['label']);gold=pf.ids(r['gold_doc_ids']);reason=r['rationale'].strip()
                require(label in pf.LABELS and reason and (dummy or 'DUMMY' not in reason.upper()),f'{name} {cid}: missing/invalid label or rationale')
                error=pf.evidence_error(label,gold)
                require(not error and set(gold)<=kb,f'{name} {cid}: '+(error or 'unknown KB ID'))
            paths.append(p)
        return paths
    stage=a.stage
    pilot=batch('pilot' if stage=='full' else stage)
    out=(folder/'DUMMY_out' if dummy else H/'audit_out')/(tag+stage+'_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    out.mkdir(parents=True)
    print('Private record:',out)
    log=out/(tag+'validation.txt')
    def say(s):
        print(s,flush=True)
        with log.open('a',encoding='utf-8') as f:print(s,file=f)
    if dummy:say('DUMMY SOFTWARE TEST ONLY. NEVER UPLOAD OR REPORT.')
    def run(tool,*args):
        unchanged()
        cmd=[sys.executable]+(['-S'] if sys.flags.no_site else [])+['-B',str(tool),*map(str,args)]
        r=subprocess.run(cmd,capture_output=True,encoding='utf8',errors='replace')
        say(tool.name+' exit '+str(r.returncode)+'\n'+r.stdout+r.stderr)
        return r.returncode
    def measure(kind,files):
        sheet=out/(tag+kind+'_unadjudicated.csv')
        args=['full' if kind=='full' else 'pilot','--a',*[i[0] for i in files],'--b',*[i[1] for i in files]]
        require(not run(pf.PKG/'combine_annotations.py',*args,'--out',sheet),'combine failed')
        extra=['--expect','425'] if kind=='full' else ['--expect','25','--pilot']
        rc=run(pf.PKG/'compute_kappa.py','--csv',sheet,*extra)
        return rc,sheet,args
    try:
        rc,_,_=measure('pilot' if stage=='full' else stage,[pilot])
        if stage!='full':
            say('Review every disagreement manually before proceeding.' if rc==0 else 'Gate failed. Stop. Follow v3 calibration instructions.')
            return rc
        if rc:
            say('Original pilot failed. Require a successful independent fallback. Original pilot stays in the 425.')
            if measure('fallback',[batch('fallback')])[0]:return 1
        rc,sheet,args=measure('full',[pilot,batch('main')])
        if rc:return 1
        rows=read(sheet)[1]
        needed={k for k,r in rows.items() if pf.lab(r['annotator_a_label'])!=pf.lab(r['annotator_b_label'])}
        adj=folder/(tag+'adjudication.csv')
        if not adj.exists() and needed:
            say(f'{len(needed)} unresolved. Request independent adjudication. No upload sheet.');return 1
        if adj.exists():
            fields,decisions=read(remember(adj))
            require(fields==['claim_id','adjudicated_label','adjudicated_gold_doc_ids'] and decisions.keys()==needed,'Supply exactly one decision for each disagreement only')
            sheet=out/(tag+'review.csv')
            require(not run(pf.PKG/'combine_annotations.py',*args,'--adjudication',adj,'--out',sheet),'adjudication refused')
        if run(H/'preflight_check.py','--csv',sheet):return 1
        unchanged()
        release=out/(tag+'claims_audit_sheet_completed.csv')
        shutil.copyfile(sheet,release)
        say('Output SHA256 '+hashlib.sha256(release.read_bytes()).hexdigest())
        say('DUMMY ONLY' if dummy else 'Mechanical checks passed. Confirm independence, rationales and human review records before use.')
        return 0
    finally:
        for path,digest in seen.items():say(digest+'  '+path.name)
if __name__=='__main__':
    try:sys.exit(main())
    except (ValueError,OSError,KeyError,csv.Error) as e:print('INPUT STOP:',e);sys.exit(2)
