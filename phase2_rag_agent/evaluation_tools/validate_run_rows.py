"""Read a saved run only. Never starts, resumes, modifies or authorizes a notebook."""
import argparse,json,sys
from pathlib import Path
import extract_eval_metrics as e
from verify_bundle_manifest import sha256
def check(ok,msg):
    if not ok:raise ValueError(msg)
def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--root',type=Path,required=True)
    a.add_argument('--split',choices=['dev','test'],required=True)
    a.add_argument('--partial',action='store_true',help='diagnosis only, always exits nonzero')
    args=a.parse_args();root=args.root
    if not args.partial:
        manifest=json.loads((root/'phase2_reproducibility_manifest.json').read_bytes())
        check(manifest['eval_split_executed']==args.split and manifest['RUN_TEST_SPLIT'] is (args.split=='test') and manifest['config_hash']=='e80c1b57dd848ae1','wrong split/config')
        for suite in ('fever','ood'):check(sorted(manifest['completed_systems_'+suite])==sorted(e.SYSTEMS),'system manifest '+suite)
    total=0
    for split,n in [('fever_dev',150),(args.split,150 if args.split=='dev' else 350)]:
        fever=split=='fever_dev'
        claims=e.load_jsonl(root/('fever_ext_claims_v1.jsonl' if fever else 'claims_v1.jsonl'))
        selected=[c for c in claims if c['split']==('dev' if fever else split)]
        ids={c['claim_id'] for c in selected}
        check(len(ids)==len(selected)==n,'claim pool mismatch')
        for system in e.SYSTEMS:
            p=root/'eval_runs/v2_5'/f'{system}_{split}.jsonl'
            if args.partial and not p.exists():print(system,split,'absent');continue
            rows=e.load_jsonl(p);keys={r['claim_id'] for r in rows}
            errors=[r['claim_id'] for r in rows if e.corrupted(r) or r['verdict'] not in e.LABELS3]
            print(system,split,len(rows),'unique',len(keys),'expected',n,'invalid',len(errors),'SHA256',sha256(p))
            check(len(rows)==len(keys) and keys<=ids and not errors,'duplicate, unknown or errored row, preserve and escalate')
            if not args.partial:
                check(keys==ids,'incomplete set')
                if system=='A0_Full_Agent':
                    traces=e.load_jsonl(root/'reports'/('phase2_fever_traces.jsonl' if fever else 'phase2_traces.jsonl'))
                    check(len(traces)==n and {r['claim_id']:r['verdict'] for r in traces}=={r['claim_id']:r['verdict'] for r in rows},'A0 traces differ')
            total+=len(rows)
    print('Record count',total,'DIAGNOSTIC ONLY' if args.partial else 'complete ID and error checks')
    return int(args.partial)
if __name__=='__main__':
    try:sys.exit(main())
    except (OSError,ValueError,KeyError) as x:print('STOP',x);sys.exit(2)
