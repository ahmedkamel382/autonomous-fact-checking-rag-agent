"""Build a restricted, documents-only reading aid. No rating sheets or claim files."""
from pathlib import Path
import hashlib,json,argparse,zipfile
from audit_project import BUNDLE,KB,HERE,check
FIELDS=('doc_id','title','publisher','publish_date','url','license','sha256','text')
MEMBER='documents.jsonl'
def material():
    with zipfile.ZipFile(BUNDLE) as z:
        raw=z.read('FactChecking_RAG_Phase2_Outputs/kb_v1/documents.jsonl')
    check(hashlib.sha256(raw).hexdigest()==KB,'original KB digest')
    rows=[json.loads(line) for line in raw.splitlines()]
    check(len(rows)==len({d['doc_id'] for d in rows})==3477,'wrong document pool')
    check(all(hashlib.sha256(d['text'].encode()).hexdigest()==d['sha256'] for d in rows),'text changed')
    return b''.join((json.dumps({k:d[k] for k in FIELDS},ensure_ascii=False,separators=(',',':'))+'\n').encode() for d in rows)
def validate(dest):
    with zipfile.ZipFile(dest) as z:
        check(z.namelist()==[MEMBER] and z.testzip() is None and z.read(MEMBER)==material(),'documents-only comparison')
        return hashlib.sha256(z.read(MEMBER)).hexdigest()
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    dest=a.out.resolve()
    check(dest.parent==HERE/'grounding_support' and dest.suffix=='.zip' and not dest.exists(),'new zip under grounding_support only')
    dest.parent.mkdir(exist_ok=True)
    data=material()
    with zipfile.ZipFile(dest,'x') as z:
        i=zipfile.ZipInfo(MEMBER,date_time=(2026,12,18,0,0,0))
        z.writestr(i,data,compress_type=zipfile.ZIP_DEFLATED,compresslevel=6)
    print(dest.name,validate(dest),dest.stat().st_size)
