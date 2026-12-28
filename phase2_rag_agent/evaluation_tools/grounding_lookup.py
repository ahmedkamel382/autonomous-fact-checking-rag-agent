"""Read a stored KB document by ID. Use this offline with grounding_documents.zip."""
import argparse,hashlib,json,sys,zipfile
from pathlib import Path
SHA='57a15a6b4f00bb2fb29a70449053092b75197d985123bfe4b9f9bad653226e26'
def main():
    p=argparse.ArgumentParser(description=__doc__)
    how=p.add_mutually_exclusive_group(required=True)
    how.add_argument('--doc-id',help='One document ID from the citation column')
    how.add_argument('--check',action='store_true',help='Verify the archive without printing document contents')
    a=p.parse_args()
    with zipfile.ZipFile(Path(__file__).with_name('grounding_documents.zip')) as z:
        if z.namelist()!=['documents.jsonl'] or z.getinfo('documents.jsonl').file_size>35000000:
            sys.exit('Unexpected bundle. Ask the coordinator for the original pair of files.')
        raw=z.read('documents.jsonl')
    if hashlib.sha256(raw).hexdigest()!=SHA:sys.exit('Document checksum mismatch. Contact the coordinator.')
    found=None;seen=set()
    for line in raw.splitlines():
        d=json.loads(line)
        if d['doc_id'] in seen or hashlib.sha256(d['text'].encode()).hexdigest()!=d['sha256']:
            sys.exit('Duplicate or changed document. Contact the coordinator.')
        seen.add(d['doc_id'])
        if d['doc_id']==a.doc_id:found=d
    if len(seen)!=3477:sys.exit('Incomplete archive.')
    if a.check:print('Verified 3,477 stored documents. No claim or rating files.');return
    if not found:sys.exit('No matching document. Check the ID with the coordinator before rating.')
    for k in ['doc_id','title','publisher','publish_date','url','license']:
        print(k,found[k],sep='  ')
    print('\nStored text\n')
    print(found['text'])
    if len(found['text'])>=15000:print('\nThe stored document may be truncated.')
if __name__=='__main__':main()
