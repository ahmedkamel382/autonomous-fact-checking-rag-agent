"""In-memory diagnostic for JSON string caching. No index or notebook changes."""
import sys,json,collections,hashlib,pickle,ast
from typing import Literal,Optional,List
from pydantic import BaseModel,ConfigDict,Field
from pydantic_core import from_json
from prepare_demo import documents
from audit_project import B2,cell_texts,config
from index_verification import digest
config()
nodes=[n for n in ast.parse(cell_texts(B2)[2]['src']).body if getattr(n,'name',None)=='DocumentRecord' or (isinstance(n,ast.Assign) and getattr(n.targets[0],'id',None)=='DocTypeLabel')]
exec(compile(ast.Module(body=nodes,type_ignores=[]),'v6 Doc schema','exec'))
lines=documents().decode().splitlines()
def run(mode):
    docs=[DocumentRecord.model_validate_json(line) if mode=='restore' else DocumentRecord.model_validate(from_json(line,cache_strings=False)) for line in lines]
    attrs=('doc_id','title','publisher','language','url','publish_date','doc_type')
    # Use stored strings directly. Pickle memoizes references, canonical JSON hashes values.
    fields=[tuple(getattr(d,k) for k in attrs) for d in docs]
    alias={k:len({id(getattr(d,k)) for d in docs}) for k in attrs}
    raw=pickle.dumps(fields,protocol=5)
    return dict(mode=mode,values=digest(fields),distinct_objects=alias,size=len(raw),pickle_sha256=hashlib.sha256(raw).hexdigest())
r=[run('restore'),run('uncached JSON diagnostic')]
with open(sys.argv[1],'x') as f:json.dump(r,f,indent=2)
print(r)
