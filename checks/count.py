import sys
sys.path.insert(0,'scripts')
import branch_tests as b
files=set(b.sources())
workspace=b.workspace_files()
reasons={}
rust=b.rust_cases(files,b.rust_annotations(workspace),reasons)
py=[c for c in b.python_cases(b.python_files(workspace),reasons) if c not in reasons]
nr=sum(lean for _,_,lean in rust.values())
print(nr,len(py),nr+len(py))
assert nr+len(py)<=475
