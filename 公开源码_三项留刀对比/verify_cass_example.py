"""Execute the authors' public two-dimensional example without opening the plot."""
import ast
import contextlib
import io
import numpy as np
from threadpoolctl import threadpool_limits
from cass_run import cass
from common import ROOT,dump,upstream

path=upstream('CASS','CASS.py')
tree=ast.parse(path.read_text('utf-8-sig'))
demo=next(node for node in tree.body if isinstance(node,ast.If))
selected=[]
for statement in demo.body:
    if isinstance(statement,ast.Assign):
        selected.append(statement)
    if isinstance(statement,ast.Assign) and isinstance(statement.value,ast.Call) and getattr(statement.value.func,'id',None)=='CASS':
        break
scope=dict(np=np,CASS=cass)
np.random.seed(42)
with contextlib.redirect_stdout(io.StringIO()),threadpool_limits(1):
    exec(compile(ast.Module(selected,[]),str(path),'exec'),scope)
syn=scope['data_new']
assert syn.shape[1]==3 and (syn[:,0]==1).all() and np.isfinite(syn).all()
dump(ROOT/'CASS原作者示例.json',dict(real=len(scope['X']),real_minority=int(scope['y'].sum()),
     synthetic=len(syn),dimensions=syn.shape[1]-1,cluster_centers=scope['x_mean'].tolist()))
