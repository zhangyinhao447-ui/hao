"""Execute the author's original Keras Conv1DPipeline.modelSetup, using the Torch backend."""
import ast
import contextlib
import io
import os
from types import SimpleNamespace
from common import ROOT, upstream
os.environ['KERAS_BACKEND']='torch'
os.environ['KERAS_HOME']=str(ROOT/'runtime/keras')
import keras
import numpy as np
import torch
from sklearn.preprocessing import StandardScaler

path=upstream('Flore','modelPipelines.py')
source=ast.parse(path.read_text(encoding='utf-8-sig'))
owner=next(n for n in source.body if getattr(n,'name','')=='Conv1DPipeline')
setup=next(n for n in owner.body if getattr(n,'name','')=='modelSetup')
scope={name:getattr(keras.layers,name) for name in ['Input','Conv1D','MaxPooling1D','GlobalAveragePooling1D','Dropout','Dense']}
scope.update(Model=keras.Model,Adam=keras.optimizers.Adam)
exec(compile(ast.Module([setup],[]),str(path),'exec'),scope)

def fit(x,y,domains,target,seed,epochs,logs):
    keras.backend.clear_session()
    keras.utils.set_random_seed(seed)
    standard=StandardScaler().fit(x.reshape(-1,3))
    scale=lambda a:standard.transform(a.reshape(-1,3)).reshape(a.shape).astype('f')
    x,target=scale(x),scale(target)
    labels=np.eye(3,dtype='f')[y]
    state=SimpleNamespace(config={'task_type':'classification'},X_train=x,labels_train=labels)
    with contextlib.redirect_stdout(io.StringIO()):
        scope['modelSetup'](state)
    predictions={}
    class Record(keras.callbacks.Callback):
        def on_epoch_end(self,epoch,logs=None):
            if epoch+1 in epochs:
                p=self.model.predict(target,batch_size=128,verbose=0)
                predictions[epoch+1]=np.log(np.maximum(p,1.e-30))
    state.model.fit(x,labels,batch_size=32,epochs=max(epochs),shuffle=True,
                    callbacks=[Record()],verbose=0)
    return predictions
