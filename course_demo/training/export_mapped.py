# Учебная копия для защиты: русские комментарии поясняют исходный алгоритм.
"""Transplant every learned tensor into the matching upstream ONNX graph, then prune country output.

Mapping is derived from exact original tensor values, never guessed from names or dimensions.
The resulting model is accepted only after independent full-split output parity validation.
"""
import os
os.environ['KERAS_BACKEND']='torch'
from pathlib import Path
import hashlib,json
import numpy as np
import torch,keras,onnx
from onnx import numpy_helper
from fast_plate_ocr.train.model import layers
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'deliverables';OUT.mkdir(exist_ok=True)
torch.set_num_threads(2)
metrics=json.loads((ROOT/'input/metrics.json').read_text(encoding='utf-8-sig'))
weights_path=ROOT/'input/best.weights.h5'
assert hashlib.sha256(weights_path.read_bytes()).hexdigest()==metrics['selected_weights_sha256']
full=keras.models.load_model(ROOT.parent/'gpu_deadline/assets/cct_xs_v2_global.keras',compile=False)
before={v.path:v.numpy().copy() for v in full.weights}
model=keras.Model(full.inputs,full.get_layer('plate').output,name='AIPARKLOG_CCT_XS_text')
text_weights={v.path for v in model.weights}
model.load_weights(weights_path)
after={v.path:v.numpy().copy() for v in full.weights}
assert set(before)==set(after)
assert any(not np.array_equal(before[n],after[n]) for n in text_weights)
source=ROOT/'cct_xs_v2_global.onnx'
net=onnx.load(source)

# Генерирует варианты layout исходного Keras-тензора: flat, transpose для матриц, две
# перестановки осей для 4D.
def variants(value):
 yield 'reshape',value.reshape(-1)
 if value.ndim==2:yield 'transpose',value.T.reshape(-1)
 if value.ndim==4:
  for perm in [(3,2,0,1),(2,3,0,1)]:yield ','.join(map(str,perm)),value.transpose(perm).reshape(-1)

# Применяет к обученному тензору найденное преобразование layout, чтобы reshape совпал с
# конкретным initializer ONNX.
def transform(value,name):
 if name=='reshape':return value.reshape(-1)
 if name=='transpose':return value.T.reshape(-1)
 return value.transpose(tuple(map(int,name.split(',')))).reshape(-1)

lookup={}
for name,value in before.items():
 # Сопоставление использует точные значения исходных весов, а не только их размеры.
 for trans,flat in variants(value):lookup.setdefault((flat.dtype.str,flat.size,hashlib.sha256(flat.tobytes()).hexdigest()),[]).append((name,trans))
map_rows=[];covered=set()
for init in net.graph.initializer:
 original=numpy_helper.to_array(init)
 key=(original.dtype.str,original.size,hashlib.sha256(original.reshape(-1).tobytes()).hexdigest())
 matches=lookup.get(key,[])
 if not matches:continue
 names={n for n,t in matches}
 # Неоднозначное соответствие нельзя выбирать произвольно.
 if len(names)!=1:raise ValueError('Ambiguous weight identity: '+init.name)
 name=next(iter(names));options=[transform(after[n],trans).reshape(original.shape) for n,trans in matches]
 if any(not np.array_equal(options[0],a) for a in options[1:]):raise ValueError('Ambiguous weight layout: '+name)
 init.CopyFrom(numpy_helper.from_array(options[0].copy(),name=init.name))
 covered.add(name)
 map_rows.append({'initializer':init.name,'keras_weight':name,'layout':matches[0][1],'changed':not np.array_equal(original,options[0]),'shape':list(original.shape)})
if covered!=set(before):raise ValueError('Some original model weights were not mapped: '+str(set(before)-covered))
if not text_weights.issubset(covered):raise ValueError('Unmapped text branch weights')
stage=OUT/'full_candidate.temporary.onnx'
onnx.save(net,stage)
input_names=[i.name for i in net.graph.input]
path=OUT/'plate_ocr.onnx'
# Из полного графа извлекается только выход распознавания plate.
onnx.utils.extract_model(str(stage),str(path),input_names,['plate'],check_model=True)
stage.unlink()
network=onnx.load(path)
network.doc_string='AIPARKLOG CCT-XS v2 OCR text branch, selected epoch 37. Raw uint8 RGB NHWC; internal rescaling.'
for node in network.graph.node:
 node.doc_string='';del node.metadata_props[:]
for value in list(network.graph.input)+list(network.graph.output)+list(network.graph.value_info):
 value.doc_string='';del value.metadata_props[:]
del network.metadata_props[:]
onnx.helper.set_model_props(network,{'source_weights_sha256':metrics['selected_weights_sha256'],'dataset_sha256':metrics['dataset_sha256'],'architecture':'cct-xs-v2-global-text','deployment_state':'candidate_not_deployed'})
onnx.checker.check_model(network,full_check=True)
onnx.save_model(network,path,save_as_external_data=False)
report={'method':'exact_value_mapping_to_upstream_graph','upstream_onnx_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
 'source_weights_sha256':metrics['selected_weights_sha256'],'weights_in_full_original':len(before),'weights_in_text_model':len(text_weights),
 'mapped_original_weights':len(covered),'mapped_initializers':len(map_rows),'mapping':map_rows,
 # Проверка ONNX-структуры не заменяет отдельную parity-проверку выходов.
 'output_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'output_bytes':path.stat().st_size,'parity_validation_required':True}
(OUT/'export_mapping.json').write_text(json.dumps(report,indent=2))
print(json.dumps({k:v for k,v in report.items() if k!='mapping'},indent=2))
