"""Local CCT v2 plate-crop inference. No camera, network or production-service access."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import cv2
import numpy as np
import onnxruntime as ort

ALPHABET='0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ_'

class Recognizer:
    def __init__(self,path:Path,threads:int=2):
        self.path=Path(path)
        self.sha256=hashlib.sha256(self.path.read_bytes()).hexdigest()
        options=ort.SessionOptions()
        options.intra_op_num_threads=threads
        options.inter_op_num_threads=1
        options.log_severity_level=3
        self.session=ort.InferenceSession(str(self.path),sess_options=options,providers=['CPUExecutionProvider'])
        source=self.session.get_inputs()[0]
        if source.type!='tensor(uint8)' or source.shape[1:]!=[64,128,3]:
            raise ValueError('Expected a CCT v2 RGB uint8 NHWC input')
        if not any(o.name=='plate' for o in self.session.get_outputs()):
            raise ValueError('Expected the upstream plate probability output')
        self.input_name=source.name

    def predict(self,image):
        if image is None or image.ndim!=3 or image.shape[2]!=3 or min(image.shape[:2])<8:
            raise ValueError('Input must be a decoded BGR plate crop with dimensions >= 8 pixels')
        rgb=cv2.cvtColor(cv2.resize(image,(128,64),interpolation=cv2.INTER_LINEAR),cv2.COLOR_BGR2RGB)
        tensor=np.ascontiguousarray(rgb[None],dtype=np.uint8)
        values=self.session.run(['plate'],{self.input_name:tensor})[0]
        if (values.shape!=(1,10,37) or not np.isfinite(values).all()
                or np.any(values<0) or np.any(values>1.001)):
            raise ValueError('Unsupported OCR probability output')
        matrix=values[0]
        text=''.join(ALPHABET[i] for i in matrix.argmax(-1)).rstrip('_')
        confidence=matrix.max(-1)[:max(1,len(text))]
        return {'text':text,'confidence':float(np.exp(np.log(np.maximum(confidence,1e-12)).mean())),
                'minimum_character_confidence':float(confidence.min())}

def decode(path):
    payload=Path(path).read_bytes()
    image=cv2.imdecode(np.frombuffer(payload,dtype=np.uint8),cv2.IMREAD_COLOR)
    if image is None:raise ValueError('Image could not be decoded')
    return image

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model',type=Path,required=True)
    parser.add_argument('--image',type=Path,required=True)
    args=parser.parse_args()
    recognizer=Recognizer(args.model)
    print(json.dumps({'prediction':recognizer.predict(decode(args.image)),
                      'model_sha256':recognizer.sha256,'scope':'single_plate_crop'},indent=2))

if __name__=='__main__':main()
