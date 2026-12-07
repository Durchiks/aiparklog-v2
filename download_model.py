"""Download pinned public FastPlateOCR CCT v2 assets from the official release."""
import argparse
import hashlib
import os
from pathlib import Path
import tempfile
import urllib.request

ASSETS = {'xs': ('cct_xs_v2_global.onnx', '8031afb5fdc6b4d80462c9d542f1284ebd2cfddf5dbacd62609848d7e2855f44'), 's': ('cct_s_v2_global.onnx', '384bbbd2cea3ef54761d3df70822ef3a349ee1a112aeafddbe0e3ba06bc6e47b')}
BASE = 'https://github.com/ankandrew/cnn-ocr-lp/releases/download/arg-plates/'

def download(model,folder):
    name,expected=ASSETS[model]
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    target=folder/name
    if target.exists():
        if hashlib.sha256(target.read_bytes()).hexdigest()!=expected:raise ValueError('Existing model checksum mismatch')
        return target
    fd,temporary=tempfile.mkstemp(prefix='.model-',dir=folder)
    try:
        with os.fdopen(fd,'wb') as handle, urllib.request.urlopen(BASE+name,timeout=45) as response:
            if response.status!=200:raise ValueError('Model download failed')
            total=0
            while True:
                chunk=response.read(131072)
                if not chunk:break
                total+=len(chunk)
                if total>30*1024*1024:raise ValueError('Model exceeds size limit')
                handle.write(chunk)
        if hashlib.sha256(Path(temporary).read_bytes()).hexdigest()!=expected:
            raise ValueError('Downloaded model checksum mismatch')
        Path(temporary).replace(target)
    finally:Path(temporary).unlink(missing_ok=True)
    return target

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model',choices=ASSETS,default='xs')
    parser.add_argument('--directory',type=Path,default=Path('models'))
    args=parser.parse_args();print(download(args.model,args.directory))
