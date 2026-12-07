"""Measure all supplied plate crops against explicit reference labels."""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
from pathlib import Path
import platform
import time
from ocr import Recognizer,decode

def edit_distance(expected,actual):
    previous=list(range(len(actual)+1))
    for i,char in enumerate(expected,1):
        current=[i]
        for j,other in enumerate(actual,1):
            current.append(min(current[-1]+1,previous[j]+1,previous[j-1]+(char!=other)))
        previous=current
    return previous[-1]

def metrics(rows):
    if not rows:raise ValueError('Evaluation data is empty')
    characters=sum(len(row['expected']) for row in rows)
    if not characters or any(not row['expected'] for row in rows):
        raise ValueError('Every reference label must be nonempty')
    exact=sum(row['expected']==row['prediction'] for row in rows)
    edits=sum(edit_distance(row['expected'],row['prediction']) for row in rows)
    return {'crops':len(rows),'exact':exact,'exact_match':exact/len(rows),
            'character_errors':edits,'reference_characters':characters,'cer':edits/characters}

def dataset_rows(root,annotations):
    root=Path(root).resolve()
    with Path(annotations).open(encoding='utf-8-sig',newline='') as handle:
        rows=list(csv.DictReader(handle))
    if not rows:raise ValueError('Annotations are empty')
    seen=set()
    for row in rows:
        if set(row)!={'image_path','plate_text'} or not row['plate_text']:
            raise ValueError('Expected exactly image_path and nonempty plate_text columns')
        relative=Path(row['image_path'])
        path=(root/relative).resolve()
        if relative.is_absolute() or not path.is_relative_to(root) or not path.is_file():
            raise ValueError('Image path is missing or outside the dataset directory')
        if path in seen:raise ValueError('Duplicate image path')
        seen.add(path)
        yield row,path

def run(model,root,annotations,output):
    inputs=list(dataset_rows(root,annotations))
    recognizer=Recognizer(model)
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    records=[];identity=hashlib.sha256();started=time.perf_counter()
    for row,path in inputs:
        image_hash=hashlib.sha256(path.read_bytes()).hexdigest()
        identity.update(json.dumps([row['image_path'],row['plate_text'],image_hash],separators=(',',':')).encode())
        prediction=recognizer.predict(decode(path))
        records.append({'image_path':row['image_path'],'image_sha256':image_hash,
                        'expected':row['plate_text'],'prediction':prediction['text'],
                        'correct':row['plate_text']==prediction['text'],'confidence':prediction['confidence']})
    report={'scope':'labeled_plate_crops','metrics':metrics(records),'model_sha256':recognizer.sha256,
            'evaluation_input_sha256':identity.hexdigest(),'python':platform.python_version(),
            'platform':platform.platform(),'elapsed_seconds':time.perf_counter()-started,
            'preprocessing':'RGB uint8 NHWC, linear resize to 128x64',
            'limitation':'A dataset score alone does not establish unseen-plate or end-to-end passage accuracy'}
    (output/'metrics.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    with (output/'predictions.csv').open('w',encoding='utf-8',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(records[0]));writer.writeheader();writer.writerows(records)
    return report

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('model','dataset','annotations','output'):parser.add_argument('--'+key,type=Path,required=True)
    args=parser.parse_args();print(json.dumps(run(args.model,args.dataset,args.annotations,args.output),indent=2))

if __name__=='__main__':main()
