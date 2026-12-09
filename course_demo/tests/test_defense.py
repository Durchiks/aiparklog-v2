# Учебная копия для защиты: русские комментарии поясняют исходный алгоритм.
"""Executable defense checks for actual inference, data integrity and metric arithmetic."""
from pathlib import Path
import csv,json,sys,tempfile,threading,unittest
from http.server import ThreadingHTTPServer
from urllib.request import Request,urlopen
from urllib.error import HTTPError
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from demo import Demo,make_handler
from compare_models import load_dataset,image_path,load_image
from audit_predictions import audit
from project_ocr import edit_distance,eligible_ocr_vote,score

class DefenseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.demo=Demo()
        cls.server=ThreadingHTTPServer(('127.0.0.1',0),make_handler(cls.demo))
        cls.thread=threading.Thread(target=cls.server.serve_forever,daemon=True);cls.thread.start()
        cls.base='http://127.0.0.1:'+str(cls.server.server_port)
        cls.row=next(iter(cls.demo.samples.values()))
        with (ROOT/'evidence/local_predictions.csv').open(encoding='utf-8-sig') as f:cls.records=list(csv.DictReader(f))
    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown();cls.server.server_close();cls.thread.join(3)
    def request(self,path,data=None,token=True,headers=None):
        h={'X-Demo-Token':self.demo.token} if token else {};h.update(headers or {})
        return urlopen(Request(self.base+path,data=data,headers=h),timeout=30)
    def test_01_dataset_scope(self):
        self.assertEqual(len(load_dataset()['samples']),6523)
        self.assertEqual(len(self.demo.samples),987)
        self.assertEqual(len(self.records),2961)
    def test_02_saved_crop_actual_inference(self):
        with self.request('/api/predict-sample',json.dumps({'id':self.row['sample_id']}).encode()) as r:data=json.load(r)
        for key,p in data['predictions'].items():
            expected=next(x for x in self.records if x['sample_id']==self.row['sample_id'] and x['model']==key)
            self.assertEqual(p['raw'],expected['prediction'])
    def test_03_uploaded_crop_actual_inference(self):
        with self.request('/api/predict-upload',image_path(self.row).read_bytes()) as r:data=json.load(r)
        expected=self.demo.models.predict(load_image(self.row))
        self.assertIsNone(data['expected'])
        self.assertEqual({k:v['raw'] for k,v in data['predictions'].items()},{k:v['raw'] for k,v in expected.items()})
    def test_04_routes_cannot_read_arbitrary_files(self):
        for route in ['/../models/manifest.json','/api/image?id=../../models/manifest.json']:
            with self.assertRaises(HTTPError) as caught:self.request(route)
            self.assertEqual(caught.exception.code,404)
    def test_05_bad_image_token_and_host(self):
        cases=[('/api/predict-upload',b'not an image',True,None,400),('/api/predict-upload',b'x',False,None,403),('/api/summary',None,True,{'Host':'untrusted.invalid'},403)]
        for path,data,token,headers,code in cases:
            with self.assertRaises(HTTPError) as caught:self.request(path,data,token,headers)
            self.assertEqual(caught.exception.code,code)
    def test_06_independent_csv_recount(self):
        counts=audit(ROOT/'evidence/local_predictions.csv')
        self.assertEqual({k:v['exact'] for k,v in counts.items()},{'baseline_xs':523,'finetuned_xs':968,'alternative_s':378})
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'incomplete.csv'
            with p.open('w',newline='',encoding='utf-8-sig') as f:
                w=csv.DictWriter(f,fieldnames=list(self.records[0]));w.writeheader();w.writerows(self.records[:-1])
            with self.assertRaises(ValueError):audit(p)
    def test_07_metric_arithmetic_and_abstention(self):
        # Synthetic format examples, not records from the private dataset.
        correct={'raw':'01A111AA','confidence':.99,'min_char_confidence':.98}
        wrong={'raw':'01A112AA','confidence':.99,'min_char_confidence':.98}
        rejected={'raw':'PARTIAL','confidence':.99,'min_char_confidence':.98}
        m=score([('01A111AA',correct),('01A111AA',wrong),('01A111AA',rejected)],.85)
        self.assertEqual(m['exact'],1);self.assertEqual(m['correct_votes'],1);self.assertEqual(m['false_votes'],1);self.assertEqual(m['abstained'],1)
        self.assertAlmostEqual(m['vote_precision'],.5);self.assertAlmostEqual(m['vote_coverage'],2/3)
        self.assertFalse(eligible_ocr_vote(rejected,.85));self.assertEqual(edit_distance('AB','AC'),1)
    def test_08_html_and_original_image(self):
        with self.request('/',token=False) as r:
            page=r.read().decode();self.assertNotIn('__LOCAL_TOKEN__',page);self.assertIn(self.demo.token,page)
        with self.request('/api/image?id='+self.row['sample_id']) as r:self.assertEqual(r.read(),image_path(self.row).read_bytes())

if __name__=='__main__':unittest.main(verbosity=2)
