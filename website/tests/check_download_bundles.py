"""Check ZIP integrity, static HTTP serving and portable/browser action parity."""
from pathlib import Path
import hashlib
import importlib.util
import io
import json
import subprocess
import sys
import tempfile
from types import SimpleNamespace
from zipfile import ZipFile
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from policy_manifolds.server import AppHandler
from policy_manifolds.paths import ENVIRONMENTS

class FakeSocket:
    def __init__(self, request):self.input=io.BytesIO(request);self.output=io.BytesIO()
    def makefile(self,*args,**kwargs):return self.input
    def sendall(self,data):self.output.write(data)

class QuietHandler(AppHandler):
    def log_message(self,*args):pass


def check():
    catalog=json.loads((ROOT/'web_dist/downloads/manifest.json').read_text())
    report=[];cases=[];expected=[];rng=np.random.default_rng(491)
    with tempfile.TemporaryDirectory() as tmp:
        for index,(env,item) in enumerate(catalog['models'].items()):
            path=ROOT/'web_dist'/item['file'];raw=path.read_bytes()
            assert hashlib.sha256(raw).hexdigest()==item['bundle_sha256'] and len(raw)==item['bytes']
            with ZipFile(io.BytesIO(raw)) as z:
                assert z.testzip() is None
                assert all('/' not in name and not name.startswith('.') for name in z.namelist())
                m=json.loads(z.read('manifest.json'))
                assert m['environment']==env
                assert hashlib.sha256(z.read('checkpoint.zip')).hexdigest()==item['checkpoint_sha256']
                for name,sha in m['files'].items():assert hashlib.sha256(z.read(name)).hexdigest()==sha
                actor=json.loads(z.read('actor.json'))
                assert z.read('actor.json')==(ROOT/'web_dist'/ENVIRONMENTS[env]['file']).read_bytes()
                assert ('normalization.pkl' in z.namelist())==item['includes_normalization']
                extracted=Path(tmp)/env;z.extractall(extracted)
            module_spec=importlib.util.spec_from_file_location(f'download_policy_{index}',extracted/'inference.py')
            module=importlib.util.module_from_spec(module_spec);module_spec.loader.exec_module(module)
            policy=module.Policy(extracted/'actor.json')
            inputs=actor['architecture'][0];stats=actor.get('observation_normalization',actor.get('observationNormalization'))
            observations=rng.normal(0,.3,size=(32,inputs))
            if stats:observations=np.asarray(stats['mean'])+observations*np.sqrt(np.asarray(stats['var'])+stats['epsilon'])
            with np.errstate(divide='raise', over='raise', invalid='raise'):
                predictions=policy.predict(observations)
            assert np.all(np.isfinite(predictions)), env
            for obs,action in zip(observations,predictions):
                cases.append({'file':ENVIRONMENTS[env]['file'],'environment':env,'observation':obs.tolist()})
                expected.append(float(action[0]) if env in ['Pendulum-v1','InvertedPendulum-v5'] else action.tolist())
            sock=FakeSocket(f"GET /{item['file']} HTTP/1.0\r\nHost: localhost\r\n\r\n".encode())
            QuietHandler(sock,('127.0.0.1',0),SimpleNamespace(),directory=str(ROOT/'web_dist'))
            header,body=sock.output.getvalue().split(b'\r\n\r\n',1)
            assert b'200 OK' in header and b'Content-type: application/zip' in header and body==raw
            report.append({'environment':env,'checkpoint_matches':True,'archive_integrity':True,'static_http_download':True,'inference_cases':len(observations),'bytes':len(raw)})
        result=subprocess.run(['node','--input-type=module','-e', '''
import fs from 'node:fs';
import {environments} from './web_dist/environments.mjs';
import {infer} from './web_dist/engine.mjs';
const models=new Map();
console.log(JSON.stringify(JSON.parse(fs.readFileSync(0,'utf8')).map(c=>{
 if(!models.has(c.environment)){const e=Object.values(environments).find(e=>e.name===c.environment);models.set(c.environment,e.decode(JSON.parse(fs.readFileSync('web_dist/'+c.file))));}
 return infer(models.get(c.environment),c.observation).action;
})));
'''],cwd=ROOT,input=json.dumps(cases),capture_output=True,text=True,check=True)
        actual=json.loads(result.stdout);assert len(actual)==len(expected)
        maximum=0.
        for case,a,b in zip(cases,actual,expected):
            np.testing.assert_allclose(a,b,rtol=1e-7,atol=1e-7,err_msg=case['environment'])
            maximum=max(maximum,float(np.max(np.abs(np.asarray(a)-np.asarray(b)))))
    return {'bundles':report,'parity_observations':len(actual),'max_action_error':maximum}

if __name__=='__main__':
    result=check()
    if len(sys.argv)>1:Path(sys.argv[1]).write_text(json.dumps(result,indent=2)+'\n')
    print(f"{len(result['bundles'])} ZIPs and HTTP downloads passed; {result['parity_observations']} inference comparisons; max action error {result['max_action_error']:.3g}")
