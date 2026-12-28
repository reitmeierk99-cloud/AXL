"""Recreate the pinned synthetic CPU first-batch control; output locally only.

The output directory contains raw synthetic model/checkpoint data. Do not
commit that directory. Only receipt.json (logits and digests) is shareable.
"""
import hashlib,json,sys,subprocess
from pathlib import Path

ROOT=Path.cwd()

def run(*args):
    p=subprocess.run([sys.executable,'-B','-m','axl',*map(str,args)],cwd=ROOT,check=True,capture_output=True,text=True)
    return json.loads(p.stdout)

def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()

def hash_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main(out):
    OUT=Path(out).resolve()
    OUT.mkdir(parents=True,exist_ok=False)
    reports={}
    for dtype in ('f32','f64'):
        folder=OUT/dtype
        subprocess.run([sys.executable,'-B','-m','verification.carton_classifier','prepare',str(folder)],check=True,cwd=ROOT)
        source=folder/'model.axl'
        source.write_text(source.read_text().replace('@v0_2','@v0_2\nruntime cpu '+dtype,1).replace('trainable [p.*]','trainable [p.w1,p.w2,p.b2]'))
        plan=run('plan',source,'--recipe','inspect','--target','torch-cpu')
        assert plan['passed'],plan
        preview=run('preview',source,'--recipe','inspect','--split','train','--batch',1)
        ids=[r['id'] for r in preview['rows']]
        inputs={'x':[r['inputs']['x'] for r in preview['rows']]}
        batch=folder/'batch.json';batch.write_text(json.dumps(inputs))
        initial_logits=run('run',source,'--entry','CartonClassifier.forward','--inputs',batch,'--target','torch-cpu')
        out=folder/'one.model.json'; cp=folder/'one.checkpoint.json'
        receipt=run('build',source,'--recipe','inspect','--target','torch-cpu','--max-steps',1,'--audit-updates','--model-out',out,'--checkpoint',cp)
        u,=receipt['updates']; assert u['ids']==ids, (u['ids'],ids)
        assert set(u['gradients'])=={'p.w1','p.w2','p.b2'}
        model=json.loads(out.read_text())['payload']; assert model['parameters']['p']['b1']['data']==[0.]*16
        post=run('predict',source,'--entry','CartonClassifier.forward','--inputs',batch,'--model',out,'--target','torch-cpu')
        probe=run('probe',source,'--recipe','inspect','--target','torch-cpu')
        assert probe['frozen_unchanged'] and probe['parameters']['p.b1']['changed'] is False
        assert all(x['device']=='cpu' for x in probe['parameters'].values())
        assert all(x['device']=='cpu' for x in probe['sample'].values())
        reports[dtype]={'source_sha256':hash_file(source),'train_sha256':hash_file(folder/'train.json'),'batch_ids':ids,'batch_sha256':digest(inputs),'labels_sha256':digest([r['inputs']['labels'] for r in preview['rows']]),'environment':receipt['environment'],'loss_before':u['loss'],'loss_after':u['after'],'initial_logits':initial_logits['result'],'updated_logits':post['result'],'initial_selected_sha256':digest(u['initial_weights']),'gradient_sha256':digest(u['gradients']),'updated_selected_sha256':digest(u['weights']),'moments_sha256':digest(u['moments']),'parameter_probes':probe['parameters'],'sample_shapes':{n:dict(shape=x['shape'],device=x['device']) for n,x in probe['sample'].items()},'frozen_b1_unchanged':True,'model_sha256':hash_file(out),'checkpoint_sha256':hash_file(cp)}
        (folder/'raw.update.json').write_text(json.dumps(u,indent=2))
    (OUT/'receipt.json').write_text(json.dumps(reports,indent=2,sort_keys=True,allow_nan=False)+'\n')
    print(json.dumps({k:{'loss':v['loss_before'],'after':v['loss_after'],'environment':v['environment'],'frozen':v['frozen_b1_unchanged'],'batch_count':len(v['batch_ids'])} for k,v in reports.items()},indent=2))

if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python -m verification.cpu_placement_receipt NEW_OUTPUT_DIRECTORY")
    main(sys.argv[1])
