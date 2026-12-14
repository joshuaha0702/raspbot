#!/usr/bin/env python3
"""speed100 current RGB experiment; source snapshot read-only, no robot operations."""
import argparse, ast, copy, hashlib, json, os, random, sys, time
from collections import deque
from pathlib import Path
os.environ.setdefault('MPLCONFIGDIR','/tmp/raspbot-pi-mpl')
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
import onnx
import onnxruntime as ort
ROOT=Path(__file__).resolve().parents[1]
SNAP=ROOT/'pi_snapshot_20261210'
OUT=ROOT/'analysis/pi_current_rgb_20261210'
STATUS=SNAP/'EXPERIMENT_STATUS.md'
NAMES=['FWD','RIGHT','LEFT','STOP']

def write_json(p,v):
    p=Path(p); tmp=p.with_suffix(p.suffix+'.tmp'); tmp.write_text(json.dumps(v,ensure_ascii=False,indent=2)); tmp.replace(p)
def status(message):
    STATUS.write_text('# speed100 current-frame RGB CNN experiment\n\n'+message+'\n\nUpdated: '+time.strftime('%Y-%m-%d %H:%M:%S %Z')+'\n')
    print(message,flush=True)
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def policy_classes():
    # Execute only these audited pure inference definitions, never the deployment main/robot code.
    p=SNAP/'pi_code/drive/drive_policy_1207_us.py'
    tree=ast.parse(p.read_text()); wanted={'_check_offsets','UltrasonicFilter','InputBuilder','Policy','preprocess'}
    defs=[n for n in tree.body if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name in wanted]
    env=dict(np=np,ort=ort,deque=deque,os=os,json=json,FWD=0,RIGHT=1,LEFT=2,STOP=3,
             US_MEDIAN=3,US_CLIP_MM=1000.,NAMES=NAMES)
    try:
        sys.path.insert(0,'/tmp/raspbot-cv2'); import cv2
        env['cv2']=cv2
    except ImportError: pass
    exec(compile(ast.Module(body=defs,type_ignores=[]),str(p),'exec'),env)
    return env

def metrics(y,pred):
    cm=np.zeros((4,4),dtype=np.int64); np.add.at(cm,(y,pred),1)
    r=[float(100*cm[k,k]/cm[k].sum()) if cm[k].sum() else None for k in range(4)]
    return dict(n=len(y),accuracy=float(100*np.mean(y==pred)),fwd_left_mean_recall=float(np.mean([r[0],r[2]])) if r[0] is not None and r[2] is not None else None,
                recall=dict(zip(NAMES,r)),support=cm.sum(1).tolist(),confusion=cm.tolist())

def prepare():
    OUT.mkdir(parents=True,exist_ok=True)
    cfg=json.loads((SNAP/'pi_models/spd100.json').read_text())
    manifest=json.loads((SNAP/'manifest.json').read_text())
    for entry in manifest: assert sha(SNAP/entry['path'])==entry['sha256'],entry['path']
    split=cfg['split']; train=[Path(p).name for p in split['train_laps']]; val=[Path(p).name for p in split['val_laps']]
    assert len(train)==50 and len(val)==12 and not set(train)&set(val)
    laps={}; hashes={}
    for name in train+val:
        p=SNAP/'human_laps'/name
        matches=[e for e in manifest if e['path']=='human_laps/'+name]
        assert len(matches)==1 and matches[0]['valid']
        with np.load(p,allow_pickle=False) as z:
            d={k:z[k].copy() for k in z.files}
        cc=json.loads(str(d['config']))
        for k in ['control_hz','camera_pan','camera_tilt','speed_forward','turn_outer','turn_inner','img_w','img_h']:
            assert cc[k]==cfg['collect_config'][k],(name,k)
        f,a,t=d['frames'],d['actions'],d['timestamps']
        assert f.dtype==np.uint8 and f.shape[1:]==(3,32,32) and a.ndim==t.ndim==1
        assert len(f)==len(a)==len(t)==len(d['ultrasonic']) and np.isfinite(t).all() and (np.diff(t)>0).all()
        assert np.isin(a,[0,1,2,3]).all()
        laps[name]=d; hashes[name]=sha(p)
    assert not set(hashes[n] for n in train)&set(hashes[n] for n in val),'duplicate lap contents'
    def concatenate(names):
        x,y,info=[],[],[]
        for name in names:
            d=laps[name]; a=d['actions']; moving=np.flatnonzero(a!=3)
            keep=a!=3; keep=keep.copy();keep[:moving[0]]=True
            raw_ids=np.flatnonzero(keep); f=d['frames'][raw_ids]
            dup=np.r_[False,np.abs(f[1:].astype(np.int16)-f[:-1].astype(np.int16)).mean((1,2,3))<.5]
            ids=raw_ids[(a[raw_ids]!=3)&~dup]
            x.append(d['frames'][ids]); y.append(d['actions'][ids]);info.extend((name,int(i)) for i in ids)
        return np.concatenate(x),np.concatenate(y),info
    tr=concatenate(train); va=concatenate(val)
    for role,ds in [('train',tr),('val',va)]:
        assert np.isfinite(ds[0]).all();print(role,len(ds[1]),np.bincount(ds[1],minlength=4),flush=True)
    # Exact duplicated current images across laps: report contradictory pairs, not assume data leakage from similar scenes.
    train_frames={hashlib.sha256(f.tobytes()).hexdigest() for f in tr[0]}
    identical=sum(hashlib.sha256(f.tobytes()).hexdigest() in train_frames for f in va[0])
    audit=dict(manifest_entries_verified=len(manifest),corrupt_excluded=[e['path'] for e in manifest if not e['valid']],
               train_laps=train,val_laps=val,lap_overlap=[],duplicate_lap_hashes=False,
               exact_train_image_matches_in_validation=identical,source_sha256=hashes,
               train_samples=len(tr[1]),val_samples=len(va[1]),
               preprocessing='Non-STOP current targets; suppress adjacent mean-absolute RGB difference <0.5 on Pi compressed timeline; no warm-up exclusion; RGB CHW uint8 /255. No history, no ultrasonic input.',
               source_model_json_sha256=sha(SNAP/'pi_models/spd100.json'),source_model_onnx_sha256=sha(SNAP/'pi_models/spd100.onnx'))
    write_json(OUT/'data_audit.json',audit)
    np.savez_compressed(OUT/'validation_index.npz',frames=va[0],labels=va[1],lap_names=[i[0] for i in va[2]],frame_indices=[i[1] for i in va[2]])
    return cfg,laps,train,val,tr,va,audit

def baseline(env,laps,val,va):
    pol=env['Policy'](str(SNAP/'pi_models/spd100.onnx'))
    preds=[]; logits=[]; all_pred=[]; all_y=[]
    selected=set(va[2])
    for name in val:
        d=laps[name]; a=d['actions']; moving=np.flatnonzero(a!=3); builder=pol.make_builder(False)
        # Same compressed timeline as Pi --replay: retain pre-start stops, then only moving frames.
        for i in range(moving[0]):builder.push(d['frames'][i],int(d['ultrasonic'][i]))
        builder.pad()
        for i in moving:
            builder.push(d['frames'][i],int(d['ultrasonic'][i]));x,u=builder.inputs()
            feed={pol.img_name:x,pol.us_name:u}; lg=pol.sess.run(None,feed)[0][0]
            all_pred.append(int(np.argmax(lg[:3])));all_y.append(int(a[i]))
            if (name,int(i)) in selected:
                logits.append(lg); preds.append(int(np.argmax(lg[:3])))
    pred=np.array(preds); logits=np.array(logits)
    r=metrics(va[1],pred);np.savez_compressed(OUT/'spd100_baseline_predictions.npz',pred=pred,logits=logits)
    r['full_replay_all_moving']=metrics(np.array(all_y),np.array(all_pred));r['reference_json_metric']=pol.cfg['val_balanced_acc'];r['reference_metric_difference_pp']=r['fwd_left_mean_recall']-pol.cfg['val_balanced_acc']
    write_json(OUT/'spd100_baseline_metrics.json',r)
    print('Baseline',r,flush=True)
    return pred,r

class CurrentCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1=nn.Conv2d(3,6,5);self.conv2=nn.Conv2d(6,16,5);self.conv3=nn.Conv2d(16,120,5)
        self.fc1=nn.Linear(120,84);self.fc2=nn.Linear(84,4)
    def forward(self,x):
        x=F.avg_pool2d(F.relu(self.conv1(x)),2); x=F.avg_pool2d(F.relu(self.conv2(x)),2)
        x=F.relu(self.conv3(x)).flatten(1);return self.fc2(F.relu(self.fc1(x)))

def augment(x,y):
    flip=torch.rand(len(x),device=x.device)<.5
    x=x.clone();y=y.clone();x[flip]=x[flip].flip(-1)
    turn=flip&((y==1)|(y==2));y[turn]=3-y[turn]
    gain=1+(torch.rand((len(x),1,1,1),device=x.device)-.5)*.4
    bias=(torch.rand((len(x),1,1,1),device=x.device)-.5)*.2
    x=(x-.5)*gain+.5+bias
    padded=F.pad(x,(2,2,2,2),mode='replicate')
    dx,dy=torch.randint(0,5,(len(x),)).tolist(),torch.randint(0,5,(len(x),)).tolist()
    x=torch.stack([padded[i,:,dy[i]:dy[i]+32,dx[i]:dx[i]+32] for i in range(len(x))])
    return (x+torch.randn_like(x)*.02).clamp(0,1),y

@torch.no_grad()
def predict(net,x):
    net.eval();out=[]
    for start in range(0,len(x),256):out.append(net(x[start:start+256]).cpu().numpy())
    logits=np.concatenate(out);return logits,np.argmax(logits[:,:3],axis=1)

def transitions(laps,info,y,p):
    lookup={(n,i):j for j,(n,i) in enumerate(info)};events=[];post=[]
    for name in dict.fromkeys(n for n,_ in info):
        d=laps[name];a=d['actions'];t=d['timestamps']
        for i in range(1,len(a)):
            if a[i] not in [1,2] or a[i-1]==a[i] or a[i-1]==3 or t[i]-t[i-1]>.05:continue
            ids=[j for j,(nm,k) in enumerate(info) if nm==name and 0<=t[k]-t[i]<=.3 and a[k]==a[i]]
            post.extend(ids)
            before=[k for k in range(i-1,-1,-1) if t[i]-t[k]<=.5 and a[k] in [0,a[i]]]
            after=[k for k in range(i,len(a)) if t[k]-t[i]<=.5 and a[k]==a[i]]
            matches=[k for k in sorted(before+after) if (name,k) in lookup and p[lookup[(name,k)]]==a[i]]
            events.append(dict(lap=name,frame=i,action=NAMES[a[i]],
                               first_match_offset_s=float(t[matches[0]]-t[i]) if matches else None,
                               at_onset_correct=bool(p[lookup[(name,i)]]==a[i]) if (name,i) in lookup else None))
    ids=np.array(sorted(set(post)),int)
    return dict(definition='Human non-STOP to different turn action; onset gap <=0.05s. Post-onset recall over same-direction human frames within 0.3s. First-match offset searches +/-0.5s and is not a sustained turn detector.',
                post_onset=metrics(y[ids],p[ids]) if len(ids) else None,events=events,
                onset_correct_percent=float(100*np.mean([e['at_onset_correct'] for e in events if e['at_onset_correct'] is not None])) if events else None)

def export(net,seed,epoch,score,cfg,env,va):
    stem=f'pi_spd100_current_rgb_seed{seed}_ep{epoch}_20261210';p=OUT/(stem+'.onnx')
    cpu=copy.deepcopy(net).cpu().eval();dummy=torch.zeros(1,3,32,32)
    torch.onnx.export(cpu,(dummy,),str(p),input_names=['image'],output_names=['logits'],opset_version=20,dynamo=False)
    m=onnx.load(str(p));assert m.ir_version<=10;onnx.checker.check_model(m)
    exported=dict(onnx=p.name,input_name='image',inputs={'image':[1,3,32,32]},input_shape=[1,3,32,32],
                  stack=1,history_frames=1,frame_offsets=[0],frame_offsets_sec=[0.],control_hz=30,
                  collect_config=cfg['collect_config'],action_names=NAMES,score_classes=['FWD','LEFT'],
                  train_preprocess={'DROP_STOP':True,'timeline':'current non-STOP targets; history absent; suppress adjacent mean-absolute RGB difference <0.5 on stop-compressed timeline','DUP_MODE':'drop','DUP_THRESHOLD':0.5},
                  preprocess='camera BGR -> cv2.resize(32x32, INTER_AREA) -> RGB -> CHW uint8 -> (1,3,32,32) float32 /255',
                  seed=seed,best_epoch=epoch,selection='val_bacc',val_acc=score['accuracy'],val_balanced_acc=score['fwd_left_mean_recall'],
                  validation_score='FWD/LEFT mean recall on exact spd100 validation laps, no mirrored validation',
                  split=cfg['split'],train_samples=json.loads((OUT/'data_audit.json').read_text())['train_samples'],val_samples=len(va[1]))
    write_json(p.with_suffix('.json'),exported)
    pol=env['Policy'](str(p));assert pol.f_offsets==[0] and not pol.uses_us and pol.u_offsets is None
    errs=[];actions=[];prob_err=[]
    for f in va[0]:
        x=f[None].astype(np.float32)/255
        with torch.no_grad():tl=cpu(torch.from_numpy(x)).numpy()[0]
        ol=pol.sess.run(None,{pol.img_name:x})[0][0]
        errs.append(float(np.max(np.abs(tl-ol))));actions.append(np.argmax(tl[:3])==np.argmax(ol[:3]))
        b=pol.make_builder(False);b.seed(f);bx,bu=b.inputs();assert bu is None and np.array_equal(bx,x)
        act,prob=pol.infer(bx,bu)
        expected=np.exp(tl-tl.max());expected/=expected.sum();prob_err.append(float(np.max(np.abs(prob-expected))))
        assert act==int(np.argmax(tl[:3]))
    assert all(actions) and max(errs)<1e-3 and max(prob_err)<1e-4
    # Check BGR->RGB and CHW path using exact Pi function, if OpenCV is available.
    preprocess_checked=False
    if 'cv2' in env:
        for f in va[0][::100]:
            bgr=np.ascontiguousarray(f.transpose(1,2,0)[:,:,::-1])
            assert np.array_equal(env['preprocess'](bgr),f)
        preprocess_checked=True
    exported['onnx_validation']=dict(ir_version=m.ir_version,opset=20,test_samples=len(errs),max_abs_diff=max(errs),
             argmax_matches=all(actions),max_probability_diff=max(prob_err),pi_policy_loader_checked=True,
             pi_input_builder_checked=True,pi_preprocess_checked=preprocess_checked)
    write_json(p.with_suffix('.json'),exported)
    return dict(onnx=str(p.relative_to(ROOT)),json=str(p.with_suffix('.json').relative_to(ROOT)),**exported['onnx_validation'])

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--device',default='cuda',choices=['cuda','cpu']);parser.add_argument('--epochs',type=int,default=80)
    parser.add_argument('--seeds',nargs='+',type=int,default=[0,1,2]);parser.add_argument('--prepare-only',action='store_true');args=parser.parse_args()
    os.chdir(ROOT);torch.set_num_threads(4);cfg,laps,train,val,tr,va,audit=prepare();env=policy_classes()
    # Restrict ORT global sessions to 1 thread without modifying the Pi class source.
    original_session=ort.InferenceSession
    def session(*a,**kw):
        opts=ort.SessionOptions();opts.intra_op_num_threads=1;opts.inter_op_num_threads=1
        kw.setdefault('sess_options',opts);return original_session(*a,**kw)
    ort.InferenceSession=session
    bp,bm=baseline(env,laps,val,va);write_json(OUT/'spd100_transition_metrics.json',transitions(laps,va[2],va[1],bp))
    if args.prepare_only:
        status('Data integrity and exact split verified; baseline replay complete. Ready for GPU training.\n\nBaseline FWD/LEFT BACC: '+str(bm['fwd_left_mean_recall'])+'%.\n\nAudit: `analysis/pi_current_rgb_20261210/data_audit.json`.');return
    if args.device=='cuda':assert torch.cuda.is_available(),'CUDA not available; refusing silent CPU fallback'
    dev=torch.device(args.device);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    xtr=torch.from_numpy(tr[0]).to(dev).float()/255;ytr=torch.from_numpy(tr[1]).to(dev)
    xva=torch.from_numpy(va[0]).to(dev).float()/255
    cnt=np.bincount(tr[1],minlength=4).astype(float);cnt[1:3]=cnt[1:3].mean()
    weights=np.zeros(4,np.float32);weights[:3]=np.minimum(cnt.sum()/(3*cnt[:3]),5.)
    settings=dict(device=str(dev),gpu=torch.cuda.get_device_name(0) if dev.type=='cuda' else None,
                  seeds=args.seeds,epochs=args.epochs,optimizer='Adam',lr=.0003,batch=64,flip_prob=.5,
                  augment='shared gain +/-20%, bias +/-0.1, noise std0.02, translation +/-2px',
                  class_weights=weights.tolist(),selection='Best FWD/LEFT mean recall; earliest epoch wins ties; no mirrored validation',
                  architecture='3->6->16->120 conv5, avgpool2 twice, FC120->84->4; same trunk as spd100 except input3 instead of30',
                  source_optimization='Comparable local trainer settings; original fusion training source was not provided, so exact original optimizer/augmentation equivalence cannot be certified.')
    write_json(OUT/'settings.json',settings)
    results=json.loads((OUT/'results.json').read_text()) if (OUT/'results.json').exists() else {}
    for seed in args.seeds:
        if str(seed) in results:continue
        torch.manual_seed(seed);np.random.seed(seed);random.seed(seed)
        if dev.type=='cuda':torch.cuda.manual_seed_all(seed)
        net=CurrentCNN().to(dev);opt=torch.optim.Adam(net.parameters(),lr=.0003);cw=torch.tensor(weights,device=dev)
        best=-1.;best_state=None;history=[];started=time.perf_counter()
        for epoch in range(1,args.epochs+1):
            net.train();order=torch.randperm(len(ytr),device=dev);loss_sum=0.
            for ids in order.split(64):
                x,y=augment(xtr[ids],ytr[ids]);opt.zero_grad(set_to_none=True);loss=F.cross_entropy(net(x),y,weight=cw)
                assert torch.isfinite(loss);loss.backward();nn.utils.clip_grad_norm_(net.parameters(),5.);opt.step();loss_sum+=loss.item()*len(ids)
            lg,pr=predict(net,xva);score=metrics(va[1],pr);history.append(dict(epoch=epoch,loss=loss_sum/len(ytr),**score))
            if score['fwd_left_mean_recall']>best:
                best=score['fwd_left_mean_recall'];best_state={k:v.detach().cpu().clone() for k,v in net.state_dict().items()};best_epoch=epoch;best_score=score;best_pred=pr;best_logits=lg
            write_json(OUT/f'seed{seed}_history.json',history)
            if epoch==1 or epoch%10==0:
                status(f'Training seed {seed}, epoch {epoch}/{args.epochs}; current BACC {score["fwd_left_mean_recall"]:.2f}%, best {best:.2f}%.\n\nGPU: {settings["gpu"]}. Existing GPU jobs left running.\n\nLogs/results: `analysis/pi_current_rgb_20261210/`. Completed seeds: {list(results)}.')
            torch.save(dict(epoch=epoch,state_dict=net.state_dict(),optimizer=opt.state_dict(),best_state=best_state,best_epoch=best_epoch,best_score=best_score),OUT/f'seed{seed}_last.pt')
        net.load_state_dict(best_state);torch.save(dict(state_dict=best_state,seed=seed,epoch=best_epoch,settings=settings,score=best_score),OUT/f'seed{seed}_best.pt')
        artifact=export(net,seed,best_epoch,best_score,cfg,env,va)
        np.savez_compressed(OUT/f'seed{seed}_predictions.npz',pred=best_pred,logits=best_logits,labels=va[1])
        result=dict(seed=seed,best_epoch=best_epoch,seconds=time.perf_counter()-started,metrics=best_score,
                    transitions=transitions(laps,va[2],va[1],best_pred),artifact=artifact)
        results[str(seed)]=result;write_json(OUT/'results.json',results)
        status(f'Seed {seed} complete. BACC {best_score["fwd_left_mean_recall"]:.2f}%, epoch {best_epoch}.\n\nValidated deployable candidate: `{artifact["onnx"]}` and matching JSON.\n\nCompleted seeds: {list(results)}; remaining seeds continue. No deployment performed.')
    # Confirm all snapshot evidence hashes still identical after experiment.
    assert all(sha(SNAP/e['path'])==e['sha256'] for e in json.loads((SNAP/'manifest.json').read_text()))
    report(cfg,laps,va,bp,bm,results,settings)

def report(cfg,laps,va,bp,bm,results,settings):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from PIL import Image,ImageDraw
    lines=['# speed100 current-frame RGB CNN: final report','',
           'Completed on GPU. Human-only supervised data; exact spd100 50/12 lap split. Originals unchanged. No robot actuation or deployment.',
           '',f'Train/val scored samples: {json.loads((OUT/"data_audit.json").read_text())["train_samples"]}/{len(va[1])}. Action IDs: 0 FWD, 1 RIGHT, 2 LEFT, 3 STOP. DROP_STOP=true; STOP masked during inference. Duplicate current targets are suppressed at mean absolute RGB difference <0.5 after STOP compression, reproducing original sample counts. Baseline history still observes these frames.',
           '',f'Protocol: seeds {settings["seeds"]}, {settings["epochs"]} epochs, Adam LR 3e-4, batch64, weighted CE, flip0.5 with LEFT/RIGHT swap; photometric/translation augmentation. Best original-validation FWD/LEFT mean recall, earliest ties. Same validation set selects epoch: no independent test score.',
           '',settings['source_optimization'],'',
           '| model | epoch | ACC % | FWD recall % | LEFT recall % | RIGHT recall % | FWD/LEFT BACC % | onset ACC % |',
           '|---|---:|---:|---:|---:|---:|---:|---:|']
    def row(name,ep,m,tm):
        def fmt(x):return 'n/a' if x is None else f'{x:.2f}'
        return f'| {name} | {ep} | {m["accuracy"]:.2f} | {fmt(m["recall"]["FWD"])} | {fmt(m["recall"]["LEFT"])} | {fmt(m["recall"]["RIGHT"])} | {m["fwd_left_mean_recall"]:.2f} | {fmt(tm["post_onset"]["accuracy"] if tm["post_onset"] else None)} |'
    lines.append(row('spd100 (history RGB+US)',cfg['best_epoch'],bm,json.loads((OUT/'spd100_transition_metrics.json').read_text())))
    for seed,r in results.items():lines.append(row('current RGB seed'+seed,r['best_epoch'],r['metrics'],r['transitions']))
    values=[r['metrics']['fwd_left_mean_recall'] for r in results.values()]
    lines+=['',f'Current RGB BACC mean ± population std: {np.mean(values):.3f} ± {np.std(values):.3f}%.',
            '',f'Validation support [FWD, RIGHT, LEFT, STOP]: {bm["support"]}. Rare RIGHT is reported separately and excluded from selection.',
            '',f'Baseline replay versus JSON BACC difference: {bm["reference_metric_difference_pp"]:.8f} percentage points.',
            '', 'Confusion matrices below use rows=true, columns=predicted, order FWD/RIGHT/LEFT/STOP.']
    for name,m in [('spd100',bm)]+[('current seed'+s,r['metrics']) for s,r in results.items()]:lines+=['',name, '```json',json.dumps(m['confusion']),'```']
    lines+=['','Artifacts (relative to repository root):']
    for r in results.values():lines += ['- `'+r['artifact']['onnx']+'` and `'+r['artifact']['json']+'`.']
    lines += ['- `analysis/pi_current_rgb_20261210/data_audit.json`, `settings.json`, `results.json`, `seed*_history.json`, `seed*_predictions.npz`, `validation_examples.png`, `validation_timelines.png`.',
              '', 'Limitations: RGB-only removes both history and ultrasound versus spd100, so it does not isolate which change matters. The optional current-US model was not included in this priority experiment. Manual driving labels are not geometric wall-distance truth. No closed-loop improvement, wall tracking correction, or safety claim is established. Turn onset is human action onset (not physical corner ground truth); first-match offsets can reflect incidental brief predictions. Corrupt files and speed200 were excluded; autonomous labels were never scored as human truth.',
              '', 'Each export has stack=1, frame_offsets=[0], no ultrasonic_offsets, exact speed100 collect_config, control_hz=30. Explicit model path is required because Pi auto-selection targets ultrasound models. Use its existing Policy loader; deployment was not performed. See each JSON onnx_validation for full validation-frame numerical/action agreement and preprocessing checks.']
    STATUS.write_text('\n'.join(lines)+'\n')
    fig,axes=plt.subplots(3,1,figsize=(13,8))
    best=min(results,key=lambda s:(-results[s]['metrics']['fwd_left_mean_recall'],int(s)))
    with np.load(OUT/f'seed{best}_predictions.npz') as z: pred=z['pred']
    for ax,name in zip(axes,list(dict.fromkeys(n for n,_ in va[2]))[:3]):
        idx=np.array([j for j,(nm,i) in enumerate(va[2]) if nm==name]); t=np.array([laps[name]['timestamps'][va[2][j][1]] for j in idx])
        ax.scatter(t,va[1][idx],s=8,label='human');ax.scatter(t,bp[idx]+.05,s=8,label='spd100');ax.scatter(t,pred[idx]+.1,s=8,label='current RGB')
        ax.set_title(name);ax.set_yticks([0,1,2],NAMES[:3]);ax.legend();ax.grid(alpha=.2)
    plt.tight_layout();fig.savefig(OUT/'validation_timelines.png',dpi=140);plt.close(fig)
    wrong=np.flatnonzero(pred!=va[1]);correct=np.flatnonzero(pred==va[1]);ids=np.r_[wrong[:12],correct[:6]]
    canvas=Image.new('RGB',(6*160,3*190),'white');draw=ImageDraw.Draw(canvas)
    for j,i in enumerate(ids):
        x=j%6*160;y=j//6*190;canvas.paste(Image.fromarray(va[0][i].transpose(1,2,0)).resize((160,160),Image.Resampling.NEAREST),(x,y))
        draw.text((x+2,y+161),f'{va[2][i][0][4:7]} #{va[2][i][1]}',fill='black');draw.text((x+2,y+175),f'T:{NAMES[va[1][i]]} C:{NAMES[pred[i]]} B:{NAMES[bp[i]]}',fill='black')
    canvas.save(OUT/'validation_examples.png')
    print('COMPLETED',STATUS,flush=True)

if __name__=='__main__':
    try:main()
    except Exception as e:
        import traceback
        status('Experiment error: '+repr(e)+'\n\nSee `analysis/pi_current_rgb_20261210/console.log`. Existing completed artifacts preserved.');traceback.print_exc();raise
