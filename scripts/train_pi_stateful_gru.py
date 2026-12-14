#!/usr/bin/env python3
"""Train state-carrying GRU policies on chronological human laps."""
import json
import copy
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import onnx
import train_pi_current_rgb as data
import train_pi_gru as old
from pathlib import Path

OUT=data.ROOT/"analysis/pi_stateful_gru_speed100_20261210"
STATUS=data.SNAP/"STATEFUL_GRU_EXPERIMENT_STATUS.md"
RUN_TAG="pi_spd100_stateful_gru"
RUN_DATE="20261210"
VALIDATION_REFERENCE=data.ROOT/"analysis/pi_gru10_speed100_20261210/gru_validation_inputs.npz"
VERIFY_FULL_MANIFEST=True
AUGMENT=None
MLP_HEAD_WIDTH=None
FINAL_CONV_KERNEL=5
IMAGE_SIZE=32
MIRROR_CLASS_WEIGHTS=True
AUGMENTATION_NOTE="whole-lap horizontal flip p=0.5, gain/bias, translation, pixel noise"


def update(text):
    STATUS.write_text("# Stateful GRU experiment\n\n"+text+"\n")
    print(text,flush=True)


class StatefulNet(nn.Module):
    def __init__(self,uses_us):
        super().__init__()
        self.uses_us=uses_us
        base=old.PolicyNet(uses_us)
        self.encoder=base.encoder
        if FINAL_CONV_KERNEL == 3:
            self.encoder[6] = nn.Conv2d(16, 120, kernel_size=3)
        if FINAL_CONV_KERNEL != 5 or IMAGE_SIZE != 32:
            self.encoder[9] = nn.Linear(120 * final_conv_spatial_size() ** 2, 84)
        self.gru=base.gru
        self.classifier=base.classifier
        if MLP_HEAD_WIDTH is not None:
            self.classifier=nn.Sequential(
                nn.Linear(64, MLP_HEAD_WIDTH), nn.ReLU(), nn.Linear(MLP_HEAD_WIDTH, 4)
            )

    def sequence(self,images,hidden,distance=None):
        features=self.encoder(images).unsqueeze(0)
        if self.uses_us:
            features=torch.cat([features,distance.reshape(1,-1,1)],dim=-1)
        output,next_hidden=self.gru(features,hidden)
        return self.classifier(output[0]),next_hidden

    def forward(self,image,hidden,ultrasonic=None):
        return self.sequence(image,hidden,ultrasonic)


def final_conv_spatial_size():
    before_last_conv = ((IMAGE_SIZE - 4) // 2 - 4) // 2
    return before_last_conv - FINAL_CONV_KERNEL + 1


def augment(images,labels):
    images=images.clone()
    labels=labels.clone()
    if torch.rand((),device="cuda")<.5:
        images=images.flip(-1)
        labels=torch.where((labels==1)|(labels==2),3-labels,labels)
    gain=1+(torch.rand((),device="cuda")-.5)*.4
    bias=(torch.rand((),device="cuda")-.5)*.2
    images=(images-.5)*gain+.5+bias
    x,y=torch.randint(5,(2,)).tolist()
    images=F.pad(images,(2,2,2,2),mode="replicate")[:,:,y:y+32,x:x+32]
    return (images+torch.randn_like(images)*.02).clamp(0,1),labels


def prepare_laps(laps,names,targets,env):
    chosen=set(targets[2])
    output=[]
    for name in names:
        lap=laps[name]
        ids=np.flatnonzero(lap["actions"]!=3)
        filt=env["UltrasonicFilter"](3,1000)
        distance=np.array([filt.step(int(v)) for v in lap["ultrasonic"][ids]],np.float32)
        mask=np.array([(name,int(i)) in chosen for i in ids])
        output.append(dict(name=name,frames=lap["frames"][ids],distance=distance,
                           labels=lap["actions"][ids],mask=mask))
    return output


@torch.no_grad()
def evaluate(net,laps):
    net.eval()
    scores=[]
    for lap in laps:
        images=torch.from_numpy(lap["frames"]).cuda().float()/255
        distance=torch.from_numpy(lap["distance"]).cuda()
        hidden=torch.zeros(1,1,64,device="cuda")
        logits,_=net.sequence(images,hidden,distance)
        scores.append(logits.cpu().numpy()[lap["mask"]])
    return np.concatenate(scores)


def export(net,kind,seed,epoch,score,val,reference,cfg):
    stem=f"{RUN_TAG}_{kind}_seed{seed}_ep{epoch}_{RUN_DATE}"
    path=OUT/(stem+".onnx")
    cpu=copy.deepcopy(net).cpu().eval()
    args=(torch.zeros(1,3,IMAGE_SIZE,IMAGE_SIZE),torch.zeros(1,1,64))
    names=["image","hidden"]
    if net.uses_us:
        args+=(torch.zeros(1,1),)
        names.append("ultrasonic")
    torch.onnx.export(cpu,args,str(path),input_names=names,output_names=["logits","next_hidden"],
                      opset_version=20,dynamo=False)
    graph=onnx.load(str(path))
    onnx.checker.check_model(graph)
    assert graph.ir_version<=10
    session=old.session(path)
    cpu_reference=[]
    with torch.no_grad():
        for lap in val:
            images=torch.from_numpy(lap["frames"]).float()/255
            distance=torch.from_numpy(lap["distance"])
            cpu_logits,_=cpu.sequence(images,torch.zeros(1,1,64),distance)
            cpu_reference.extend(cpu_logits.numpy()[lap["mask"]])
    cpu_reference=np.array(cpu_reference)
    np.testing.assert_array_equal(cpu_reference[:,:3].argmax(1),reference[:,:3].argmax(1))
    predictions=[]
    times=[]
    for lap in val:
        hidden=np.zeros((1,1,64),np.float32)
        values=[]
        for f,dist in zip(lap["frames"],lap["distance"]):
            feed=dict(image=f[None].astype(np.float32)/255,hidden=hidden)
            if net.uses_us:
                feed["ultrasonic"]=np.array([[dist]],np.float32)
            start=time.perf_counter()
            logits,hidden=session.run(None,feed)
            times.append(1000*(time.perf_counter()-start))
            values.append(logits[0])
        predictions.extend(np.array(values)[lap["mask"]])
    predictions=np.array(predictions)
    np.testing.assert_allclose(predictions,cpu_reference,atol=1e-4,rtol=1e-5)
    np.testing.assert_array_equal(predictions[:,:3].argmax(1),cpu_reference[:,:3].argmax(1))
    head="linear4" if MLP_HEAD_WIDTH is None else f"linear{MLP_HEAD_WIDTH} -> ReLU -> linear4"
    meta=dict(onnx=path.name,architecture=f"CNN84 -> single forward GRU64 -> {head}",
              final_conv_kernel=FINAL_CONV_KERNEL,final_conv_spatial_size=final_conv_spatial_size(),
              stateful=True,recurrent=True,hidden_input="hidden",hidden_output="next_hidden",
              inputs=dict(image=[1,3,IMAGE_SIZE,IMAGE_SIZE],hidden=[1,1,64]),
              outputs=dict(logits=[1,4],next_hidden=[1,1,64]),stack=1,frame_offsets=[0],history_frames=1,
              control_hz=30,action_names=data.NAMES,collect_config=cfg["collect_config"],split=cfg["split"],
              train_preprocess=dict(DROP_STOP=True,DUP_THRESHOLD=.5),
              seed=seed,best_epoch=epoch,val_balanced_acc=score,
              hidden_lifecycle="Reset once at START. Feed next_hidden back as hidden at every control step, including duplicate observations.",
              preprocess=f"BGR INTER_AREA{IMAGE_SIZE}x{IMAGE_SIZE} -> RGB CHW uint8 -> float32 /255",
              startup="First START image processed once with zero hidden. Ignore Enter-wait. No image replication.",
              train_protocol="Chronological moving observations. STOP compression. TBPTT60 steps with hidden.detach between chunks, numeric state carried until lap end. Duplicate targets masked only in loss.",
              parameter_count=sum(p.numel() for p in net.parameters()),
              validation=dict(n=len(reference),actions_exact=True,
                              max_logit_error=float(np.abs(predictions-cpu_reference).max()),
                              max_logit_error_vs_cuda=float(np.abs(predictions-reference).max()),
                              cpu_median_ms=float(np.median(times)),cpu_p95_ms=float(np.quantile(times,.95)),
                              ir=graph.ir_version,opset=20))
    if net.uses_us:
        meta["inputs"]["ultrasonic"]=[1,1]
        meta["ultrasonic_offsets"]=[0]
        meta["ultrasonic_preprocess"]=cfg["ultrasonic_preprocess"].copy()
        meta["ultrasonic_preprocess"]["history"]="Current causal filtered scalar; filter state carried from START"
    if "raw_action_mapping" in cfg:
        meta["raw_action_mapping"]=cfg["raw_action_mapping"]
    if "finetune" in cfg:
        meta["finetune"]=cfg["finetune"]
    if "augmentation" in cfg:
        meta["augmentation"]=cfg["augmentation"]
    data.write_json(path.with_suffix(".json"),meta)
    return stem,meta


def main():
    OUT.mkdir(exist_ok=True)
    assert torch.cuda.is_available()
    torch.set_num_threads(3)
    data.OUT=OUT
    cfg,laps,train_names,val_names,tr,va,audit=data.prepare()
    env=data.policy_classes()
    train=prepare_laps(laps,train_names,tr,env)
    val=prepare_laps(laps,val_names,va,env)
    if VALIDATION_REFERENCE is not None:
        old_index=np.load(VALIDATION_REFERENCE)
        np.testing.assert_array_equal(old_index["labels"],va[1])
        np.testing.assert_array_equal(old_index["raw_index"],[i for _,i in va[2]])
        np.testing.assert_array_equal(old_index["lap"],[n for n,_ in va[2]])
    packed={}
    for i,lap in enumerate(val):
        for key in ("frames","distance","labels","mask"):
            packed[f"lap{i}_{key}"]=lap[key]
    np.savez_compressed(OUT/"validation_sequences.npz",**packed)
    count=np.bincount(tr[1],minlength=4).astype(float)
    if MIRROR_CLASS_WEIGHTS:
        count[1:3]=count[1:3].mean()
    weight=torch.tensor([*np.minimum(count.sum()/(3*count[:3]),5),0],device="cuda",dtype=torch.float32)
    data.write_json(OUT/"settings.json",dict(seeds=[0,1,2],epochs=80,lr=.0003,optimizer="Adam",
       tbptt_steps=60,gradient_clip=5,sequence_batch=1,lap_order="seeded shuffle per epoch, steps chronological",
       hidden_reset="START/lap only; chunk detach preserves numeric state",
       augmentation=AUGMENTATION_NOTE,mirror_class_weights=MIRROR_CLASS_WEIGHTS,mlp_head_width=MLP_HEAD_WIDTH,
       final_conv_kernel=FINAL_CONV_KERNEL,image_size=IMAGE_SIZE,
       fair_comparison_limit="Temporal sequence training changes sample ordering and optimizer-step grouping from independent-window batches of64."))
    results={}
    for seed in range(3):
        for uses_us in (False,True):
            kind="rgb_us" if uses_us else "rgb"
            key=f"{kind}_seed{seed}"
            result_path=OUT/(key+"_result.json")
            if result_path.exists():
                results[key]=json.loads(result_path.read_text())
                continue
            torch.manual_seed(seed)
            net=StatefulNet(uses_us).cuda()
            optimizer=torch.optim.Adam(net.parameters(),lr=.0003)
            rng=np.random.default_rng(seed)
            history_path=OUT/(key+"_history.json")
            checkpoint_path=OUT/(key+"_best.pt")
            completed_history=json.loads(history_path.read_text()) if history_path.exists() else []
            export_only=(len(completed_history)==80 and checkpoint_path.exists())
            if export_only:
                chosen=max(completed_history,key=lambda row:row["fwd_left_mean_recall"])
                best=chosen["fwd_left_mean_recall"]
                best_epoch=chosen["epoch"]
                best_weights=torch.load(checkpoint_path,map_location="cpu",weights_only=True)
                net.load_state_dict(best_weights)
                best_logits=evaluate(net,val)
                history=completed_history
                update(f"Resuming export for {key} from saved epoch {best_epoch}.")
            else:
                best=-1
                history=[]
            for epoch in (() if export_only else range(1,81)):
                net.train()
                for idx in rng.permutation(len(train)):
                    lap=train[idx]
                    images=torch.from_numpy(lap["frames"]).cuda().float()/255
                    labels=torch.from_numpy(lap["labels"]).cuda()
                    mask=torch.from_numpy(lap["mask"]).cuda()
                    distance=torch.from_numpy(lap["distance"]).cuda()
                    images,labels=(AUGMENT or augment)(images,labels)
                    hidden=torch.zeros(1,1,64,device="cuda")
                    for start in range(0,len(images),60):
                        end=start+60
                        optimizer.zero_grad(set_to_none=True)
                        logits,hidden=net.sequence(images[start:end],hidden,distance[start:end])
                        selected=mask[start:end]
                        if selected.any():
                            loss=F.cross_entropy(logits[selected],labels[start:end][selected],weight=weight)
                            assert torch.isfinite(loss)
                            loss.backward()
                            nn.utils.clip_grad_norm_(net.parameters(),5)
                            optimizer.step()
                        hidden=hidden.detach()
                logits=evaluate(net,val)
                metrics=data.metrics(va[1],logits[:,:3].argmax(1))
                score=metrics["fwd_left_mean_recall"]
                history.append(dict(epoch=epoch,**metrics))
                if score>best:
                    best=score;best_epoch=epoch;best_logits=logits
                    best_weights={k:v.detach().cpu().clone() for k,v in net.state_dict().items()}
                    torch.save(best_weights,OUT/(key+"_best.pt"))
                data.write_json(OUT/(key+"_history.json"),history)
                if epoch==1 or epoch%10==0:
                    update(f"Training stateful {key} {epoch}/80. Best validation BACC {best:.2f}%. Completed {len(results)}/6. Hidden carries across ALL lap steps.")
            net.load_state_dict(best_weights)
            stem,meta=export(net,kind,seed,best_epoch,best,val,best_logits,cfg)
            np.savez_compressed(OUT/(key+"_predictions.npz"),logits=best_logits,labels=va[1])
            result=dict(seed=seed,variant=kind,epoch=best_epoch,score=best,onnx=stem+".onnx",json=stem+".json",
                        sha256=dict(onnx=data.sha(OUT/(stem+".onnx")),json=data.sha(OUT/(stem+".json"))),
                        validation=meta["validation"])
            data.write_json(result_path,result);results[key]=result
            data.write_json(OUT/"selected_models.json",results)
            update(f"Finished {key}. BACC {best:.2f}%. Completed {len(results)}/6, state-input/output ONNX exported.")
    if VERIFY_FULL_MANIFEST:
        for entry in json.loads((data.SNAP/"manifest.json").read_text()):
            assert data.sha(data.SNAP/entry["path"])==entry["sha256"]
    update("Training complete, 6/6. State carry export and ONNX Runtime replay checks complete.\n\n"+
           "\n".join(f"- {k} BACC {v['score']:.2f}%, epoch {v['epoch']}, {v['onnx']}" for k,v in results.items()))


if __name__=="__main__":
    try:
        main()
    except Exception as error:
        update(f"Interrupted: {error!r}. See analysis/pi_stateful_gru_speed100_20261210/console.log")
        raise
