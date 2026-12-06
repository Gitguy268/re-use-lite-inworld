import json
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from reuse_lite.data import decode, reverb, lowpass, clip, resample

ROOT = Path("/results")
SHARD = 32


def inputs():
    return pq.read_table(ROOT/"test.parquet", columns=["id","noisy","clean"])


def degrade(i,x):
    rng = np.random.default_rng([4321,i])
    if rng.random()<0.6:
        x,_ = reverb(x,rng)
    if rng.random()<0.5:
        x,_ = lowpass(x,rng)
    if rng.random()<0.4:
        x,_ = clip(x,rng)
    return x


def render(kind, shard):
    import torch
    from reuse_lite.model import load_student, enhance_batch
    from safetensors.torch import load_file
    import io
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    model,cfg=load_student("/opt/experiment/base","cuda")
    if kind=="candidate":
        model.load_state_dict(load_file(str(ROOT/"student-v1/model.safetensors")), strict=True)
    table=inputs()
    rows=table.slice(shard*SHARD,SHARD).to_pylist()
    result={}
    with torch.inference_mode():
        for j,r in enumerate(rows):
            x=decode(r["noisy"]["bytes"])
            for name,sr,y in (("vbd16",16000,x),("vbd8",8000,resample(x,8000)),("degraded",16000,degrade(shard*SHARD+j,x))):
                w=torch.from_numpy(y)[None].cuda()
                enhanced=enhance_batch(model,cfg,w,sr)[0].float().cpu().numpy()
                if not np.isfinite(enhanced).all() or enhanced.shape!=y.shape:
                    raise ValueError(f"Invalid output for {r['id']} at {sr}")
                result[f'{r["id"]}/{name}']=enhanced
    buf=io.BytesIO()
    np.savez(buf,**result)
    return buf.getvalue()


def score(shard, audio):
    import io
    from pesq import pesq
    from pystoi import stoi
    import onnxruntime as ort
    from scipy.signal import resample_poly
    opt=ort.SessionOptions()
    opt.intra_op_num_threads=1
    opt.inter_op_num_threads=1
    sess=ort.InferenceSession("/opt/metric/sig_bak_ovr.onnx",opt, providers=["CPUExecutionProvider"])
    score_rows=[]
    rows=inputs().slice(shard*SHARD,SHARD).to_pylist()
    with np.load(io.BytesIO(audio)) as waves:
        for r in rows:
            c=decode(r["clean"]["bytes"])
            for name,sr in (("vbd16",16000),("vbd8",8000),("degraded",16000)):
                y=np.clip(waves[f'{r["id"]}/{name}'],-1,1)
                clean=resample(c,sr)
                quality=float(pesq(sr,clean,y,"wb" if sr==16000 else "nb"))
                intelligibility=float(stoi(clean,y,sr,extended=True))
                ref,est=clean.astype('float64'),y.astype('float64')
                projected=ref*(ref@est)/(ref@ref+1e-12)
                sisdr=float(10*np.log10((projected@projected+1e-12)/(np.sum((est-projected)**2)+1e-12)))
                # Match DNSMOS P.835's repeat-to-9.01s preprocessing, 1s hops and polynomial correction.
                d=y if sr==16000 else np.clip(resample_poly(y,2,1),-1,1)
                length=144160
                while len(d)<length:
                    d=np.tile(d,2)
                vals=[]
                for left in range(0,len(d)-length+1,16000):
                    a,b,o=sess.run(None,{"input_1":d[None,left:left+length]})[0][0]
                    vals.append([np.polyval(p,v) for p,v in (
                        ([-.08397278,1.22083953,.0052439],a),
                        ([-.13166888,1.60915514,-.39604546],b),
                        ([-.06766283,1.11546468,.04602535],o))])
                sig,bak,ovrl=np.mean(vals,axis=0).tolist()
                score_rows.append(dict(id=r["id"],condition=name,pesq=quality,estoi=intelligibility,
                                       sisdr=sisdr,sig=sig,bak=bak,ovrl=ovrl))
    return score_rows
