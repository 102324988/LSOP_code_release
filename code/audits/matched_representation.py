
"""Matched representation training on the archived original GSO renders."""
import argparse

import numpy as np
import torch
from torch import nn

from archive_inputs import HERE, Renders, encoding, load_encoder, ray_encodings, splits, teacher, write_json

BINS = 96
MODES = ("single_depth", "three_layer", "sop")

class Head(nn.Module):
    def __init__(self, mode, n_pe):
        super().__init__()
        self.mode = mode
        self.ray = nn.Linear(n_pe, 128)
        self.layers = nn.ModuleList([nn.Linear(128, 128) for _ in range(3)])
        self.modulations = nn.ModuleList([nn.Linear(512, 256) for _ in range(3)])
        self.out = nn.Linear(128, {"single_depth":1, "three_layer":6, "sop":BINS}[mode])
        for affine in self.modulations:
            nn.init.zeros_(affine.weight)
            nn.init.zeros_(affine.bias)

    def forward(self, context, rays):
        x = self.ray(rays)
        for layer, affine in zip(self.layers, self.modulations):
            scale, bias = affine(context).chunk(2, dim=-1)
            x = torch.nn.functional.silu(layer(x) * (1 + scale[:,None]) + bias[:,None])
        a = self.out(x)
        if self.mode == "sop":
            return a.softmax(-1)
        layers = 1 if self.mode == "single_depth" else 3
        centers = a[...,:layers].sigmoid() * (BINS - 1)
        weights = torch.ones_like(centers) if layers == 1 else a[...,layers:].softmax(-1)
        lower = centers.floor().long().clamp(0, BINS-2)
        weight_hi = centers - lower
        mass = a.new_zeros((*a.shape[:-1], BINS))
        return mass.scatter_add(-1, lower, (1-weight_hi)*weights).scatter_add(-1,lower+1,weight_hi*weights)

def summarize(rows):
    return {key:float(np.median([r[key] for r in rows.values()])) for key in ("depth","radial_w1")}

def optimize(model, names, records, ctx, pe, device, epochs, seed):
    opt = torch.optim.AdamW(model.parameters(), lr=0.001)
    rng=np.random.default_rng(seed)
    axis=torch.linspace(0,1,BINS,device=device)
    for ep in range(epochs):
        order=rng.permutation(len(names))
        for start in range(0,len(order),4):
            block=[names[i] for i in order[start:start+4]]
            rows=[rng.choice(len(records[n][0]),768,replace=len(records[n][0])<768) for n in block]
            indices=[records[n][0][i] for n,i in zip(block,rows)]
            rays=pe[torch.from_numpy(np.stack(indices)).to(device)]
            out=model(torch.stack([ctx[n] for n in block]),rays)
            raw=np.stack([records[n][1][i] for n,i in zip(block,rows)]).astype(np.float32)
            mass=torch.from_numpy(raw).to(device)
            mass=mass / mass.sum(-1).clamp_min(1e-8)[...,None]
            target=torch.from_numpy(np.stack([records[n][2][i] for n,i in zip(block,rows)])).to(device)
            cdf_loss=(out.cumsum(-1)-mass.cumsum(-1)).abs()[...,:-1].mean()
            depth_loss=((out*axis).sum(-1)-target).abs().mean()
            loss=cdf_loss+depth_loss
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

def separated_peaks(profiles):
    """Flag two prominent interior peaks at least six bins apart."""
    interior = profiles[:, 1:-1]
    height = profiles.max(axis=-1)
    local = (interior > profiles[:, :-2]) & (interior >= profiles[:, 2:])
    main = np.where(local, interior, -1).argmax(axis=-1) + 1
    bins = np.arange(1, profiles.shape[1] - 1)
    prominent = local & (interior >= 0.20 * height[:, None])
    prominent &= (np.abs(bins[None] - main[:, None]) >= 6)
    secondary = np.where(prominent, interior, -1).argmax(axis=-1) + 1
    lo = np.minimum(main, secondary)[:, None]
    hi = np.maximum(main, secondary)[:, None]
    between = (lo < bins[None]) & (bins[None] < hi)
    valley = np.where(between, interior, np.inf).min(axis=-1)
    peak_min = profiles[np.arange(len(profiles)), secondary]
    return (height > 0) & prominent.any(axis=-1) & (valley <= 0.5 * peak_min)


@torch.inference_mode()
def evaluate(model, names, ctx, pe, device, stratify):
    rows = {}
    strata = {"two_separated_peaks": {}, "other_covered": {}}
    axis=np.linspace(0,1,BINS,dtype=np.float32)
    for name in names:
        raw,cov,peak,rmax=teacher(name)
        indices=np.flatnonzero((cov>=.02) & (raw.sum(-1)>1e-8))
        peak=peak/rmax
        values=[]; w1=[]
        for start in range(0,len(indices),1024):
            i=indices[start:start+1024]
            p=model(ctx[name][None],pe[torch.as_tensor(i,device=device)][None]).cpu().numpy()[0]
            target=raw[i]/np.maximum(raw[i].sum(-1,keepdims=True),1e-8)
            values.extend(np.abs(p@axis-peak[i]).tolist())
            w1.extend(np.abs(np.cumsum(p,axis=-1)-np.cumsum(target,axis=-1))[:,:-1].mean(-1).tolist())
        rows[name] = {"depth": float(np.median(values)), "radial_w1": float(np.mean(w1))}
        if stratify:
            two = separated_peaks(raw[indices])
            for label, group in (("two_separated_peaks", two), ("other_covered", ~two)):
                if group.sum() >= 32:
                    strata[label][name] = {
                        "rays": int(group.sum()),
                        "depth": float(np.median(np.asarray(values)[group])),
                        "radial_w1": float(np.mean(np.asarray(w1)[group])),
                    }
    return rows, strata

def main(args):
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    pe,_=ray_encodings()
    pe=pe.to(device)
    ctx={}; records={}
    original=splits()
    with Renders(args.renders,args.originals) as renders:
        available={split:[n for n in obj if n in renders.names] for split,obj in original.items()}
        if args.train_ray_cap < 0:
            raise ValueError("Negative training ray cap")
        if args.require_complete and available != original:
            raise RuntimeError("The full 819/90/90 original render corpus is required")
        if any(not v for v in available.values()):
            raise RuntimeError("All splits need at least one object")
        print("Frozen-encoder matched protocol",device,{k:len(v) for k,v in available.items()},flush=True)
        provenance={k:renders.source_counts(v) for k,v in available.items()}
        net=load_encoder(device)
        train_name_set=set(available['train'])
        ray_rng=np.random.default_rng(260823206)
        with torch.inference_mode():
            for idx,n in enumerate(sum(available.values(),[]),1):
                _,poses,pics=renders.views(n)
                ctx[n]=encoding(net,pics,poses,device)[0]
                if n in train_name_set:
                    p,cov,peak,rmax=teacher(n)
                    good=np.flatnonzero((cov>=.02) & (p.sum(-1)>1e-8))
                    if not len(good):
                        raise ValueError(f"No covered targets for {n}")
                    if args.train_ray_cap and len(good)>args.train_ray_cap:
                        good=np.sort(ray_rng.choice(good,args.train_ray_cap,replace=False))
                    mass=p[good]
                    if args.train_ray_cap:
                        mass=mass.astype(np.float16)
                    records[n]=(good,mass,peak[good]/rmax)
                if idx%30==0:
                    print(f"Prepared {idx} objects",flush=True)
        # Copy out of inference mode so the tensors can participate in backprop.
        ctx={n:v.clone() for n,v in ctx.items()}
        del net
    result={"coverage":{k:len(v) for k,v in available.items()},"epochs":args.epochs,"training_ray_cap":args.train_ray_cap,
            "seeds":args.seeds,"split_names":available,"input_provenance":provenance,"runs":[]}
    for seed in args.seeds:
        for mode in MODES:
            torch.manual_seed(seed)
            model=Head(mode,pe.shape[-1]).to(device)
            optimize(model,available["train"],records,ctx,pe,device,args.epochs,seed)
            model.eval()
            evaluations = {
                split: evaluate(model, available[split], ctx, pe, device, args.stratify_peaks)
                for split in ("val", "test")
            }
            scores = {split: evaluation[0] for split, evaluation in evaluations.items()}
            summary = {split: summarize(rows) for split, rows in scores.items()}
            run = {"seed": seed, "mode": mode, "median": summary, "per_object": scores}
            if args.stratify_peaks:
                run["peak_strata"] = {
                    split: evaluation[1] for split, evaluation in evaluations.items()
                }
            result["runs"].append(run)
            print(seed,mode,summary,flush=True)
            write_json(HERE/args.output,result)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--renders")
    p.add_argument("--originals")
    p.add_argument("--output",default="matched_representation_results.json")
    p.add_argument("--require-complete",action="store_true")
    p.add_argument("--epochs",type=int,default=12)
    p.add_argument("--stratify-peaks", action="store_true")
    p.add_argument("--train-ray-cap",type=int,default=0)
    p.add_argument("--seeds",type=int,nargs="+",default=(7,19,42))
    main(p.parse_args())
