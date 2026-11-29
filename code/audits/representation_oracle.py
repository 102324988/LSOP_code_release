
"""Teacher-informed compression audit for the full held-out split."""
import json

import numpy as np

from audit_paths import E0 as DATA, HERE, splits, write_json

names = splits()["test"]
rows={}
axis=np.linspace(0.0,1.0,96)
for name in names:
    directory=DATA/"output/gso_d4"/name/"profiles"
    p=np.load(directory/"profiles.npy").reshape(-1,96).astype(float)
    c=np.load(directory/"coverage.npy").reshape(-1)
    rmax=json.loads((directory/"meta.json").read_text())["rmax"]
    keep=(c>=0.02)&(p.sum(-1)>1e-12)
    reference=np.load(directory/"depth_peak.npy").reshape(-1)[keep]/rmax
    mass=p[keep]/p[keep].sum(-1,keepdims=True)
    cdf=np.cumsum(mass,axis=-1)
    rows[name]={}
    for label,quantiles in (("one_depth",(0.5,)),("three_equal_mass_layers",(1/6,0.5,5/6))):
        indices=np.stack([(cdf>=x).argmax(-1) for x in quantiles],axis=1)
        approx=((indices[:,:,None]<=np.arange(96)[None,None,:])).mean(1)
        w1=np.abs(cdf[:,:-1]-approx[:,:-1]).mean(-1)
        error=np.abs(axis[indices].mean(-1)-reference)
        rows[name][label]={"mean_w1":float(w1.mean()),"median_depth_error":float(np.median(error))}
    rows[name]["complete_profile"]={"mean_w1":0.0,
          "median_depth_error":float(np.median(np.abs(mass@axis-reference)))}
modes=next(iter(rows.values()))
summary={mode:{key:float(np.median([r[mode][key] for r in rows.values()])) for key in modes[mode]} for mode in modes}
d=np.array([r["three_equal_mass_layers"]["mean_w1"]-r["one_depth"]["mean_w1"] for r in rows.values()])
rng=np.random.default_rng(260823206)
idx=rng.integers(0,len(d),size=(30000,len(d)))
data={"n":len(rows),"summary":summary,"median_paired_w1_difference":float(np.median(d)),
      "ci95":np.quantile(np.median(d[idx],axis=1),[.025,.975]).tolist(),"per_object":rows}
write_json(HERE / "representation_oracle_metrics.json", data)
print(json.dumps({k:v for k,v in data.items() if k!="per_object"}))
