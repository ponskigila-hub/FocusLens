"""Gap Train/Validation yang adil (Train tanpa augmentasi) dan CI bootstrap per peserta.

Jalankan setelah evaluate untuk semua run: python -m focuslens.gap
"""
import json

import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import f1_score,roc_auc_score
from focuslens.inference import load_model
from focuslens.evaluate import run_predictions
from focuslens.fusion import behavior
C=["Fokus","Bosan","Terdistraksi"]; R=Path("reports/results")
E=["B0","E1","E2","E3","E5","E6"]
f=lambda y,p:f1_score(y,p,average="macro",labels=range(3),zero_division=0)
a=lambda y,p:np.mean([roc_auc_score(y==k,p[:,k]) for k in range(3)])


def main() -> None:
    out={}
    m=pd.read_csv("data/processed/manifest.csv"); tr=m[m.split=="Train"]
    tr=tr[[Path(f"data/processed/cache/Train/{c}.npz").exists() for c in tr.clip_id]].reset_index(drop=True)
    for e in E:
        net,cfg=load_model(Path(f"runs/{e}/best.pt")); p=run_predictions(net,tr,Path("data/processed/cache"),behavior=behavior("Train",tr.clip_id) if cfg.get("behavior") else None); y=tr.label_idx.to_numpy()
        out[e]={"train_bersih":{"macro_f1":f(y,p.argmax(1)),"auroc":a(y,p)}}
    for s in("Validation","Test"):
        D={e:pd.read_csv(R/e/s/"predictions.csv") for e in E}
        assert all((D[e].clip_id==D["E3"].clip_id).all() for e in E)
        y=D["E3"].label.map(C.index).to_numpy(); P={e:D[e][[f"p_{c}" for c in C]].to_numpy() for e in E}
        pr={e:D[e].pred.map(C.index).to_numpy() for e in E}
        idx=list(D["E3"].groupby("subject").indices.values()); rng=np.random.default_rng(42); B={e:[] for e in E}
        while len(B["E3"])<1000:
            i=np.concatenate([idx[j] for j in rng.integers(len(idx),size=len(idx))])
            if len(set(y[i]))<3: continue
            for e in E:B[e].append((f(y[i],pr[e][i]),a(y[i],P[e][i])))
        ci=lambda v:np.percentile(v,[2.5,97.5],axis=0).T.tolist()
        for e in E:
            b=np.array(B[e]); c=ci(b); out[e][s]={"macro_f1":f(y,pr[e]),"macro_f1_ci":c[0],"auroc":a(y,P[e]),"auroc_ci":c[1]}
        for x,z in(("E6","B0"),("E6","E3"),("E6","E5"),("E5","E3"),("E5","E2"),("E3","E2")):
            c=ci(np.array(B[x])-np.array(B[z])); out.setdefault("selisih",{}).setdefault(s,{})[f"{x}-{z}"]={"macro_f1_ci":c[0],"auroc_ci":c[1]}
    (R/"overfit").mkdir(exist_ok=True); (R/"overfit/gap.json").write_text(json.dumps(out,indent=2)); print(json.dumps(out))


if __name__ == "__main__":
    main()
