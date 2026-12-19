"""Development-era selection of SAGE-F settings (FY2010 to FY2017, few-shot scenario). Not part of run_all.py.

Final evaluation uses all years; settings below were fixed on this subset only.
"""
import time
import numpy as np, pandas as pd, torch
import config, tables as T
import features as F, spatial as sp, sage_f as S, baselines as B, evaluation as E
panel = F.build_panel()
dev = panel[panel.year <= 2017].copy()
gdf = sp.load_states(); order = gdf.state.tolist(); nb = sp.build_adjacency(gdf)
reg = dict(zip(gdf.state, gdf.region)); edges_all = sp.edge_list(nb, order)
base = S.SAGEConfig(max_epochs=500, patience=1000, lr=0.03, lr_u=0.1, lam_u=0.5, l2_skip=0.02, l2_deep=0.05)
grid = {"base ep300": (S.variant(base, fixed_epochs=300), 300),
        "ep500": (S.variant(base, fixed_epochs=500), 500),
        "dropout 0": (S.variant(base, dropout=0.0, fixed_epochs=300), 300),
        "single-task": (S.variant(base, multitask=False, fixed_epochs=300), 300),
        "small H16 h6": (S.variant(base, H=16, h=6, fixed_epochs=300), 300),
        "lap 0": (S.variant(base, lam_lap=0.0, fixed_epochs=300), 300),
        "l2 .005/.05": (S.variant(base, l2_skip=0.005, fixed_epochs=300), 300),
        "age_weight 1": (S.variant(base, age_weight=1.0, fixed_epochs=300), 300)}
rows = []
for split in range(4):
    rng = np.random.default_rng(300 + split); states = list(order); rng.shuffle(states)
    val_states = sorted(states[:10]); tr_states = sorted(set(states) - set(val_states))
    train, test, sc = F.prepare_split(dev, order, nb, tr_states, val_states, reveal_until=2013)
    have = set(train.meta.state); W = S.imputation_matrix(order, nb, reg, have); tmask = np.array([s in have for s in order])
    edges = edges_all[tmask[edges_all[:,0]] & tmask[edges_all[:,1]]]
    for name, (cfg, ep) in grid.items():
        net, curve, _ = S.train_member(train, len(order), W, edges, tmask, cfg, 3, epochs=ep, val=test, val_u_mode="own")
        # evaluate at end of training
        Xv, yv, offv, sv = S._tensors(test)
        with torch.no_grad():
            nll = S.nb_nll(yv, net.forward_groups(net.groups_for(Xv, sv, "own")) + offv, net.log_alpha)[:, 0].mean().item()
        rows.append(dict(cfg=name, split=split, nll=nll))
    g = B.RidgeStateNB(seed=split).fit(train); p = g.predict(test)
    nll = S.nb_nll(torch.tensor(test.y[:,0]), torch.log(torch.tensor(p["mu"], dtype=torch.float32)), torch.log(torch.tensor(float(p["alpha"])))).mean().item()
    rows.append(dict(cfg="GLMM-type (reference)", split=split, nll=nll))
r = pd.DataFrame(rows); print(r.groupby("cfg").nll.agg(["mean","std"]).round(3).sort_values("mean").to_string())

res = r.groupby("cfg").nll.agg(["mean", "std"]).round(3).sort_values("mean").reset_index().rename(columns={"cfg": "Configuration", "mean": "Mean validation NLL", "std": "SD over splits"})
T.save_table(res, "Table_D1_development_selection", "Development-era few-shot validation (lower is better)", digits=3)
