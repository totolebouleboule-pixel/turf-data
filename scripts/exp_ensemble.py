import numpy as np, pandas as pd, warnings
warnings.filterwarnings("ignore")
src = open("recherche.py").read()
pre = src.split("BASE = [")[0].split("d = pd.read_pickle")[0]
exec(pre)
d = pd.read_pickle("d_plus.pkl")
exec("BASE = [" + src.split("BASE = [")[1].split("cands = {}")[0])
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
specs = []
for tag, extra in [("matin", MATIN), ("depart", MATIN + DEPART)]:
    for fs in [BASE, BASE + NEW]:
        specs += [(tag, extra + fs, "lr"), (tag, extra + fs, "gbp"), (tag, extra + fs, "gbm"), (tag, extra + fs, "gbx")]
def mk(k):
    return {"lr": LogisticRegression(C=0.1, max_iter=2000),
            "gbp": HistGradientBoostingClassifier(max_iter=300, max_depth=5, learning_rate=0.05, min_samples_leaf=300, l2_regularization=2.0, random_state=0),
            "gbm": HistGradientBoostingClassifier(max_iter=500, max_depth=8, learning_rate=0.05, min_samples_leaf=100, l2_regularization=1.0, random_state=0),
            "gbx": HistGradientBoostingClassifier(max_iter=1500, max_depth=None, max_leaf_nodes=255, learning_rate=0.1, min_samples_leaf=5, early_stopping=False, random_state=0)}[k]
def fitpred(trd, ted, cols, k):
    Xa, Xb = feats(trd, cols), feats(ted, cols)
    if k == "lr":
        mu, sd = Xa.mean(), Xa.std() + 1e-9; Xa, Xb = ((Xa - mu) / sd).fillna(0), ((Xb - mu) / sd).fillna(0)
    p = mk(k).fit(Xa, trd.win).predict_proba(Xb)[:, 1]
    p = pd.Series(p, index=ted.index); return (p / p.groupby(ted.race).transform("sum")).values
P_va, P_te = {}, {}
for i, (tag, cols, k) in enumerate(specs):
    key = f"{tag}|{len(cols)}|{k}"
    P_va[key] = fitpred(tr, va, cols, k); P_te[key] = fitpred(trall, te, cols, k)
    print(i + 1, "/", len(specs), key, flush=True)
for nm, col in [("cote_matin", "p_cote_reference"), ("cote_depart", "p_cote_direct")]:
    for P, df in [(P_va, va), (P_te, te)]:
        q = df[col] ** 1.11; P[nm] = (q / q.groupby(df.race).transform("sum")).values
import pickle; pickle.dump((P_va, P_te), open("ens_preds.pkl", "wb"))
def ev(df, p):
    r = evalp(df, p); return f"gagnants {r['gagnants']:.1%} | placés {r['places']:.1%} | logloss {r['logloss']:.4f} | rendement 1er choix {r['rendement']:+.1%}"
groups = {
 "Cote au départ seule": ["cote_depart"],
 "Moyenne de TOUS les modèles (y compris très complexes)": [k for k in P_te if not k.startswith("cote")],
 "Moyenne des modèles raisonnables (sans les très complexes)": [k for k in P_te if not k.startswith("cote") and not k.endswith("gbx")],
 "Moyenne raisonnables + cotes": [k for k in P_te if not k.endswith("gbx")],
 "Moyenne des modèles du matin (raisonnables + cote du matin)": [k for k in P_te if (k.startswith("matin") and not k.endswith("gbx")) or k == "cote_matin"],
 "Cote du matin seule": ["cote_matin"],
}
for nm, ks in groups.items():
    for lab, P, df in [("validation 3 sem.", P_va, va), ("dernière semaine", P_te, te)]:
        p = np.mean([P[k] for k in ks], axis=0)
        print(f"{nm} [{lab}] : {ev(df, p)}")
# géométrique (moyenne des log) des raisonnables
ks = groups["Moyenne raisonnables + cotes"]
for lab, P, df in [("validation 3 sem.", P_va, va), ("dernière semaine", P_te, te)]:
    p = np.exp(np.mean([np.log(np.clip(P[k], 1e-9, None)) for k in ks], axis=0))
    print(f"Moyenne géométrique raisonnables + cotes [{lab}] : {ev(df, p)}")
