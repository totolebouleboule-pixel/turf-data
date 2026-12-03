"""Jugement du modèle composite EXPÉRIMENTAL sur les courses FUTURES (postérieures à sa base).
Coefficients et état figés (config/modele_composite.json) ; Elo recalculé course par course sur toutes
les données (base + data/quotidien). Compare au marché et à l'équation officielle (reglages.json).
Usage : python scripts/evaluer_composite.py   (à lancer à chaque recalibration du dimanche)
"""
import glob, json, os, sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
import features as F
import composite as C

ROOT = os.path.join(os.path.dirname(__file__), "..")
REG = json.load(open(os.path.join(ROOT, "config/reglages.json")))
EXP = REG["marche"]["exposant_biais_favori_outsider"]
MC = json.load(open(os.path.join(ROOT, "config/modele_composite.json")))
fs = sorted(glob.glob(os.path.join(ROOT, "data/*.csv.gz"))) + sorted(glob.glob(os.path.join(ROOT, "data/quotidien/*.csv")))
raw = pd.concat([pd.read_csv(f, low_memory=False) for f in fs], ignore_index=True).drop_duplicates(["date", "reunion", "course", "num"])
tmp = "/tmp/eval_composite.csv"; raw.to_csv(tmp, index=False); d = F.load(tmp); os.remove(tmp)
d["fam"] = np.where(d.discipline.eq("PLAT"), "PLAT", np.where(d.discipline.isin(["ATTELE", "MONTE"]), "TROT", "OBSTACLE"))
d = d.sort_values(["date", "reunion", "course", "num"]).reset_index(drop=True)
ratings, counts = {}, {}
pre = np.full(len(d), 1500.0); prec = np.zeros(len(d))
names = d.nom.values; pos = d.place_arrivee.values.astype(float)
for idx in sorted(d.groupby("race", sort=False).indices.values(), key=lambda ix: ix[0]):
    nm = names[idx]; r = np.array([ratings.get(k, 1500.0) for k in nm]); pre[idx] = r
    prec[idx] = [counts.get(k, 0) for k in nm]
    if len(idx) < 2: continue
    pp = np.where(np.isnan(pos[idx]), 99.0, pos[idx])
    S = ((pp[:, None] < pp[None, :]) + 0.5 * (pp[:, None] == pp[None, :])).sum(1) - 0.5
    E = (1 / (1 + 10 ** ((r[None, :] - r[:, None]) / 400))).sum(1) - 0.5
    for k, v in zip(nm, r + 64 * (S - E) / (len(idx) - 1)):
        ratings[k] = v; counts[k] = counts.get(k, 0) + 1
d["elo"] = pre; d["elo_n"] = prec
fut = d[d.date > MC["date_base"]].copy()
if fut.empty:
    raise SystemExit(f"Aucune course postérieure au {MC['date_base']} dans data/ : rien à juger pour l'instant.")
fut = C.enrich(fut.reset_index(drop=True), EXP)
fut = fut[fut.full].reset_index(drop=True)
H = C.masks(fut, MC["etat"])
race = pd.factorize(fut.race)[0]
off = REG["modele_optimal"]["depart"]["coefficients"]
b_eq = np.array([off.get(k.replace("lp_", "lp_depart_"), off.get(k, 0.0)) for k in C.BASE])
preds = {"Marché": fut.p.values, "Équation officielle": C.predict(C.design(fut, H, []), race, b_eq)}
for v in ["honnete", "triche"]:
    crit = MC[v]["criteres"]; co = MC[v]["coefficients"]
    preds[f"Composite {v}"] = C.predict(C.design(fut, H, crit), race, np.array([co[k] for k in C.BASE + crit]))
rows = []
for lab, p in preds.items():
    t = fut[["race", "win", "cote_direct"]].assign(p=p)
    top = t.loc[t.groupby("race").p.idxmax()]
    vb = t[(t.p * t.cote_direct >= 1.2) & (t.cote_direct <= 20)]
    rows.append(dict(modele=lab, courses=t.race.nunique(), gagnants_1er=round(top.win.mean(), 4),
                     logloss=round(-np.log(t.p[t.win == 1]).sum() / t.race.nunique(), 4),
                     paris_valeur=len(vb), rendement_valeur=round((vb.win * vb.cote_direct).sum() / max(len(vb), 1) - 1, 4)))
print(f"Courses jugées : du {fut.date.min()} au {fut.date.max()}")
print(pd.DataFrame(rows).to_string(index=False))
print("Règle : n'adopter le composite que s'il bat l'équation officielle en logloss sur au moins 2 000 courses futures.")
