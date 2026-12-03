"""Recalibration par analyse des probabilités passées (03/12/2026).

1. Calcule, pour chaque course de la base, les probabilités que notre modèle aurait données
   (cote du matin corrigée, puis correction par le mouvement de cote, puis cote au départ corrigée).
2. Cherche les schémas : taux de réussite réel par tranche de probabilité, par discipline,
   par taille du champ, par pays, par mouvement de cote, par rang.
3. Ajoute « les courses précédentes » : sur-performance passée du cheval et du jockey par rapport
   au modèle (calculée uniquement avec les courses antérieures, sans fuite).
4. Ajuste un modèle recalibré (logit conditionnel par course) sur l'apprentissage
   (avant le 01/06/2026), le teste sur les 6 derniers mois, puis vérifie sur TOUTE la base
   en glissant (ré-entraînement chaque mois, prédiction du mois suivant).
Usage : python scripts/recalibration_schemas.py  (sorties dans journal/tests/)
"""
import glob, json, os, sys
import numpy as np
import pandas as pd
from scipy.optimize import minimize

sys.path.insert(0, os.path.dirname(__file__))
import features as F

ROOT = os.path.join(os.path.dirname(__file__), "..")
CUT = "2026-06-01"
REG = json.load(open(os.path.join(ROOT, "config/reglages.json")))
EXP = REG["marche"]["exposant_biais_favori_outsider"]
MULT = REG["marche"]["multiplicateur_mouvement_cote_vs_proba_matin"]
OUT = os.path.join(ROOT, "journal/tests")
pd.set_option("display.width", 250)

# ---------------------------------------------------------------- données
fs = sorted(glob.glob(os.path.join(ROOT, "data/*.csv.gz"))) + sorted(glob.glob(os.path.join(ROOT, "data/quotidien/*.csv")))
raw = pd.concat([pd.read_csv(f, low_memory=False) for f in fs], ignore_index=True)
raw["musique"] = raw.musique.astype(str).str.lower()  # la base stocke la musique en majuscules
tmp = "/tmp/recal_all.csv"
raw.to_csv(tmp, index=False)
d = F.load(tmp)
os.remove(tmp)
d["fam"] = np.where(d.discipline.eq("PLAT"), "PLAT", np.where(d.discipline.isin(["ATTELE", "MONTE"]), "TROT", "OBSTACLE"))
ok = d.groupby("race").apply(lambda x: (x.cote_reference > 1).all() and (x.cote_direct > 1).all(), include_groups=False)
d = d[d.race.isin(ok[ok].index)].copy().sort_values(["date", "race", "num"]).reset_index(drop=True)
d["etranger"] = (d.pays.fillna("FRANCE") != "FRANCE").astype(int)
d["handicap"] = (d.libelle.fillna("") + " " + d.conditions.fillna("")).str.upper().str.contains("HANDICAP").astype(int)
d["drift"] = d.cote_direct / d.cote_reference - 1
print(f"Base : {d.race.nunique()} courses, {len(d)} partants, {d.date.min()} -> {d.date.max()}")


def norm(s):
    s = pd.Series(np.asarray(s, float), index=d.index if len(s) == len(d) else None)
    return s / s.groupby(d.race.values).transform("sum")


def mult(x):
    if x < -0.4: return MULT["baisse_plus_40pct"]
    if x < -0.2: return MULT["baisse_20_40pct"]
    if x < -0.05: return MULT["baisse_5_20pct"]
    if x <= 0.05: return MULT["stable_5pct"]
    if x <= 0.2: return MULT["hausse_5_20pct"]
    if x <= 0.4: return MULT["hausse_20_40pct"]
    if x <= 1: return MULT["hausse_40_100pct"]
    return MULT["hausse_plus_100pct"]


a = d.fam.map(EXP).values
d["p_matin"] = norm((1 / d.cote_reference.values) ** a).values
d["p_mouv"] = norm(d.p_matin.values * d.drift.map(mult).values).values
d["p_depart"] = norm((1 / d.cote_direct.values) ** a).values

# ------------------------------------------------- courses précédentes (sans fuite)
# résidu = gagné - probabilité au départ, cumulé sur les courses ANTÉRIEURES du cheval / du jockey
d["res"] = d.win - d.p_depart
for key, nm in [("nom", "cheval"), ("jockey", "jockey")]:
    g = d.groupby(key, sort=False)
    # exclure les courses du même jour (ordre intra-journée inconnu)
    day = d.groupby([key, "date"], sort=False).res.agg(["sum", "count"]).reset_index()
    day = day.sort_values([key, "date"])
    day["cum_res"] = day.groupby(key)["sum"].cumsum() - day["sum"]
    day["cum_n"] = day.groupby(key)["count"].cumsum() - day["count"]
    d = d.merge(day[[key, "date", "cum_res", "cum_n"]], on=[key, "date"], how="left")
    k = 5 if nm == "cheval" else 30  # rétrécissement vers 0 (peu d'historique = peu de poids)
    d[f"surperf_{nm}"] = d.cum_res / (d.cum_n + k)
    d[f"n_prec_{nm}"] = d.cum_n
    d = d.drop(columns=["cum_res", "cum_n"])
d = d.sort_values(["date", "race", "num"]).reset_index(drop=True)
d["rang"] = d.groupby("race").p_depart.rank(ascending=False, method="first")


# ---------------------------------------------------------------- 2. schémas
def roi(x, col="cote_direct"):
    return (x.win * x[col]).sum() / max(len(x), 1) - 1


def table(df, by, p="p_depart"):
    t = df.groupby(by, observed=True).apply(lambda x: pd.Series({
        "partants": len(x), "proba_moy": x[p].mean(), "gagne": x.win.mean(),
        "ratio_reel_sur_prevu": x.win.mean() / x[p].mean(), "rendement": roi(x)}), include_groups=False)
    return t


tr, te = d[d.date < CUT], d[d.date >= CUT]
bins = [0, .02, .05, .1, .15, .2, .3, .4, .5, .6, 1]
lignes = []
print("\n=== Schéma 1 : réel vs prévu par tranche de probabilité (cote au départ corrigée) ===")
for nm, df in [("apprentissage", tr), ("test 6 mois", te)]:
    t = table(df, pd.cut(df.p_depart, bins))
    print(f"-- {nm}"); print(t.round(3).to_string())
    lignes.append(t.assign(jeu=nm, schema="tranche_proba"))
print("\n=== Schéma 2 : même chose, par discipline / pays / taille du champ / handicap (test 6 mois) ===")
for col, lab in [("fam", "discipline"), ("etranger", "étranger"), ("handicap", "handicap")]:
    for v, x in te.groupby(col):
        t = table(x, pd.cut(x.p_depart, [0, .05, .15, .3, .5, 1]))
        print(f"-- {lab} = {v}"); print(t[["partants", "proba_moy", "gagne", "ratio_reel_sur_prevu", "rendement"]].round(3).to_string())
print("\n=== Schéma 3 : mouvement de cote matin -> départ (votre hypothèse : jouer les fortes baisses) ===")
db = [-1, -.6, -.5, -.4, -.3, -.2, -.05, .05, .2, .4, 1, 100]
for nm, df in [("apprentissage", tr), ("test 6 mois", te)]:
    t = table(df, pd.cut(df.drift, db), p="p_depart")
    t["ratio_vs_matin"] = df.groupby(pd.cut(df.drift, db), observed=True).apply(lambda x: x.win.mean() / x.p_matin.mean(), include_groups=False)
    print(f"-- {nm}"); print(t.round(3).to_string())
    lignes.append(t.assign(jeu=nm, schema="mouvement_cote"))
print("\n  Baisse > 40 % selon la cote finale (test 6 mois) :")
x = te[te.drift < -0.4]
print(table(x, pd.cut(x.cote_direct, [1, 3, 5, 8, 12, 20, 1000])).round(3).to_string())
print("\n=== Schéma 4 : courses précédentes (sur-performance passée du cheval vs modèle), test 6 mois ===")
x = te[te.n_prec_cheval >= 3]
print(table(x, pd.qcut(x.surperf_cheval, 5, duplicates="drop")).round(3).to_string())
x = te[te.n_prec_jockey >= 30]
print("  jockey :"); print(table(x, pd.qcut(x.surperf_jockey, 5, duplicates="drop")).round(3).to_string())
pd.concat(lignes).to_csv(os.path.join(OUT, "schemas_probabilites_2026-12-03.csv"))

# ---------------------------------------------------------------- 3. modèle recalibré
DB = [-np.inf, -.4, -.2, -.05, .05, .2, .4, 1, np.inf]


def design(df):
    lp = np.log(df.p_depart.clip(1e-6)).values
    lm = np.log(df.p_matin.clip(1e-6)).values
    cols, names = [], []
    for f in ["PLAT", "TROT", "OBSTACLE"]:
        m = (df.fam == f).values
        cols += [lp * m, lm * m]; names += [f"log_p_depart_{f}", f"log_p_matin_{f}"]
    for v, nm in [(df.etranger.values, "etranger"), (df.handicap.values, "handicap"), ((df.n > 12).values, "champ_13plus")]:
        cols.append(lp * v); names.append(f"log_p_depart_x_{nm}")
    bk = pd.cut(df.drift, DB, labels=False).values
    for b in range(len(DB) - 1):
        if b == 3: continue  # stable = référence
        cols.append((bk == b).astype(float)); names.append(f"mouvement_{b}")
    for c in ["surperf_cheval", "surperf_jockey"]:
        cols.append(df[c].fillna(0).values); names.append(c)
    return np.column_stack(cols), names


def fit(df, l2=1e-3):
    X, names = design(df)
    r = pd.factorize(df.race)[0]
    y = df.win.values

    def f(b):
        u = X @ b
        u = u - pd.Series(u).groupby(r).transform("max").values
        e = np.exp(u)
        s = np.bincount(r, e)
        ll = -(u[y == 1] - np.log(s[r[y == 1]])).sum() / len(s) + l2 * (b ** 2).sum()
        g = -(X[y == 1].sum(0) - ((e / s[r]) @ X)) / len(s) + 2 * l2 * b
        return ll, g
    b0 = np.zeros(X.shape[1]); b0[names.index("log_p_depart_PLAT")] = b0[names.index("log_p_depart_TROT")] = b0[names.index("log_p_depart_OBSTACLE")] = 1
    res = minimize(f, b0, jac=True, method="L-BFGS-B")
    return res.x, names


def predict(df, b):
    X, _ = design(df)
    u = X @ b
    u = u - pd.Series(u).groupby(df.race.values).transform("max").values
    e = np.exp(u)
    return e / pd.Series(e).groupby(df.race.values).transform("sum").values


def score(df, p, lab):
    t = df.assign(p=p)
    top = t.loc[t.groupby("race").p.idxmax()]
    ll = -np.log(t.loc[t.win == 1, "p"].clip(1e-9)).sum() / t.race.nunique()
    b = pd.cut(t.p, bins)
    g = t.groupby(b, observed=True).agg(n=("win", "size"), w=("win", "mean"), pm=("p", "mean"))
    ece = (g.n * (g.w - g.pm).abs()).sum() / g.n.sum()
    vb = t[(t.p * t.cote_direct >= 1.2) & (t.cote_direct <= 20)]
    return dict(methode=lab, courses=t.race.nunique(), gagnants_1er_choix=round(top.win.mean(), 4), logloss=round(ll, 4),
                erreur_calibration=round(ece, 4), paris_valeur=len(vb), rendement_valeur=round(roi(vb), 4))


b, names = fit(tr)
print("\n=== Modèle recalibré : coefficients (apprentissage) ===")
print(pd.Series(b, index=names).round(3).to_string())
res = []
for nm, df in [("apprentissage", tr), ("test 6 mois", te)]:
    for col, lab in [("p_matin", "Cote du matin corrigée"), ("p_mouv", "Matin x mouvement (modèle du contrôle)"), ("p_depart", "Cote au départ corrigée (méthode actuelle)")]:
        res.append(dict(jeu=nm, **score(df, df[col].values, lab)))
    res.append(dict(jeu=nm, **score(df, predict(df, b), "Recalibré (schémas + courses précédentes)")))

# ---------------------------------------------------------------- 4. vérification sur toute la base
mois = sorted(d.date.str[:7].unique())
preds = []
for m in mois[3:]:
    trm = d[d.date < m + "-01"]
    tem = d[d.date.str[:7] == m]
    bm, _ = fit(trm)
    preds.append(pd.Series(predict(tem, bm), index=tem.index))
pw = pd.concat(preds)
dw = d.loc[pw.index]
for col, lab in [("p_depart", "Cote au départ corrigée (méthode actuelle)")]:
    res.append(dict(jeu=f"glissant {mois[3]} -> {mois[-1]}", **score(dw, dw[col].values, lab)))
res.append(dict(jeu=f"glissant {mois[3]} -> {mois[-1]}", **score(dw, pw.values, "Recalibré (schémas + courses précédentes)")))
# mois par mois : le recalibré bat-il la méthode actuelle ?
mm = []
for m in mois[3:]:
    x = dw[dw.date.str[:7] == m]; px = pw.loc[x.index]
    l0 = -np.log(x.loc[x.win == 1, "p_depart"].clip(1e-9)).sum() / x.race.nunique()
    l1 = -np.log(px[x.win == 1].clip(1e-9)).sum() / x.race.nunique()
    mm.append(dict(mois=m, courses=x.race.nunique(), logloss_actuel=round(l0, 4), logloss_recalibre=round(l1, 4), mieux=l1 < l0))
mm = pd.DataFrame(mm)
o = pd.DataFrame(res)
print("\n=== Résultats ==="); print(o.to_string(index=False))
print("\n=== Mois par mois (vérification sur toute la base) ==="); print(mm.to_string(index=False))
print(f"Mois où le recalibré fait mieux : {mm.mieux.sum()}/{len(mm)}")
o.to_csv(os.path.join(OUT, "recalibration_2026-12-03.csv"), index=False)
mm.to_csv(os.path.join(OUT, "recalibration_glissant_2026-12-03.csv"), index=False)
pd.Series(b, index=names).to_csv(os.path.join(OUT, "recalibration_coefficients_2026-12-03.csv"))
