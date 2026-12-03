import numpy as np, pandas as pd, pickle, warnings, re
warnings.filterwarnings("ignore")
P_va, P_te = pickle.load(open("ens_preds.pkl", "rb"))
d = pd.read_pickle("d_plus.pkl")
te = d[(d.date >= "2026-11-25") & (d.date < "2026-12-02")]
names = {"lr": "régression logistique", "gbp": "arbres prudents", "gbm": "arbres moyens", "gbx": "arbres très complexes"}
rows = []; tops = {}
for k, p in P_te.items():
    t = te.assign(p=p); top = t.loc[t.groupby("race").p.idxmax()]
    tops[k] = top.set_index("race").win
    if k.startswith("cote"): lab = k.replace("_", " ")
    else:
        tag, n, m = k.split("|"); lab = f"[{tag}] {'base' if int(n) < 30 else 'base+historique'} — {names[m]}"
    rows.append((lab, top.win.mean()))
print("Taux de courses gagnées par modèle (premier choix), dernière semaine,", te.race.nunique(), "courses :")
for lab, v in sorted(rows, key=lambda x: -x[1]): print(f"  {v:.1%}  {lab}")
W = pd.DataFrame(tops)
fail_all = W.index[W.sum(1) == 0]; ok_any = W.index[W.sum(1) > 0]
print(f"\nCourses où AUCUN modèle n'a trouvé le gagnant : {len(fail_all)} sur {len(W)} ({len(fail_all)/len(W):.0%})")

# ---- caractéristiques connues AVANT la course, au niveau de la course ----
def race_feats(df):
    g = df.groupby("race")
    f = pd.DataFrame({
        "partants": g.size(),
        "proba_favori_matin": g.p_cote_reference.max(),
        "cote_favori_matin": g.cote_reference.min(),
        "ecart_1er_2e": g.p_cote_reference.apply(lambda s: s.nlargest(2).iloc[0] - s.nlargest(2).iloc[-1]),
        "entropie": g.p_cote_reference.apply(lambda s: -(s * np.log(s)).sum()),
        "plat": g.is_plat.first(),
        "monte": g.discipline.first().eq("MONTE").astype(int),
        "handicap": g.conditions.first().fillna("").str.upper().str.contains("HANDICAP").astype(int),
        "autostart": g.conditions.first().fillna("").str.upper().str.contains("AUTOSTART").astype(int),
        "france": g.pays.first().eq("FRANCE").astype(int),
        "distance": g.distance.first(),
        "age_moyen": g.age.mean(),
        "part_peu_courus": g.nb_courses.apply(lambda s: (s < 5).mean()),
        "dispersion_forme": g.form_decay.std(),
    })
    return f
F = race_feats(te)
print("\nPoints communs : courses où tous ont échoué vs les autres (moyennes)")
print(pd.DataFrame({"tous_echoues": F.loc[fail_all].mean(), "autres": F.loc[ok_any].mean()}).round(3).to_string())
pickle.dump((fail_all, F), open("echecs_semaine.pkl", "wb"))

# ---- règle d'exclusion apprise sur une grande période, testée sur une autre ----
t = pd.read_pickle("annee_preds.pkl")       # prédictions mois par mois du modèle 'départ' (déc. 2025 -> déc. 2026)
t = t.merge(d[["race", "num", "conditions", "pays", "nb_courses"]].drop_duplicates(["race", "num"]), on=["race", "num"], how="left", suffixes=("", "_y"))
for c in ["conditions", "pays", "nb_courses"]:
    if c + "_y" in t: t[c] = t[c].fillna(t[c + "_y"])
top = t.loc[t.groupby("race").p.idxmax()].set_index("race")
FF = race_feats(t)
FF["gagne"] = top.win; FF["cote"] = top.cote_direct; FF["date"] = top.date
A = FF[FF.date < "2026-06-01"]; B = FF[FF.date >= "2026-06-01"]
from sklearn.linear_model import LogisticRegression
cols = [c for c in FF.columns if c not in ("gagne", "cote", "date")]
mu, sd = A[cols].mean(), A[cols].std() + 1e-9
clf = LogisticRegression(C=0.5, max_iter=2000).fit(((A[cols] - mu) / sd).fillna(0), A.gagne)
print("\nRègle apprise (déc. 2025 -> mai 2026) : coefficients (+ = course plus prévisible)")
print(pd.Series(clf.coef_[0], index=cols).sort_values().round(3).to_string())
B = B.assign(score=clf.predict_proba(((B[cols] - mu) / sd).fillna(0))[:, 1])
def roi(x): return (x.gagne * x.cote).sum() / max(len(x), 1) - 1
print(f"\nTest juin -> déc. 2026 ({len(B)} courses) : toutes les courses : 1er choix gagne {B.gagne.mean():.1%}, rendement {roi(B):+.1%}")
for q in [0.25, 0.5, 0.75]:
    thr = B.score.quantile(q); keep = B[B.score >= thr]; drop = B[B.score < thr]
    print(f"  on écarte les {q:.0%} de courses jugées les plus imprévisibles : gardées {len(keep)} -> gagne {keep.gagne.mean():.1%}, rendement {roi(keep):+.1%} | écartées : gagne {drop.gagne.mean():.1%}, rendement {roi(drop):+.1%}")
# règle simple et lisible
for lab, m in [("favori du matin à au moins 35 % de probabilité", B.proba_favori_matin >= 0.35),
               ("12 partants ou moins", B.partants <= 12),
               ("pas un handicap", B.handicap == 0),
               ("favori >= 35 % ET <= 12 partants ET pas handicap", (B.proba_favori_matin >= 0.35) & (B.partants <= 12) & (B.handicap == 0))]:
    k = B[m]; print(f"  règle simple « {lab} » : {len(k)} courses gardées ({len(k)/len(B):.0%}), gagne {k.gagne.mean():.1%}, rendement {roi(k):+.1%}")
