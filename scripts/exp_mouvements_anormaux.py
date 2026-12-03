import numpy as np, pandas as pd, warnings
warnings.filterwarnings("ignore")
d = pd.read_pickle("d.pkl")
d = d[d.fam.isin(["PLAT", "TROT"])]
d = d[d.groupby("race").cote_reference.transform(lambda x: (x.notna() & (x > 1)).all())].copy()
d["drift"] = d.cote_direct / d.cote_reference - 1
d["hc"] = d.conditions.fillna("").str.upper().str.contains("HANDICAP") if "conditions" in d else False
g = d.groupby("race")
fav_idx = g.cote_reference.idxmin()
fav = d.loc[fav_idx].set_index("race")
R = pd.DataFrame({
    "date": fav.date, "fam": fav.fam, "n": g.size(),
    "p_fav": g.p_cote_reference.max(),
    "fav_drift": fav.drift,                                        # le favori du matin dérive-t-il ?
    "max_chute_autre": d.drop(index=fav_idx).groupby("race").drift.min(),   # plus forte baisse de cote d'un autre cheval
    "nb_chutes_40": g.drift.apply(lambda s: (s < -0.4).sum()),
    "fav_gagne": fav.win, "fav_cote": fav.cote_direct,
})
# premier choix au départ (cote finale)
top = d.loc[g.cote_direct.idxmin()].set_index("race")
R["top_gagne"] = top.win; R["top_cote"] = top.cote_direct
R["chute_gagne"] = d.loc[d.drop(index=fav_idx).groupby("race").drift.idxmin()].set_index("race").win
R["chute_cote"] = d.loc[d.drop(index=fav_idx).groupby("race").drift.idxmin()].set_index("race").cote_direct
R["filtre"] = (R.p_fav >= 0.35) & (R.n <= 12)
def roi(w, c): return (w * c).sum() / max(len(w), 1) - 1
def bloc(x, lab):
    print(f"  {lab:58s} {len(x):6d} courses | favori matin gagne {x.fav_gagne.mean():5.1%} (rend. {roi(x.fav_gagne, x.fav_cote):+6.1%}) | favori au départ gagne {x.top_gagne.mean():5.1%} (rend. {roi(x.top_gagne, x.top_cote):+6.1%})")
for per, m in [("PÉRIODE A (déc. 2024 -> mai 2026)", R.date < "2026-06-01"), ("PÉRIODE B (juin -> déc. 2026)", R.date >= "2026-06-01")]:
    x = R[m]; print("\n" + per)
    bloc(x, "toutes les courses")
    bloc(x[x.filtre], "filtre actuel (favori >= 35 %, <= 12 partants)")
    for lab, mm in [("favori du matin stable ou en baisse (dérive <= +10 %)", x.fav_drift <= 0.10),
                    ("favori du matin qui dérive de +10 à +40 %", (x.fav_drift > 0.10) & (x.fav_drift <= 0.40)),
                    ("favori du matin qui dérive de plus de +40 %", x.fav_drift > 0.40),
                    ("un autre cheval chute de plus de 50 %", x.max_chute_autre < -0.5),
                    ("aucun mouvement anormal (fav <= +10 %, aucune chute > 40 %)", (x.fav_drift <= 0.10) & (x.nb_chutes_40 == 0)),
                    ("filtre actuel + aucun mouvement anormal", x.filtre & (x.fav_drift <= 0.10) & (x.nb_chutes_40 == 0))]:
        bloc(x[mm], lab)
    k = x[x.max_chute_autre < -0.5]
    print(f"  -> cheval dont la cote chute de plus de 50 % : gagne {k.chute_gagne.mean():.1%}, rendement si on le joue {roi(k.chute_gagne, k.chute_cote):+.1%} ({len(k)} paris)")
