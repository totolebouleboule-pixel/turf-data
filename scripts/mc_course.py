"""Monte Carlo avec aléas pour une course en direct (03/12/2026).
Probabilités de victoire = équation officielle (scripts/probas_course.py) ; risque d'incident par cheval
(config/aleas.json) ; puis 200 000 courses simulées : gagnant, placé, risque de non-classement,
meilleurs couplés et trios. Signale aussi les changements de driver ou de jockey et l'avis de l'entraîneur.
Usage : python scripts/mc_course.py JJMMAAAA R4 C8
"""
import json, os, sys, urllib.request
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
import aleas as AL
import probas_course as PC


def gj(u):
    return json.load(urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "Mozilla/5.0"}), timeout=30))


def analyse(jour, r, c, n=200000):
    t, ctx, lib = PC.probas(jour, r, c)
    B = f"https://online.turfinfo.api.pmu.fr/rest/client/1/programme/{jour}/R{r}/C{c}"
    crs = gj(B)
    P = {p["numPmu"]: p for p in gj(B + "/participants")["participants"] if p.get("statut") == "PARTANT"}
    app = {p["numPmu"]: (p.get("dernierRapportDirect") or {}).get("rapport") for p in gj(B + "/participants?specialisation=INTERNET")["participants"]}
    t = t[t.num.isin(P)].copy()
    t["p"] = t.p_equation / t.p_equation.sum()
    t["discipline"] = crs.get("discipline", "")
    t["n"] = len(t)
    t["q"] = AL.proba_incident(t)
    s = AL.simuler_aleas(t.p.values, t.q.values, n=n)
    t["place"] = s["place"]; t["non_classe"] = s["non_classe"]
    t["cote_appli"] = t.num.map(app)
    t["changement_driver"] = t.num.map(lambda k: bool(P[k].get("driverChange") or P[k].get("jockeyChange")))
    t["avis_entraineur"] = t.num.map(lambda k: P[k].get("avisEntraineur", ""))
    nums = t.num.values; ordre = s["ordre"]; inc = s["incidents"]
    res = {}
    for m, lab in [(2, "couple"), (3, "trio")]:
        top = np.sort(ordre[:, :m], 1)
        ok = ~inc[np.arange(n)[:, None], ordre[:, :m]].any(1)
        key = top[ok] @ (100 ** np.arange(m))
        u, cnt = np.unique(key, return_counts=True)
        best = np.argsort(-cnt)[:5]
        res[lab] = [("-".join(str(nums[(int(k) // 100 ** j) % 100]) for j in range(m)), cnt[b] / n) for b, k in zip(best, u[best])]
    return t, ctx, lib, res


if __name__ == "__main__":
    jour, r, c = sys.argv[1], int(sys.argv[2].lstrip("R")), int(sys.argv[3].lstrip("C"))
    t, ctx, lib, res = analyse(jour, r, c)
    print(f"R{r}C{c} {lib} — équation « {ctx} » + Monte Carlo avec aléas (200 000 courses simulées)")
    out = t[["num", "nom", "cote_appli", "p", "place", "non_classe"]].rename(columns={"p": "gagnant", "non_classe": "risque_non_classe"})
    print(out.round(3).to_string(index=False))
    for lab, l in res.items():
        print(f"Meilleurs {lab}s (sans ordre) : " + " ; ".join(f"{k} {v:.1%}" for k, v in l))
    for _, x in t.iterrows():
        if x.changement_driver: print(f"⚠️ n°{x.num} {x.nom} : changement de driver ou de jockey annoncé")
        if x.avis_entraineur and x.avis_entraineur != "NEUTRE": print(f"ℹ️ n°{x.num} {x.nom} : avis de l'entraîneur {x.avis_entraineur.lower()}")
