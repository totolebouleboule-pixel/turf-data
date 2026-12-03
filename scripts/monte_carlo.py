"""Monte Carlo d'une course : modele de temps de course (Henery / Stern).

Chaque cheval a une 'performance' = mu_i + bruit ; le meilleur gagne.
mu_i est ajuste pour que les probabilites de victoire simulees collent aux probabilites donnees.
On en deduit placé, couplé gagnant, couplé placé, trio, avec intervalles.
"""
import numpy as np


def calibrer(p, n=20000, bruit="normal", iters=80, rng=None):
    rng = rng or np.random.default_rng(0)
    p = np.asarray(p, float) / np.sum(p)
    k = len(p)
    mu = 0.4 * np.log(p) if bruit == "normal" else np.log(p)  # point de depart
    pas = 0.25 if bruit == "normal" else 0.8
    eps = rng.standard_normal((n, k)) if bruit == "normal" else rng.gumbel(size=(n, k))
    for _ in range(iters):
        gagnant = np.argmax(mu + eps, axis=1)
        ps = np.bincount(gagnant, minlength=k) / n
        mu += pas * (np.log(p + 1e-4) - np.log(ps + 1e-4))
        mu -= mu.max()
    return mu


def simuler(p, n=50000, bruit="normal", incertitude=0.0, seed=1):
    """p : probabilites de victoire. incertitude : 0 = aucune ; ex. 30 = Dirichlet(30*p) sur chaque tirage."""
    rng = np.random.default_rng(seed)
    p = np.asarray(p, float) / np.sum(p)
    k = len(p)
    mu = calibrer(p, bruit=bruit, rng=rng)
    eps = rng.standard_normal((n, k)) if bruit == "normal" else rng.gumbel(size=(n, k))
    perf = mu + eps
    if incertitude:
        # incertitude sur nos probabilites : on decale mu par tirage
        dp = rng.dirichlet(incertitude * p + 1e-3, size=n)
        perf += np.log(dp + 1e-9) - np.log(p + 1e-9)
    ordre = np.argsort(-perf, axis=1)
    nb_places = 3 if k >= 8 else 2
    res = {
        "gagnant": np.bincount(ordre[:, 0], minlength=k) / n,
        "place": np.array([(ordre[:, :nb_places] == i).any(axis=1).mean() for i in range(k)]),
    }
    a, b = np.minimum(ordre[:, 0], ordre[:, 1]), np.maximum(ordre[:, 0], ordre[:, 1])
    cg = np.zeros((k, k))
    np.add.at(cg, (a, b), 1)
    res["couple_gagnant"] = cg / n
    top3 = np.sort(ordre[:, :3], axis=1)
    cp = np.zeros((k, k))
    for x, y in [(0, 1), (0, 2), (1, 2)]:
        np.add.at(cp, (top3[:, x], top3[:, y]), 1)
    res["couple_place"] = cp / n
    res["ordre"] = ordre
    return res


def top_couples(mat, noms, m=5):
    k = mat.shape[0]
    l = [(mat[i, j], noms[i], noms[j]) for i in range(k) for j in range(i + 1, k)]
    return sorted(l, reverse=True)[:m]


if __name__ == "__main__":
    # exemple : Ojo de Plata, probabilites du modele (n° 1..14)
    noms = list(range(1, 15))
    p = [3.8, 1.5, 4.4, 5.7, 1.0, 36.6, 3.6, 6.2, 13.4, 3.0, 13.6, 1.0, 4.3, 1.6]
    r = simuler(p)
    for n_, g, pl in sorted(zip(noms, r["gagnant"], r["place"]), key=lambda x: -x[1])[:6]:
        print(f"n°{n_}: gagnant {g:.1%}  placé {pl:.1%}")
    print("Couplés gagnants :", [(f"{a}-{b}", f"{v:.1%}") for v, a, b in top_couples(r["couple_gagnant"], noms)])
    print("Couplés placés  :", [(f"{a}-{b}", f"{v:.1%}") for v, a, b in top_couples(r["couple_place"], noms)])
