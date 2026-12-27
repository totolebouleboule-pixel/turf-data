# Historique des calibrations

## 03/12/2026 — calibration sur 2 ans

**Données** : `data/historique_2024-12-02_2026-12-01.csv.gz`, 39 614 courses et 440 000 partants. 29 659 courses ont toutes leurs cotes (plat 10 820, trot 16 175, obstacles 2 660). Entraînement jusqu'au 31/05/2026, test du 01/06 au 01/12/2026. Contrôle de fuite : la musique, le nombre de courses et les gains sont bien ceux d'avant la course.

**Marché (test)**

| | Plat | Trot | Obstacles |
|---|---|---|---|
| Favori au départ : gagne | 30,7 % | 35,3 % | 33,9 % |
| Favori au départ : placé | 62,9 % | 62,5 % | 70,3 % |
| Favori au départ : rendement en pari gagnant | −13,4 % | −10,3 % | −10,7 % |
| Exposant du biais favori-outsider | 1,116 | 1,114 | 1,064 |
| λ de Harville (2e place) | 0,91 | 0,80 | ≈ 1 |

- **Rendement par tranche de cote** : négatif partout, sur les deux périodes. Le moins mauvais : cote de 1 à 3 (−7 à −13 %). Au-delà de 35/1 : −42 à −46 %.
- **Mouvement de cote** : comparé à la probabilité du matin, un cheval dont la cote baisse de plus de 40 % gagne 2,2 fois plus souvent, et un cheval dont la cote double gagne 3,6 fois moins souvent. C'est le signal le plus fort trouvé, mais il est déjà intégré dans la cote finale.
- **Critères + cote au départ (Benter)** : aucun gain (logloss plat 1,9277 → 1,9266 ; trot 1,8724 → 1,8732).
- **Critères + cote du matin** : petit gain en plat (premier choix gagnant 27,3 % → 27,8 %), aucun en trot.
- **Critères sans cote** : premier choix gagnant à 22,4 % en plat et 25,1 % en trot (contre 30,7 % et 35,3 % pour la cote). Les plus utiles : taux de victoire du jockey et de l'entraîneur, taux de victoire en carrière, classe (gains par course), placé à la dernière course.
- **Monte Carlo contre Harville pour le placé** (600 courses de test) : plat 0,5067 → 0,5041 ; trot 0,4791 → 0,4660. Monte Carlo est meilleur dans les deux disciplines.
- **Poches rentables** (pays, hippodrome, tranche de cote) : toutes celles qui étaient positives à l'entraînement sont devenues négatives en test (Caen trot 6-10/1 : +10,6 % → −13,6 % ; Fontainebleau plat 10-20/1 : +5,9 % → −16 %).
- **Paris « valeur » du matin, payés à la cote finale** : plat −20 % ; trot avec un seuil de 1,2 : −40 % / −10 % / +13 % sur trois semestres successifs, soit **−3,8 % sur 18 mois**.

**Changements** : exposants, λ et multiplicateurs de mouvement de cote mis à jour ; Monte Carlo utilisé pour le placé dans les deux disciplines ; valeur minimale portée à 1,20 ; Kelly réduit à 10 % ; tables des jockeys et entraîneurs ajoutées.

**Conclusion** : sur deux ans, aucune méthode testée ne bat la commission du PMU de façon stable.

## 03/12/2026 — test de contrôle sur 100 courses de novembre 2026 (tirage au hasard)

Méthode appliquée telle quelle (cote au départ, exposant du biais, Monte Carlo pour le placé, Harville escompté pour le couplé) :

| | Trouvés | Attendus par le modèle |
|---|---|---|
| Gagnant (1er choix) | 28 / 100 | 32,3 |
| Placé (1er choix) | 66 / 100 | 63,1 |
| Meilleur couplé gagnant | 13 / 100 | 15,4 |

- Rang du vrai gagnant dans le classement du modèle : 1er dans 28 courses, 2e dans 16, 3e dans 13, 4e dans 14, au-delà dans 29. Cote médiane des gagnants : 6,2.
- 1 € gagnant sur chaque premier choix : −16,7 € pour 100 € misés.
- Écarts compatibles avec le hasard : l'écart type est d'environ ±4,7 gagnants sur 100 courses. **Aucun réglage modifié.**
- **Démonstration du sur-apprentissage** : un modèle à 119 paramètres réglé sur ces courses trouve 64 % des gagnants sur elles, mais seulement 16 % sur 1 000 autres courses de novembre, contre 32 % pour la méthode actuelle. Ne jamais régler la méthode pour « coller » à un petit échantillon de courses connues.

## 03/12/2026 — essai de réglage « 100 % juste » et comparaison sur 100 autres courses

Échantillon A : les 100 courses du test de contrôle. Échantillon B : 100 autres courses de novembre 2026, tirées au hasard. Deux modèles ont été réglés pour mémoriser A : des arbres de décision profonds et une mémorisation par plus proche voisin.

| Méthode | Gagnants A | Gagnants B | Placés B | Couplés B | 1 € gagnant sur B |
|---|---|---|---|---|---|
| Méthode actuelle (cote corrigée) | 28 | **24** | **58** | **14** | −33,0 € |
| Arbres réglés sur A | 100 | 11 | 39 | 4 | −56,6 € |
| Mémorisation réglée sur A | 100 | 17 | 47 | 11 | −30,2 € |

Les modèles réglés sur A trouvent 100 % des gagnants de A, mais font moins bien que la méthode actuelle sur B (11 et 17 gagnants contre 24 ; logloss 5,3 et 5,9 contre 2,1). L'écart de gain de la mémorisation sur B (−30,2 € contre −33,0 €) vient du hasard : elle a trouvé moins de gagnants, mais un outsider bien payé. Conclusion : sur-apprentissage confirmé, méthode actuelle conservée.

## 03/12/2026 — grand test : 2 ans d'apprentissage, test sur la dernière semaine, 12 semaines et 12 mois

Apprentissage : 22 950 courses (02/12/2024 → 24/11/2026). Test : 256 courses (25/11 → 01/12/2026), jamais vues.

| Méthode | Gagnants (apprentissage) | Gagnants (dernière semaine) | Placés (dernière semaine) |
|---|---|---|---|
| Cote au départ corrigée (méthode actuelle) | 34,6 % | 27,3 % | 56,2 % |
| Cote du matin corrigée | 31,3 % | 27,3 % | 56,6 % |
| Arbres régularisés (cote au départ + critères) | 39,8 % | **27,7 %** | 53,1 % |
| Arbres très complexes (visent 100 %) | **100 %** | 25,0 % | 47,7 % |
| Mémorisation (1 voisin) | **100 %** | 24,2 % | 47,7 % |

**12 semaines glissantes** (ré-entraînement chaque semaine) :
- Modèle du matin (arbres régularisés) : 30,0 % de gagnants contre 29,4 % pour la cote du matin ; logloss 1,993 contre 2,021 ; il fait mieux que la cote du matin **11 semaines sur 12**. C'est un gain réel mais modeste.
- Modèle au départ : 33,3 % contre 33,3 % ; logloss 1,897 contre 1,905 (10 semaines sur 12).

**12 mois glissants** (ré-entraînement chaque mois), paris « valeur » au départ : seuil 1,2 et cote ≤ 20 : 527 paris, −17,4 % ; seuil 1,2 et cote ≤ 10 : 175 paris, +7,1 % (+1,4 % sans le meilleur gain, 6 mois positifs sur 13 ; erreur statistique d'environ ±19 %, donc non significatif) ; trot seul : +3,7 % sur 234 paris (non significatif). Le +47 % observé sur 12 semaines était de la chance.

**Schémas directeurs (importance, modèle du matin)** : cote du matin, de très loin ; puis rang de la cote du matin, classe (gains par course), âge relatif, taux du jockey, poids, taux de places en carrière, régularité, taux de l'entraîneur, nombre de partants, corde.

**Conclusion** : plus de données ne rapproche pas de 100 % sur les courses futures ; le plafond se situe autour de 30 à 35 % de gagnants pour le premier choix. Les données servent à affiner légèrement les probabilités (modèle du matin), pas à prédire avec certitude. Piste à suivre dans le journal : trot, valeur ≥ 1,2, cote au départ ≤ 10.

## 03/12/2026 — vérification sur 6 mois de la piste « trot, valeur ≥ 1,2, cote au départ ≤ 10 »

| Période | Paris | Gagnés | Rendement | Fourchette à 90 % | Probabilité que le vrai rendement soit positif |
|---|---|---|---|---|---|
| Juin → déc. 2026 | 32 | 5 | −6,6 % | −70 % à +71 % | 42 % |
| Déc. 2025 → mai 2026 | 56 | 8 | +15,5 % (−2,3 % sans le meilleur gain) | −44 % à +81 % | 64 % |

Environ 5 paris par mois : beaucoup trop peu pour conclure. Piste maintenue en observation, à suivre « sur le papier » dans le journal, sans argent réel, jusqu'à au moins 200 paris.

## 03/12/2026 — recherche de modèle (18 variantes) avec l'historique de chaque cheval

Nouvelles variables : cote et place aux deux courses précédentes, jours de repos, changement de distance, de jockey ou d'hippodrome, tendance du cheval à faire mieux que sa cote, réussite du duo jockey-entraîneur, mouvement de cote à la course précédente. Choix du modèle sur 3 semaines de validation (04/11 → 24/11), jugement sur la dernière semaine (256 courses).

- Meilleur choisi en validation : régression logistique (cote au départ + critères), 28,1 % de gagnants sur la dernière semaine, contre 27,3 % pour la cote seule.
- Meilleur score sur la dernière semaine : la même avec l'historique du cheval, 28,5 %. Meilleur au matin : régression logistique, 28,1 %, rendement −5 %.
- Arbres très complexes : 100 % sur l'apprentissage, 22 à 27 % sur la dernière semaine.
- Les variables d'historique du cheval n'apportent rien de mesurable : le marché les intègre déjà.
- Écart type sur 256 courses : environ ±2,8 points. Tous les modèles raisonnables se valent, entre 27 et 28,5 %.

## 03/12/2026 — moyenne de tous les modèles, et courses où tous les modèles échouent

**Moyenne des modèles** (dernière semaine / 3 semaines de validation) :
- Cote au départ seule : 27,3 % / 33,1 % de gagnants ; logloss 2,017 / 1,930.
- Moyenne de tous les modèles : 27,0 % / 30,2 %.
- Moyenne des modèles raisonnables : 30,1 % / 31,2 % ; logloss 2,039 / 1,939.

Elle fait mieux sur une semaine, moins bien sur les trois précédentes, et sa logloss est toujours moins bonne que celle de la cote : non retenue.

**Taux de gagnants par modèle (dernière semaine)** : de 21,9 % (arbres très complexes, matin) à 28,5 % (régression logistique avec l'historique du cheval) ; cote seule 27,3 %.

**Courses où aucun modèle n'a trouvé le gagnant** : 132 sur 256 (52 %). Points communs : peu marqués. Le trot monté y est surreprésenté (13,6 % contre 4,8 %, sur une seule semaine), avec des chevaux un peu plus âgés. Le favori n'y était pas plus faible.

**Règle d'exclusion apprise sur décembre 2025 → mai 2026, testée sur juin → décembre 2026 (6 190 courses)** : le meilleur indicateur est la probabilité du favori au matin. En écartant les courses imprévisibles, le premier choix gagne plus souvent (33,7 % → 46,6 % quand on garde le quart le plus prévisible), mais le rendement ne change pas (environ −12,5 %), car les cotes y sont plus basses. Règle simple retenue pour le rapport (`filtre_courses`) : favori du matin à 35 % ou plus, 12 partants ou moins, hors handicap → 27 % des courses gardées, 44,8 % de gagnants, rendement −13,7 %.

## 03/12/2026 — mouvements de cotes anormaux (filtre renforcé)

Mesuré sur deux périodes séparées (A : déc. 2024 → mai 2026, 17 016 courses ; B : juin → déc. 2026, 6 190 courses) :

| | Favori du matin gagne (A / B) | Rendement du favori au départ (A / B) |
|---|---|---|
| Toutes les courses | 31,4 % / 30,8 % | −9,5 % / −12,1 % |
| Filtre (favori ≥ 35 %, 12 partants ou moins) | 46,1 % / 43,8 % | −10,1 % / −11,8 % |
| Favori du matin dont la cote monte de plus de 40 % | **21,1 % / 20,8 %** | −9,2 % / −17,0 % |
| **Filtre + aucun mouvement anormal** | **53,3 % / 53,1 %** | **−9,3 % / −7,6 %** |

Un cheval dont la cote chute de plus de 50 % (argent tardif) gagne 18,8 % / 19,7 % des courses et rapporte −4,9 % / −0,4 % : proche de l'équilibre, sans être rentable. Le contrôle avant le départ est ajouté au filtre. Ces mouvements ne prouvent aucune tricherie : ils ont souvent des causes légitimes (non-partant, changement de jockey, piste, information d'écurie).

## 03/12/2026 — affinage du filtre (2 193 variantes) et opportunités hors filtre

- Les meilleures variantes sur la période A (déc. 2024 → mai 2026, trot attelé, favori ≥ 30 %…) donnaient environ −1 % ; sur la période B (juin → déc. 2026), elles tombent à environ −10 % : sur-apprentissage.
- Le filtre de base reste le plus stable : 52,9 % puis 53,1 % de gagnants, rendement −9,8 % puis −8,0 %.
- Ajout d'un niveau « très sûr » (favori du matin ≥ 50 %, 12 partants ou moins, hors handicap, favori qui ne dérive pas de plus de 10 %) : 68,0 % puis 62,6 % de gagnants, rendement −2,9 % puis −8,7 %.
- Opportunités hors filtre (argent tardif) : cote qui chute de plus de 50 % avec une cote finale ≤ 10 : 21 % de gagnants, rendement −8,3 % puis −0,2 % ; aucune variante positive sur les deux périodes. Règle « hors filtre » ajoutée avec de strictes conditions et une mise réduite de moitié.

## 03/12/2026 (soir) — analyse des probabilités passées, schémas et recalibration

Script : `scripts/recalibration_schemas.py` (sorties dans `journal/tests/` : `schemas_probabilites_2026-12-03.csv`, `recalibration_2026-12-03.csv`, `recalibration_glissant_2026-12-03.csv`, `recalibration_coefficients_2026-12-03.csv`). Base : 25 571 courses complètes (cotes du matin et au départ pour tous les partants, arrivée connue), 289 636 partants, 02/12/2024 → 01/12/2026. Apprentissage avant le 01/06/2026, test sur les 6 derniers mois, puis vérification glissante sur toute la base (ré-entraînement chaque mois, 22 638 courses, mars 2025 → décembre 2026).

**Schéma 1 — réel contre prévu par tranche de probabilité (cote au départ corrigée)** : le modèle est bien calibré partout (rapport réel / prévu entre 0,94 et 1,07). Seule récurrence stable : les chevaux à moins de 2 % gagnent 12 à 14 % moins que prévu (cotes au-delà de 50/1, déjà exclues par `cote_max` = 20). Les favoris à 60 % et plus : 1,07 à l'apprentissage, 0,98 en test, donc du bruit.

**Schéma 2 — par discipline, pays, handicap** : aucun écart stable. En handicap, la tranche 5-15 % gagne un peu plus que prévu (1,13) et la tranche 15-30 % un peu moins (0,90), sur peu de courses.

**Schéma 3 — mouvement de cote (hypothèse de l'utilisateur : jouer les fortes baisses)** : un cheval dont la cote baisse de plus de 40 % gagne 1,9 à 3,4 fois plus que ne l'annonçait sa cote du matin, et même légèrement plus que sa cote finale (rapport 1,02 à 1,10). La baisse n'est donc pas tout à fait intégrée dans la cote, mais l'avantage (environ 5 à 10 %) reste inférieur au prélèvement du PMU : rendement −6 % à −19 % selon la cote finale, −47 % au-delà de 20/1. Intuition confirmée dans le sens, pas rentable.

**Schéma 4 — courses précédentes** : la sur-performance passée d'un cheval par rapport au modèle ne prédit rien (rapport 0,96 à 1,03 sans ordre). Pour le jockey, léger effet (0,98 → 1,03 du quintile le plus bas au plus haut), trop faible pour être joué.

**Modèle recalibré** (logit conditionnel : cote au départ et du matin par discipline, pays, handicap, taille du champ, mouvement de cote, sur-performance passée du cheval et du jockey) :

| | Gagnants 1er choix | Logloss | Erreur de calibration |
|---|---|---|---|
| Test 6 mois, méthode actuelle | 33,9 % | 1,8630 | 0,0034 |
| Test 6 mois, recalibré | 34,1 % | 1,8630 | 0,0030 |
| Glissant sur toute la base, méthode actuelle | 34,2 % | **1,8787** | 0,0024 |
| Glissant sur toute la base, recalibré | 34,2 % | 1,8790 | 0,0019 |

Le recalibré ne fait mieux que 10 mois sur 22 : **aucune amélioration fiable, aucun paramètre modifié** dans `config/reglages.json`. Le modèle « matin × mouvement » du contrôle (33,5 % en test) reste un peu en dessous de la cote au départ (33,9 %), ce qui est attendu.

**Correction** : `scripts/features.py` ne lisait pas la musique écrite en majuscules dans la base (variables de forme vides) ; corrigé. Les conclusions ci-dessus n'utilisent pas ces variables.

## 03/12/2026 (soir) — recherche de la meilleure équation (`scripts/modele_optimal.py`)

Logit conditionnel par course, P(i) = exp(U_i) / Σ exp(U_j). 26 critères sensés proposés (marché, courbure, interactions pays / handicap / grand champ, mouvement de cote, forme, régularité, carrière, classe, jockey et entraîneur calculés sans fuite, âge, repos, corde, poids…). Sélection pas à pas : un critère n'est gardé que s'il améliore la logloss de validation (mars → mai 2026) d'au moins 0,0005. Test : juin → décembre 2026 ; puis glissant mois par mois sur 22 mois (22 638 courses).

| | 1er choix gagnant (test) | Logloss (test) | Glissant 22 mois |
|---|---|---|---|
| Départ, méthode actuelle | 33,9 % | 1,8630 | 34,2 % ; 1,8787 |
| **Départ, équation à 3 critères** (cote au départ, régularité, mouvement de cote) | **34,2 %** | **1,8603** | **34,4 % ; 1,8763 ; mieux 19 mois sur 22** |
| Départ, + 40 % d'arbres régularisés | 34,3 % | 1,8598 | — |
| Matin, méthode actuelle | 30,8 % | 1,9777 | 31,0 % ; 1,9894 |
| **Matin, équation à 5 critères** (cote du matin, courbure, jockey, classe, âge) | **31,2 %** | **1,9607** | **31,0 % ; 1,9754 ; mieux 22 mois sur 22** |

- Lecture : le marché surestime un peu les chevaux très réguliers ; une forte baisse de cote garde un petit bonus, une cote qui s'envole un malus supplémentaire ; le matin, le jockey, la classe et la jeunesse ajoutent de l'information à la cote.
- Hasard : le bagging n'apporte rien de mesurable ; le mélange avec des arbres apporte +0,1 point, gardé seulement comme piste. Le Monte Carlo reste l'outil pour les paris combinés.
- Paris valeur : toujours pas rentables. Avec l'équation du matin, ils perdent davantage (−19 % contre −4 % en test) : l'équation sert à classer et à fournir les probabilités, pas à chercher la valeur.

**Changement** : section `modele_optimal` ajoutée à `config/reglages.json` (coefficients des deux équations) et script `scripts/probas_course.py` pour une course en direct. Filtre, contrôle avant départ et valeur inchangés.

## 03/12/2026 (nuit) — exploration de toutes les pistes mathématiques (« triche contrôlée »)

Scripts : `scripts/exploration_pistes.py` (172 hypothèses, résultats dans `journal/tests/exploration_pistes_tests_2026-12-03.csv`), `scripts/exploration_integration.py`, `scripts/exploration_hypothese_nulle.py`. Recherche libre sur A (déc. 2024 → mai 2026, 18 mois, résultats connus), jugement sur B (juin → déc. 2026). Correction de Bonferroni : |z| ≥ 3,62 sur A, puis confirmation sur B.

| Piste | Tests | Significatifs sur A | Confirmés sur B |
|---|---|---|---|
| Numérologie (numéro, pair, premier, Fibonacci, numéro = course / jour / mois) | 23 | 0 | 0 |
| Séries (favori après 1, 2, 3 défaites ou victoires) | 6 | 0 | 0 |
| Calendrier (jour, mois, numéro de course) | 28 | 0 | 0 |
| Chaînes de Markov (dernière et deux dernières courses) | 66 | 0 | 0 |
| Entropie, information matin → départ (Kullback-Leibler), écart des 2 premiers | 25 | 0 | 0 |
| Graphe des confrontations (Elo) | 8 | 0 | 0 |
| Profils de courses (k-moyennes) | 16 | 0 | 0 |

- **Numéros** : contre le hasard pur, le n°1 gagne 22 % de plus en plat (numérotation par le poids, donc par la valeur) et 26 % de moins en trot ; contre le marché, aucun écart. Le public connaît déjà cette logique.
- **Loi de Benford** : les cotes la suivent (30 % commencent par 1) ; description, aucune prédiction.
- **Fourier, autocorrélation, Hurst** : aucun cycle (cycle le plus fort 5,2 jours sur A, p = 0,72 ; 3,5 jours sur B, p = 0,06, non répété), exposant de Hurst égal à celui d'une série mélangée : aucune mémoire. Une série de défaites des favoris n'annonce rien (erreur du joueur).
- **Biais du public (pistes en observation, sous le seuil corrigé)** : il surréagit au passé récent visible. En plat, un cheval placé 2e-3e deux fois de suite gagne 10 % puis 21 % de moins que sa cote ; en trot, un cheval disqualifié à sa dernière course gagne 10 % puis 23 % de plus. Cohérent avec le coefficient négatif de la régularité. Ajoutés à l'équation : +0,0010 nat seulement, et sur un test contaminé (pistes repérées en regardant B).
- **Recherche massive de règles** (20 000 règles tirées au hasard, 9 855 distinctes) : meilleure règle +64 % sur A → −63 % sur B ; top 1 % : +13,8 % → −26,5 %. 25 règles positives sur A et sur B, alors qu'un monde **sans aucun avantage** (gagnants simulés selon les cotes) en produit 40 en moyenne (22 à 62) : aucune règle réelle. Hippodrome × tranche de cote : 15 meilleures poches +6,8 % → −25,9 %.
- **Courses étrangères** : la variation de la cote dans le pot du PMU ne crée pas de valeur en moyenne (rendement −7 % à −58 %). L'écart avec le marché local reste à tester avec `journal/cotes_sources.csv`.
- **Théorie de l'information (Kelly, 1956)** : le taux de croissance d'un parieur vaut au mieux log R + avantage d'information. Avec R = 0,845 (taux de retour médian), il faut un avantage d'au moins **0,168 nat par course**. Le marché contient 0,507 nat d'information par course (hasard 2,367 → marché 1,860). Meilleure équation : +0,0024 nat, soit environ 1,4 % du seuil, 2 % avec les pistes en observation.
- **Simulations de bankroll** (1 pari par jour) : en bénéfice après 30 jours 26 % (très sûr), 29 % (filtre + contrôle), 44 % (argent tardif) ; après un an 0,8 %, 4,9 %, 35 % (forte variance, médiane −17,6 unités). Martingale sur le filtre + contrôle, bankroll 100 : ruine 94,6 % en un an.

**Changement** : aucun paramètre modifié. Pistes à re-tester **uniquement sur des courses postérieures au 01/12/2026** : surréaction au passé (trot dernière course D, plat deux places 2e-3e), écart entre pot PMU et marché local sur les courses étrangères, écart entre pot national et pot internet.

## 03/12/2026 (nuit) — modèle composite expérimental (« ce qui fonctionne dans chaque piste »)

Scripts : `scripts/composite.py` (bibliothèque commune), `scripts/modele_composite.py` (apprentissage), `scripts/probas_composite.py` (course en direct), `scripts/evaluer_composite.py` (jugement sur les courses futures). Paramètres : `config/modele_composite.json`, classements Elo : `config/composite_elo.csv.gz`. Base : équation du départ (cote, régularité, mouvement de cote) + indicateurs des pistes avec |z| ≥ 2.

| | Gagnants 1er choix (B) | Rendement du 1er choix (B) | Logloss (B) | Paris valeur (B) |
|---|---|---|---|---|
| Marché | 33,9 % | −12,0 % | 1,8630 | 0 |
| Équation du départ | 34,2 % | −10,2 % | 1,8603 | 4 (+22 %) |
| **Composite honnête** (16 pistes choisies sur A) | 34,2 % | −10,0 % | **1,8603** | 34 (+27 %, ±50 % d'erreur) |
| Composite triche (32 pistes choisies et apprises sur tout) | 34,1 % | −10,4 % | 1,8565 (flatteur : B déjà vu) | 23 (+86 %, idem) |

- Version honnête : égale à l'équation (même logloss, 5 mois sur 7 très légèrement meilleurs, écarts ≤ 0,0014). Non adoptée : le test ne s'améliore pas.
- Version triche : son avantage apparent sur B vient de ce qu'elle a vu B. Pistes au poids le plus fort : PLAT dernière course arrêté-tombé (+0,27), OBSTACLE dernière non classé (+0,26), TROT D puis D ou M (+0,10 à +0,11), cheval dont la cote baisse le plus (+0,08 à +0,09) ; outsiders des courses à favori net (−0,14), PLAT deux places 2e-3e (−0,11), n°13 (−0,10), favori de la course n°7 (−0,08).
- **Changement** : aucun dans `config/reglages.json`. Modèle composite disponible à titre expérimental, jugé chaque dimanche sur les courses futures (au moins 2 000 avant toute adoption). Le jugement suppose que la routine du matin alimente `data/quotidien/` (dossier encore absent au 03/12/2026).

## 03/12/2026 (nuit) — Monte Carlo avec aléas humains

Scripts : `scripts/aleas.py` (modèle et simulation), `scripts/test_mc_aleas.py` (test), `scripts/mc_course.py` (course en direct) ; modèle : `config/aleas.json`.

- **Aléas mesurés** (cheval partant non classé : disqualifié, tombé, arrêté) : trot attelé 22,4 %, trot monté 28,3 %, haies 19,1 %, steeple 17,5 %, cross 18 %, plat 0,5 % (courses françaises).
- **Risque par cheval** (régression logistique apprise sur A) : + par disqualification et par arrêt ou chute dans les 5 dernières courses (au trot attelé, chaque D compte double), + cheval inédit ou peu expérimenté, + grand nombre de partants ; au trot attelé, le risque ne dépend presque pas de la cote. Test sur B : logloss 0,3284 (taux moyen par discipline) → 0,3165, bien calibré (30 % prévus → 30 % réels environ).
- **Monte Carlo avec aléas** (incidents tirés d'abord, puis course ; probabilités de victoire inchangées) contre Monte Carlo simple, sur les 4 015 courses de trot et d'obstacles de B :

| | Placé | Couplé | Trio |
|---|---|---|---|
| Trot (3 458 courses) | 0,4684 → **0,4661** (± 0,0008) | 3,1795 → 3,1772 (± 0,0042) | 4,2909 → **4,2664** (± 0,0089) |
| Obstacles (557 courses) | 0,5203 → 0,5200 | 2,9181 → 2,9180 | 3,6478 → 3,6412 (± 0,0088) |

  Au trot, le placé et le trio sont nettement mieux prévus (trio : probabilité du vrai trio en moyenne 2,5 % plus élevée). Sans effet en obstacles et en plat. Ajouter en plus une incertitude sur nos probabilités (Dirichlet 100) n'apporte rien et dégrade le couplé (échantillon de 700 courses) : non retenu.
- **Non modélisé** : changement de driver ou de jockey, avis de l'entraîneur, ferrure (absents de l'historique) ; signalés en direct et désormais enregistrés par `scripts/telecharger_historique_pmu.py` (colonnes driver_change, avis_entraineur, deferre, oeilleres, incident) pour être calibrés quand il y aura assez de courses. Aucune donnée ne permet de mesurer une course truquée : le contrôle des mouvements de cotes anormaux reste la protection.

**Changement** : Monte Carlo avec aléas adopté pour le placé, le couplé, le trio et le multi (`config/reglages.json`, section `monte_carlo_aleas`). Probabilités de victoire inchangées.

## 03/12/2026 (nuit) — du modèle complexe « 100 % » à un modèle cohérent, test sur 6 mois masqués

Script : `scripts/simplification_modele_complexe.py` (résultats : `journal/tests/simplification_test_final_2026-12-03.csv`, logique extraite : `journal/tests/simplification_logique_2026-12-03.json`). Apprentissage déc. 2024 → fév. 2026 (A1), choix des simplifications sur mars → mai 2026 (A2), résultats de juin → déc. 2026 (B) masqués jusqu'au test final.

**Chemin de simplification (départ)** : arbres très complexes 100 % sur A1 → 32,6 % sur A2 (logloss 3,49) ; puis 96 % → 33,3 % ; 42 % → 34,8 % ; 36 % → 34,9 % ; le plus simple (7 feuilles) 35,1 % → **35,2 %** (logloss 1,8509). Plus le modèle « apprend par cœur », moins il prévoit.

**Logique extraite** (importance sur A2) :
- au départ : la cote au départ écrase tout ; puis la cote relative au lot, la régularité (sens négatif : le public surestime les chevaux réguliers), le mouvement de cote (une cote qui monte = moins de chances, même au-delà de la cote finale), la cote du matin, la classe (gains par course), la corde, la forme ;
- le matin : la cote du matin, son rang, la classe, l'âge (plus jeune = mieux), le jockey, l'entraîneur, la forme, la dernière victoire.

**Test final sur B (6 754 courses, résultats masqués jusqu'ici)**

| Contexte | Modèle | Gagnants 1er choix | Logloss | Mois meilleurs que l'actuel |
|---|---|---|---|---|
| Départ | Modèle complexe 100 % (100 % sur ses propres courses) | 31,5 % | 3,1957 | — |
| Départ | Marché | 33,9 % | 1,8630 | — |
| Départ | Équation actuelle (v1, 3 critères) | 34,2 % | 1,8603 | — |
| Départ | Arbres simplifiés (43 critères) | 34,1 % | 1,8604 | 5 / 7 |
| Départ | **Nouvelle équation (cote + 6 critères à morceaux)** | **34,2 %** | **1,8593** | **6 / 7** |
| Matin | Équation actuelle (5 critères) | 31,2 % | 1,9607 | — |
| Matin | **Arbres simplifiés (38 critères)** | 31,1 % | **1,9505** | **6 / 7** |
| Matin | Nouvelle équation (cote + 4 critères) | 31,0 % | 1,9600 | 4 / 7 |

**Changements** : au départ, la nouvelle équation remplace la v1 pour les probabilités (`modele_optimal.depart_v2`, `scripts/equation_depart_v2.py`, utilisée par `scripts/probas_course.py` et donc par le Monte Carlo avec aléas) : test amélioré (logloss −0,0010, calibration 0,0019 contre 0,0026, 6 mois sur 7). Le matin, les arbres simplifiés prévoient nettement mieux les probabilités (−0,010) mais pas plus de gagnants : non branchés pour l'instant (choix laissé à l'utilisateur). Rendement toujours négatif pour tous les modèles (1er choix : −10 % au départ).

## 03/12/2026 (nuit) — notre propre cote, sans aucune cote du marché

Script : `scripts/modele_sans_cote.py` (résultats : `journal/tests/modele_sans_cote_2026-12-03.csv`). Modèle « fondamental » appris sur toutes les courses de déc. 2024 → fév. 2026 (39 335 courses avec arrivée au total), choisi sur mars → mai 2026, testé sur juin → déc. 2026 (6 754 courses avec cotes, résultats masqués). Critères : jockey, classe (gains par course), entraîneur, Elo des confrontations, forme, âge, repos, corde, régularité, carrière, expérience, poids, disqualifications récentes. Notre cote = 1 / probabilité.

| Modèle (test sur B) | Gagnants 1er choix | Logloss | Paris quand la cote PMU dépasse la nôtre (valeur ≥ 1,2 / 1,5 / 2) |
|---|---|---|---|
| Marché au départ | 33,9 % | 1,8630 | — |
| Équation officielle (v2) | 34,2 % | 1,8593 | 38 paris, −7 % |
| Marché du matin | 30,8 % | 1,9777 | — |
| **Notre cote (arbres)** | **25,3 %** | 2,0843 | −20 % / −21 % / −19 % (9 246 / 4 733 / 1 580 paris) |
| Notre cote (équation, 18 critères) | 25,2 % | 2,1087 | −23 % / −25 % / −31 % |
| Notre cote + marché au départ (Benter) | 34,1 % | 1,8629 | poids de notre cote −0,11 : n'ajoute rien |
| Notre cote + marché du matin (Benter) | 30,9 % | 1,9632 | poids de notre cote +0,27 : ajoute un peu d'information au marché du matin |

Conclusion : sans les cotes, on perd près de 9 points de gagnants ; jouer quand la cote du PMU est plus haute que la nôtre perd 19 à 31 %. La cote du PMU (pari mutuel : répartition de l'argent des parieurs, pas de bookmaker) contient plus d'information que nos critères. Nos critères n'aident qu'à compléter la cote du matin, ce que fait déjà l'équation du matin. **Aucun changement.**

## 06/12/2026 — recalibration du dimanche

Script : `scripts/recalibration_hebdo.py` (nouveau, à relancer chaque dimanche ; résultats : `journal/tests/recalibration_hebdo_2026-12-06.json`). Données : base + `data/quotidien/2026-12.csv` (journée du 02/12 manquante, téléchargée et ajoutée ce jour), 459 924 lignes, 39 567 courses avec arrivée du 02/12/2024 au 05/12/2026 (trot 18 696, plat 17 999, obstacles 2 872). Apprentissage avant le 05/06/2026, test du 05/06 au 05/12/2026 (10 551 courses, dont 6 772 avec toutes les cotes).

| Paramètre | Actuel → ré-appris | Test (logloss, plus petit = mieux) | Décision |
|---|---|---|---|
| Exposant biais favori-outsider | PLAT 1,116 → 1,124 ; TROT 1,114 → 1,132 ; OBST. 1,064 → 1,093 | légèrement moins bon dans les 3 disciplines | inchangé |
| λ de Harville (2e) | PLAT 0,91 → **0,82** ; TROT 0,80 → **0,73** ; OBST. 1,0 → 0,81 | PLAT 1,9293 → 1,9256 (6 mois sur 6) ; TROT 2,0082 → 2,0053 (5 sur 6, 1 égal) ; OBST. 1,7890 → 1,7850 (± 0,006, non significatif) | **PLAT et TROT modifiés**, obstacles inchangé |
| Multiplicateurs de mouvement de cote | baisse > 40 % 2,16 → 2,49 … hausse > 100 % 0,27 → 0,29 | 1,8743 → 1,8739 (± 0,0004, 4 mois sur 7) ; la cote au départ fait mieux (1,8638) | inchangé |
| Équation du départ v2 | coefficients quasi identiques (écart max 0,0001) | 1,8599 = 1,8599 (marché 1,8672) ; 1er choix 34,2 % (marché 33,9 %) | inchangée |
| Équation du matin | écart max 0,007 | 1,9619 = 1,9618 (marché du matin 1,9797) | inchangée |
| Monte Carlo contre Harville (placé, test) | — | PLAT 0,5060 → 0,5032 ; TROT 0,4959 → 0,4833 | Monte Carlo confirmé |

- **Critères hors cote** (classe, forme, régularité, âge, jockey, entraîneur, + poids et corde en plat) : seuls, 1er choix gagnant 22 % (plat) et 26 % (trot). Combinés à la Benter : utiles avec la cote du matin (plat 2,0406 → 2,0272, trot 1,9414 → 1,9340, obstacles 1,9167 → 1,9046), inutiles avec la cote au départ (poids des critères −0,10 à −0,01, logloss inchangée). Conforme à l'équation du matin déjà en place.
- **Rendement réel d'un pari gagnant (test, cote au départ)** : −24,2 % sur 91 182 partants ; par tranche de cote de −11 % (cote 2 à 3) à −45 % (cote > 40) ; plat −22 %, trot −26 %, obstacles −21 %. 7 hippodromes sur 91 (≥ 200 partants) positifs au test, tous négatifs à l'apprentissage sauf Varig Orkla (Norvège, +21 % puis +24 %, 162 puis 200 partants seulement) : rien de confirmé, ce nombre de poches positives est celui attendu par le hasard.
- **Composite expérimental** (`scripts/evaluer_composite.py`, 152 courses du 02 au 05/12) : logloss marché 1,9571, équation officielle 1,9533, composite honnête 1,9578, triche 1,9561. Loin des 2 000 courses requises.
- **Pistes à re-tester** (courses après le 01/12/2026) et **cote de consensus** (relevés depuis le 03/12) : trop peu de données (4 jours, moins de 4 semaines de relevés) ; reporté.
- Tables `config/jockeys_12mois.csv` (1 893 lignes) et `config/entraineurs_12mois.csv` (2 060 lignes) recalculées sur le 06/12/2025 → 05/12/2026.
- **Journal des paris** (03 → 06/12) : 12 propositions, 2 jouées (couplé 2-8 du 03/12 perdu, mise non notée ; simple 1 du 04/12 perdu, −0,5 u). Le contrôle avant départ a écarté les 8 autres (et l'opportunité du 06/12). Simples gagnants proposés : 2 gagnants sur 6 (06/12 d'après l'arrivée officielle, non encore noté au journal) pour 3,0 attendus par le modèle : écart dans le hasard.

**Changement** : `couple.lambda_harville` PLAT 0,82 et TROT 0,73 (version 2026-12-06-recalibration). Rien d'autre : aucun critère ni aucune poche ne bat le marché sur la période de test.

## 13/12/2026 — recalibration du dimanche

Script : `scripts/recalibration_hebdo.py --ecrire-tables` (résultats : `journal/tests/recalibration_hebdo_2026-12-13.json`). Données : base + `data/quotidien/2026-12.csv` (02 → 12/12), 464 830 lignes (aucun doublon), 39 982 courses avec arrivée du 02/12/2024 au 12/12/2026 (trot 18 878, plat 18 171, obstacles 2 933). Apprentissage avant le 12/06/2026, test du 12/06 au 12/12/2026 (10 532 courses, dont 6 779 avec toutes les cotes).

| Paramètre | Actuel → ré-appris | Test (logloss) | Décision |
|---|---|---|---|
| Exposant biais favori-outsider | PLAT 1,116 → 1,124 ; TROT 1,114 → 1,133 ; OBST. 1,064 → 1,093 | 1,92695 → 1,92708 ; 1,82434 → 1,82443 ; 1,81422 → 1,81427 (moins bon) | inchangé |
| λ de Harville (2e) | PLAT 0,82 → 0,819 ; TROT 0,73 → 0,733 ; OBST. 1,0 → 0,806 | PLAT et TROT identiques ; OBST. 1,7864 → 1,7825 (604 courses, non significatif, 2e semaine de suite sur un test presque identique) | inchangé |
| Mouvement de cote | baisse > 40 % 2,16 → 2,49 … | 1,8746 → 1,8739 (gain minime) ; la cote au départ fait mieux (1,8645) | inchangé |
| Équation du départ v2 | écart max 0,0001 | 1,8601 = 1,8601 (marché 1,8679) ; 1er choix 34,2 % (marché 33,9 %) | inchangée |
| Équation du matin | écart max 0,007 | 1,9638 → 1,9637 (marché du matin 1,9811) | inchangée |
| Placé : Monte Carlo contre Harville (échantillon de 2 475 courses du test, 4 000 tirages) | — | PLAT 0,5112 → 0,5077 ; TROT 0,4872 → 0,4772 | Monte Carlo confirmé |

- **Critères hors cote** (classe, forme, régularité, âge, jockey, entraîneur, + poids et corde en plat) : seuls, 1er choix gagnant 22 % (plat), 26 % (trot), 28 % (obstacles). Benter avec la cote du matin : plat 2,0440 → 2,0307, trot 1,9438 → 1,9369, obstacles 1,9130 → 1,9006 (déjà dans l'équation du matin) ; avec la cote au départ : poids des critères −0,10 à 0, aucun gain.
- **Rendement réel d'un pari gagnant (test, cote au départ)** : −24,2 % sur 91 073 partants ; de −11 % (cote 2 à 3) à −45 % (cote > 40) ; plat −22 %, trot −26 %, obstacles −23 %. 6 hippodromes positifs au test (Agen, Châtelaillon, Maure-de-Bretagne, Meslay-du-Maine, Rambouillet, Varig Orkla), tous négatifs à l'apprentissage sauf Varig Orkla (162 puis 200 partants) : rien de confirmé.
- **Composite expérimental** (403 courses du 02 au 12/12) : logloss marché 1,9212, équation officielle 1,9182, composite honnête 1,9192, triche 1,9221. Pas adopté (loin des 2 000 courses).
- **Pistes à re-tester** et **cote de consensus** : 403 courses postérieures au 01/12 et 10 jours de relevés seulement : reporté.
- **Contrôle avant départ** : en direct, 4 courses gardées sur 28 contrôlées (14 %), contre 27 % des courses filtrées sur la période de test (cote de référence → cote au départ ; favori gagnant 51 % si gardée, 38 % sinon ; rendement −6 % contre −16 %). Les refus en direct viennent surtout d'outsiders dont la cote chute de 60 à 90 % entre le relevé tôt le matin et le contrôle : la cote relevée tôt n'est peut-être pas la même que la cote de référence des données historiques. À surveiller.
- Tables `config/jockeys_12mois.csv` (1 908 lignes) et `config/entraineurs_12mois.csv` (2 068 lignes) recalculées sur le 12/12/2025 → 12/12/2026.
- **Journal des paris** (03 → 12/12, hors 13/12 en attente) : 32 propositions, 3 jouées (couplé 2-8 du 03/12 perdu, mise non notée ; simple 1 du 04/12 perdu −0,5 u ; combinaison du 08/12 gagnée, 10,45 € pour 10 €). Simples gagnants proposés : 7 gagnants sur 21 pour 9,8 attendus (écart −1,3 écart-type) ; dont « ✅ très sûr » : 2 sur 9 pour 5,0 attendus (−2 écarts-types, à surveiller, échantillon très petit). À la cote du matin, les 21 simples auraient rendu environ −37 %.

**Changement** : aucun paramètre modifié (version 2026-12-13-recalibration, tables jockeys et entraîneurs mises à jour). Rien ne bat le marché sur la période de test.

## 20/12/2026 — recalibration du dimanche

Script : `scripts/recalibration_hebdo.py --ecrire-tables` (résultats : `journal/tests/recalibration_hebdo_2026-12-20.json`) ; placé : `scripts/test_mc.py` sur 2 500 courses tirées au hasard dans le test (1 720 retenues). Données : base + `data/quotidien/2026-12.csv` (02 → 19/12), 469 933 lignes (aucun doublon), 40 406 courses avec arrivée du 02/12/2024 au 19/12/2026 (trot 19 062, plat 18 369, obstacles 2 975). Apprentissage avant le 19/06/2026, test du 19/06 au 19/12/2026 (10 586 courses, dont 6 800 avec toutes les cotes).

| Paramètre | Actuel → ré-appris | Test (logloss) | Décision |
|---|---|---|---|
| Exposant biais favori-outsider | PLAT 1,116 → 1,123 ; TROT 1,114 → 1,133 ; OBST. 1,064 → 1,089 | 1,92876 → 1,92886 ; 1,83475 → 1,83491 ; 1,82277 → 1,82286 (moins bon) | inchangé |
| λ de Harville (2e) | PLAT 0,82 → 0,819 ; TROT 0,73 → 0,733 ; OBST. 1,0 → 0,809 | PLAT et TROT identiques ; OBST. 1,8009 → 1,7953 (627 courses, 3e semaine meilleure) | **OBSTACLE → 0,81** |
| Mouvement de cote | baisse > 40 % 2,16 → 2,48 ; 20-40 % 1,47 → 1,60 ; 5-20 % 1,16 → 1,20 ; hausses 0,87/0,75/0,55/0,27 → 0,92/0,79/0,57/0,30 | 1,88103 → 1,88042 (gain minime, 2e semaine) ; la cote au départ fait mieux (1,8710) | **mis à jour** (n'intervient que sans cote au départ) |
| Équation du départ v2 | écart max 0,0002 | 1,86679 = 1,86678 (marché 1,8743) ; 1er choix 34,0 % (marché 33,6 %) | inchangée |
| Équation du matin | écart max 0,006 | 1,97079 → 1,97068 (marché du matin 1,9883) ; gain 0,0001, négligeable | inchangée |
| Placé : Monte Carlo contre Harville | — | PLAT 0,5049 → 0,5020 ; TROT 0,5037 → 0,4915 | Monte Carlo confirmé |
| Couplé (test_mc, simple) | — | PLAT Harville 3,2196, Harville escompté 3,2126, MC 3,2148 ; TROT 3,3195 / 3,2940 / 3,3359 | λ escompté confirmé |

- **Critères hors cote** : seuls, 1er choix gagnant 22 % (plat), 25 % (trot), 26 % (obstacles). Benter avec la cote du matin : plat 2,0479 → 2,0343, trot 1,9543 → 1,9469, obstacles 1,9201 → 1,9095 (déjà dans l'équation du matin) ; avec la cote au départ : poids des critères −0,10 à 0, aucun gain.
- **Rendement réel d'un pari gagnant (test, cote au départ)** : −24,0 % sur 91 605 partants ; de −11 % (cote 2 à 3) à −45 % (cote > 40) ; plat −22 %, trot −25 %, obstacles −22 %. Mêmes 6 hippodromes positifs au test que la semaine dernière (Agen, Châtelaillon, Maure-de-Bretagne, Meslay-du-Maine, Rambouillet, Varig Orkla), tous négatifs à l'apprentissage sauf Varig Orkla : rien de confirmé.
- **Composite expérimental** (667 courses du 02 au 19/12) : logloss marché 1,9599, équation officielle 1,9585, composite honnête 1,9606, triche 1,9604. Pas adopté.
- **Pistes à re-tester** et **cote de consensus** : 667 courses postérieures au 01/12 et 17 jours de relevés : reporté (4 semaines de relevés le 03/01/2027).
- Tables `config/jockeys_12mois.csv` (1 914 lignes) et `config/entraineurs_12mois.csv` (2 066 lignes) recalculées sur le 19/12/2025 → 19/12/2026.
- **Journal des paris** (03 → 19/12 ; 20/12 en attente) : 39 simples gagnants proposés, 14 gagnants pour 17,0 attendus (−0,9 écart-type ; rendement à la cote du matin −15 %, au départ −4 %). « ✅ très sûr » : 2 sur 12 pour 6,4 attendus (environ −2,5 écarts-types, à surveiller de près). Joués (passés au contrôle) : 5 simples, 4 gagnés, +1,05 u ; 2 combinaisons jouées, 2 gagnées (+0,45 € et +2,60 € pour 10 €) ; couplé du 03/12 perdu (mise non notée). Le contrôle avant départ garde peu de courses mais les gardées ont bien fini (4 sur 5 simples).

**Changements** : λ de Harville OBSTACLE 1,0 → 0,81 et multiplicateurs de mouvement de cote ré-appris (version 2026-12-20-recalibration). Gains faibles. Rien ne bat le marché sur la période de test.

## 27/12/2026 — recalibration du dimanche

Script : `scripts/recalibration_hebdo.py --ecrire-tables` (résultats : `journal/tests/recalibration_hebdo_2026-12-27.json`) ; placé et couplé : `scripts/test_mc.py` sur 2 500 courses tirées au hasard dans le test (1 694 retenues). Données : base + `data/quotidien/2026-12.csv` (02 → 26/12), 473 531 lignes (aucun doublon), 40 717 courses avec arrivée du 02/12/2024 au 26/12/2026 (trot 19 204, plat 18 517, obstacles 2 996). Apprentissage avant le 26/06/2026, test du 26/06 au 26/12/2026 (10 463 courses).

| Paramètre | Actuel → ré-appris | Test (logloss) | Décision |
|---|---|---|---|
| Exposant biais favori-outsider | PLAT 1,116 → 1,121 ; TROT 1,114 → 1,132 ; OBST. 1,064 → 1,092 | 1,93431 → 1,93436 ; 1,83254 → 1,83261 ; 1,83906 → 1,83947 (moins bon) | inchangé |
| λ de Harville (2e) | PLAT 0,82 → 0,820 ; TROT 0,73 → 0,732 ; OBST. 0,81 → 0,808 | identiques à 0,0001 près | inchangé |
| Mouvement de cote | ré-appris = actuel | 1,88266 = 1,88266 ; la cote au départ fait mieux (1,8732) | inchangé |
| Équation du départ v2 | écart max 0,0016 | 1,86922 → 1,86923 (marché 1,8769) ; 1er choix 34,0 % (marché 33,6 %) | inchangée |
| Équation du matin | écart max 0,007 | 1,97402 → 1,97386 (marché du matin 1,9921) ; gain 0,0002, négligeable | inchangée |
| Placé : Monte Carlo contre Harville | — | PLAT 0,5064 → 0,5045 ; TROT 0,4892 → 0,4775 | Monte Carlo confirmé |
| Couplé (test_mc) | — | PLAT Harville 3,2218, escompté 3,2165, MC 3,2201 ; TROT 3,2947 / 3,2756 / 3,2898 | λ escompté confirmé |

- **Critères hors cote** : seuls, 1er choix gagnant 22 % (plat), 25 % (trot), 26 % (obstacles). Benter avec la cote du matin : plat 2,0586 → 2,0445, trot 1,9513 → 1,9438, obstacles 1,9349 → 1,9244 (déjà dans l'équation du matin) ; avec la cote au départ : poids des critères −0,10 à 0, aucun gain.
- **Rendement réel d'un pari gagnant (test, cote au départ)** : −24,3 % sur 90 712 partants ; de −11 % (cote 2 à 3) à −45 % (cote > 40) ; plat −22 %, trot −26 %, obstacles −21 %. 7 hippodromes positifs au test (les 6 habituels + San Isidro), tous négatifs à l'apprentissage sauf Varig Orkla (162 puis 200 partants) : rien de confirmé.
- **Composite expérimental** (888 courses du 02 au 26/12) : logloss marché 1,9387, équation officielle 1,9361, composite honnête 1,9396, triche 1,9402. Pas adopté (moins bon, et loin des 2 000 courses).
- **Pistes à re-tester** et **cote de consensus** : 888 courses postérieures au 01/12 et 24 jours de relevés : reporté (4 semaines de relevés le 03/01/2027).
- Tables `config/jockeys_12mois.csv` (1 925 lignes) et `config/entraineurs_12mois.csv` (2 071 lignes) recalculées sur le 26/12/2025 → 26/12/2026.
- **Journal des paris** (03 → 26/12 ; 27/12 en attente) : 59 simples gagnants proposés et jugés, 21 gagnants pour 26,7 attendus (−1,5 écart-type ; rendement à la cote du matin −24 %). « ✅ très sûr » : 8 sur 23 pour 12,2 attendus (−1,8 écart-type ; 35 % de gagnants contre 63 à 68 % annoncés), 4e semaine de sous-performance. Joués (passés au contrôle) : 8 simples, 5 gagnés, +0,45 u ; 3 combinaisons de 10 € : +0,45 €, +2,60 €, −10 € (25/12) ; couplé du 03/12 perdu (mise non notée).

**Changement** : aucun paramètre modifié (version 2026-12-27-recalibration, tables jockeys et entraîneurs mises à jour). Rien ne bat le marché sur la période de test.
