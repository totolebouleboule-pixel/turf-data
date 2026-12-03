import numpy as np, pandas as pd, itertools, warnings
warnings.filterwarnings("ignore")
d=pd.read_pickle("d.pkl"); d=d[d.fam.isin(["PLAT","TROT"])]
d=d[d.groupby("race").cote_reference.transform(lambda x:(x.notna()&(x>1)).all())].copy()
d["drift"]=d.cote_direct/d.cote_reference-1
d["hc"]=d.conditions.fillna("").str.upper().str.contains("HANDICAP")
g=d.groupby("race"); fi=g.cote_reference.idxmin(); fav=d.loc[fi].set_index("race")
oth=d.drop(index=fi).groupby("race")
R=pd.DataFrame({"date":fav.date,"fam":fav.fam,"disc":fav.discipline,"pays":fav.pays,"n":g.size(),"p_fav":g.p_cote_reference.max(),
  "hc":fav.hc,"fd":fav.drift,"mc":oth.drift.min(),"win":fav.win,"cote":fav.cote_direct,"ecart":g.p_cote_reference.apply(lambda s:s.nlargest(2).diff().iloc[-1]*-1)})
A=R[R.date<"2026-06-01"]; B=R[R.date>="2026-06-01"]
def roi(x): return (x.win*x.cote).sum()/max(len(x),1)-1
rows=[]
for pf,nmax,fdm,mcm,disc,fr,hc in itertools.product([0.30,0.35,0.40,0.45,0.50,0.55],[8,10,12,16],[-0.10,-0.05,0.0,0.05,0.10,1],[-0.25,-0.40,-0.60,-1],["tous","PLAT","TROT","ATTELE"],[False,True],[True,False]):
    def m(x):
        k=(x.p_fav>=pf)&(x.n<=nmax)&(x.fd<=fdm)&(x.mc>mcm)
        if disc in("PLAT","TROT"): k&=x.fam==disc
        if disc=="ATTELE": k&=x.disc=="ATTELE"
        if fr: k&=x.pays=="FRANCE"
        if hc: k&=~x.hc
        return x[k]
    a=m(A)
    if len(a)<400: continue
    b=m(B)
    rows.append(dict(p_fav_min=pf,partants_max=nmax,derive_fav_max=fdm,chute_autre_max=mcm,discipline=disc,france=fr,sans_handicap=hc,
                     nA=len(a),gagneA=a.win.mean(),roiA=roi(a),nB=len(b),gagneB=b.win.mean() if len(b) else np.nan,roiB=roi(b)))
o=pd.DataFrame(rows)
print("Règles testées :",len(o))
best=o.sort_values("roiA",ascending=False).head(12)
pd.set_option("display.width",300)
print("\nLes 12 meilleures règles sur la période A (déc. 2024 -> mai 2026), puis leur résultat sur B (juin -> déc. 2026) :")
print(best.round(3).to_string(index=False))
print("\nRègle actuelle :", o[(o.p_fav_min==0.35)&(o.partants_max==12)&(o.derive_fav_max==0.10)&(o.chute_autre_max==-0.40)&(o.discipline=="tous")&(~o.france)&(o.sans_handicap)].round(3).to_string(index=False))
bw=o.sort_values("gagneA",ascending=False).head(5)
print("\nRègles avec le plus haut taux de gagnants sur A :"); print(bw.round(3).to_string(index=False))
o.to_csv("filtres_grille.csv",index=False)

# ---------- opportunités hors filtre : chevaux nettement sous-cotés ----------
d["p_ref"]=d.p_cote_reference
fav_flag=d.index.isin(fi)
H=d.assign(fav=fav_flag)
def roiH(x): return (x.win*x.cote_direct).sum()/max(len(x),1)-1
print("\nOpportunités hors filtre (un cheval dont l'argent afflue avant le départ) :")
for lab,m in [("cote qui chute > 50 %, cote finale <= 10",lambda x:(x.drift<-0.5)&(x.cote_direct<=10)),
              ("cote qui chute > 50 %, cote finale 10-20",lambda x:(x.drift<-0.5)&(x.cote_direct>10)&(x.cote_direct<=20)),
              ("cote qui chute > 60 %, cote finale <= 15",lambda x:(x.drift<-0.6)&(x.cote_direct<=15)),
              ("cote qui chute > 40 %, non favori, cote <= 8",lambda x:(x.drift<-0.4)&(~x.fav)&(x.cote_direct<=8)),
              ("cote qui chute > 50 % ET favori du matin qui dérive > 20 %",None)]:
    for per,X in [("A",H[H.date<"2026-06-01"]),("B",H[H.date>="2026-06-01"])]:
        if m is None:
            fd=X[X.fav].set_index("race").drift
            k=X[(X.drift<-0.5)&(~X.fav)&(X.race.map(fd)>0.2)&(X.cote_direct<=20)]
        else: k=X[m(X)]
        print(f"  {lab:58s} [{per}] {len(k):5d} paris, gagne {k.win.mean():5.1%}, rendement {roiH(k):+6.1%}")
