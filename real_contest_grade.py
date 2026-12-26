"""Grade the single-lineup pick methods against REAL DraftKings contests.

Drop contest standings exports (DraftKings: contest page -> Export, the file
named contest-standings-<id>.csv) into data/contests/<sport>/. Each contest is
matched to our archived board for that slate, every lineup in our pool is
scored with the contest's real player points, ranked in the real field, and
each pick rule's lineup is reported: finish rank, percentile, cashed (top 22%).

    python real_contest_grade.py
Simulated fields flattered low-owned picks; this is the check against real ones.
"""
import glob, json, re, sys
import numpy as np, pandas as pd

ROOT=str(__import__("pathlib").Path(__file__).resolve().parent)+"/"
norm=lambda s: re.sub(r"[^a-z]","",str(s).lower().replace(" jr","").replace(" iii","").replace(" ii",""))
boards={}
for f in glob.glob(ROOT+"docs/data/archive/*/*_dk_classic_*.json")+glob.glob(ROOT+"docs/data/*_dk_classic_*.json"):
    sp=f.split("/")[-1].split("_")[0]; boards.setdefault(sp,[]).append(f)
out=[]
for cf in sorted(glob.glob(ROOT+"data/contests/*/contest-standings-*.csv")):
    sp=cf.split("/")[-2]
    if sp not in ("nba","nhl","cfb"): continue
    d=pd.read_csv(cf); E=d.dropna(subset=["Lineup"])
    pl=d.dropna(subset=["Player"])[["Player","FPTS","%Drafted"]]
    pts={norm(r.Player):float(r.FPTS) for r in pl.itertuples()}
    best=None
    for bf in boards.get(sp,[]):
        b=json.load(open(bf)); P=b.get("players") or []; 
        if not b.get("lineups"): continue
        names={norm(p["name"]) for p in P}; ov=len(names & set(pts))/max(1,len(pts))
        # also the board's player set should not be much bigger than the contest's
        if best is None or ov>best[0] or (ov==best[0] and len(names)<best[2]): best=(ov,bf,len(names))
    ov,bf,_=best; b=json.load(open(bf)); P=b["players"]; L=b["lineups"]
    pp=np.array([pts.get(norm(p["name"]),np.nan) for p in P])
    miss=[P[i]["name"] for i in range(len(P)) if np.isnan(pp[i]) and P[i].get("status")!="out" and (P[i].get("own") or 0)>0.02]
    pp=np.nan_to_num(pp,nan=0.0)
    field=np.sort(E.Points.values.astype(float)); n=len(field)
    for k,l in enumerate(L):
        s=float(pp[l["p"]].sum()); rank=int((field>s).sum())+1
        out.append(dict(sport=sp,contest=cf.split("-")[-1][:-4],board=bf.split("/")[-1],entries=n,j=k,actual=s,rank=rank,pct=1-(rank-1)/n,
            r_win=float(s>=field[-1]),r_top1=float(rank<=max(1,n//100)),r_cash=float(rank<=int(0.22*n)),
            **{x:l.get(x) for x in ("proj","ceil","own","top1","top10","cash","dup","roi","st1","st2","port")},p=tuple(l["p"])))
    print(f"{sp} {cf.split('-')[-1][:-4]} entries {n:6d} board {bf.split('/')[-3] if 'archive' in bf else 'live'}/{bf.split('/')[-1]} overlap {ov:.0%} pool {len(L)} unmatched-owned {miss[:4]}")
R=pd.DataFrame(out)

for c in ("proj","ceil","own","top1","top10","cash","dup","roi","st1","st2"): R[c]=pd.to_numeric(R[c],errors="coerce")
def capped(g,col,n,ex,asc=False):
    o=g.sort_values([col,"proj"],ascending=[asc,False]);cap=max(1,int(ex*n));cnt={};J=[]
    for i,pl in zip(o.index,o.p):
        if any(cnt.get(x,0)>=cap for x in pl): continue
        J.append(i);[cnt.__setitem__(x,cnt.get(x,0)+1) for x in pl]
        if len(J)>=n: break
    return J
def rk(g,c): return g[c].rank(pct=True).fillna(0.5)
M={
 "12-24 preset (proj 3@67%, own/ceil)": lambda g: (lambda t: t.own.idxmin() if g.sport.iloc[0]!="nhl" else t.ceil.idxmax())(g.loc[capped(g,"proj",3,.67)]),
 "Cash #1 (Single entry, NBA/NHL/CFB)": lambda g: g.sort_values(["cash","proj"],ascending=False).index[0],
 "3-max/150 order #1 (lev)": lambda g: (rk(g,"ceil")+rk(g,"top10")+.5*rk(g,"top1")-rk(g,"own")).idxmax(),
 "Top 1% #1": lambda g: g.sort_values(["top1","proj"],ascending=False).index[0],
 "Projection #1": lambda g: g.proj.idxmax(),
 "Ceiling #1": lambda g: g.ceil.idxmax(),
 "Lowest-owned of top 20 proj": lambda g: g.loc[capped(g,"proj",20,.4)].own.idxmin(),
 "Cash 3@67%, highest ceiling": lambda g: g.loc[capped(g,"cash",3,.67)].ceil.idxmax(),
}
rows=[]
for (sp,c),g in R.groupby(["sport","contest"]):
    base=dict(sport=sp,contest=c,entries=g.entries.iloc[0])
    rows.append({**base,"method":"random pool lineup","pct":g.pct.mean(),"cash":g.r_cash.mean(),"top1":g.r_top1.mean(),"win":g.r_win.mean(),"pts":g.actual.mean()})
    for m,f in M.items():
        j=f(g); rows.append({**base,"method":m,"pct":g.pct[j],"cash":g.r_cash[j],"top1":g.r_top1[j],"win":g.r_win[j],"pts":g.actual[j],"rank":g["rank"][j]})
T=pd.DataFrame(rows)
print("Per contest: finish rank of each method's lineup (of entries)")
piv=T[T.method!="random pool lineup"].pivot_table(index=["sport","contest","entries"],columns="method",values="rank").astype("Int64")
pd.set_option("display.width",250); print(piv.to_string())
print("\nAll 12 real contests: average finish percentile (100 = 1st), cashed (top 22%), top 1%, won")
S=T.groupby("method").agg(pct=("pct","mean"),cash=("cash","mean"),top1=("top1","sum"),win=("win","sum")).sort_values("pct",ascending=False)
S["pct"]*=100;S["cash"]*=100;print(S.round(1).to_string())
print("\nNBA only (8 contests):");S=T[T.sport=="nba"].groupby("method").agg(pct=("pct","mean"),cash=("cash","mean")).sort_values("pct",ascending=False);print((S*100).round(1).to_string())
