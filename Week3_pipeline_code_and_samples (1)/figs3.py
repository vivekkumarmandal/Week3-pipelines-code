import json, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
PLUM="#5B2A4E"; ROSE="#C97B9B"; SOFT="#F4ECF1"; GREY="#6B6B6B"; TEAL="#2E7D7A"
M=json.load(open("metrics.json"))
def clean_axes(ax):
    for s in ["top","right"]: ax.spines[s].set_visible(False)
    for s in ["left","bottom"]: ax.spines[s].set_color("#BBB")
    ax.tick_params(labelsize=8,colors=GREY)

# ---- Flowchart
fig,ax=plt.subplots(figsize=(7.6,6.6),dpi=200); ax.set_xlim(0,10); ax.set_ylim(0,9.2); ax.axis("off")
def box(x,y,w,h,t,sub="",fc=SOFT,ec=PLUM,ls="-",tc=PLUM,fs=8,ss=6.3):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.02,rounding_size=0.1",fc=fc,ec=ec,lw=1.2,ls=ls))
    ax.text(x+w/2,y+h*0.67,t,ha="center",va="center",fontsize=fs,fontweight="bold",color=tc)
    if sub: ax.text(x+w/2,y+h*0.27,sub,ha="center",va="center",fontsize=ss,color=GREY,linespacing=1.25)
def arrow(x1,y1,x2,y2,c=ROSE,ls="-"): ax.annotate("",xy=(x2,y2),xytext=(x1,y1),arrowprops=dict(arrowstyle="->",color=c,lw=1.3,ls=ls))
# sources
for i,(t,s) in enumerate([("Events","REES46-style logs"),("Products","Sephora-style catalogue"),("Reviews","text + reviewer attributes")]):
    box(0.3+i*3.25,8.0,2.9,0.9,t,s,fc="white")
    arrow(1.75+i*3.25,8.0,1.75+i*3.25,7.65,GREY)
ax.plot([1.75,8.25],[7.65,7.65],color=GREY,lw=1.2); arrow(5,7.65,5,7.4,GREY)
stages=[("0  Ingest & contract","schema, dtypes, row counts\nfail fast, never edit raw"),
 ("1  Standardise","dates → UTC, text, units,\nvocabularies, categories"),
 ("2  De-duplicate","exact + near duplicates\n(keep first, log count)"),
 ("3  Validate","range & logic rules\nprice > 0, rating 1–5"),
 ("4  Missing values","recover → flag → impute\n(imputation is last resort)"),
 ("5  Outliers & bots","domain-relative rules,\nbehavioural bot test"),
 ("6  Enrich","size → ml, SPF, INCI,\nusage time from reviews"),
 ("7  Transform","log, robust scale, encode\nfit on training data only")]
pos=[(0.3+i*2.4,5.55) for i in range(4)]+[(0.3+(3-i)*2.4,3.55) for i in range(4)]
for (t,s),(x,y) in zip(stages,pos): box(x,y,2.1,1.5,t,s)
for i in range(3): arrow(pos[i][0]+2.1,6.3,pos[i+1][0],6.3)
arrow(pos[3][0]+1.05,5.55,pos[4][0]+1.05,5.05)
for i in range(4,7): arrow(pos[i][0],4.3,pos[i+1][0]+2.1,4.3)
# quarantine + outputs
box(5.5,1.7,4.2,1.1,"Quarantine store","fed by stages 1, 2 and 5: bots, bad timestamps,\nduplicates (kept for audit, never deleted)",fc="white",ec=ROSE,ls="--",tc=ROSE)
arrow(pos[5][0]+1.05,3.55,7.6,2.8,ROSE,"--")
box(0.3,1.7,4.9,1.1,"8  Validate & publish","17 automated tests -> clean tables, customer features,\ncensoring-aware labels -> Week 4 EDA",fc=PLUM,ec=PLUM,tc="white",fs=8.5,ss=6.5)
ax.texts[-1].set_color("#F4ECF1")
arrow(pos[7][0]+1.05,3.55,1.35,2.8)
# log band
ax.add_patch(FancyBboxPatch((0.3,0.35),9.4,0.8,boxstyle="round,pad=0.02,rounding_size=0.1",fc="white",ec=GREY,lw=1,ls=":"))
ax.text(5,0.75,"Every stage writes to the cleaning log  (dataset, step, issue, rows affected, action)  +  fixed random seeds  +  versioned config",ha="center",va="center",fontsize=7,color=GREY)
plt.tight_layout(); plt.savefig("g_flow.png"); plt.close()

# ---- missingness before/after
ev=pd.read_csv("cleaned/events_clean.csv",usecols=["brand","price_imputed"]); rv=pd.read_csv("cleaned/reviews_clean.csv"); pr=pd.read_csv("cleaned/products_clean.csv")
R=M["raw_profile"]
items=[("Events: brand",R["ev_missing_brand"]/R["ev_rows"]*100,(ev.brand=="unknown").mean()*100),
 ("Events: category",R["ev_missing_cat"]/R["ev_rows"]*100,0.0),
 ("Events: session ID",R["ev_missing_session"]/R["ev_rows"]*100,0.0),
 ("Events: invalid price",R["ev_nonpos_price"]/R["ev_rows"]*100,ev.price_imputed.mean()*100),
 ("Products: size",(R["pr_missing_size"]+R["pr_na_size"])/R["pr_rows"]*100,pr.size_imputed.mean()*100),
 ("Products: ingredients",R["pr_missing_ing"]/R["pr_rows"]*100,pr.ingredients.isna().mean()*100),
 ("Reviews: skin type",(R["rv_missing_skin"]+0)/R["rv_rows"]*100,(rv.skin_type=="unknown").mean()*100),
 ("Reviews: skin tone",R["rv_missing_tone"]/R["rv_rows"]*100,(rv.skin_tone=="unknown").mean()*100),
 ("Reviews: rating",R["rv_missing_rating"]/R["rv_rows"]*100,rv.rating.isna().mean()*100)]
M["missing_fig"]=[(a,round(b,2),round(c,2)) for a,b,c in items]; json.dump(M,open("metrics.json","w"),indent=1,default=float)
fig,ax=plt.subplots(figsize=(7.2,4.3),dpi=200); y=np.arange(len(items))[::-1]
ax.barh(y+0.2,[i[1] for i in items],0.38,color=ROSE,label="Raw: missing or invalid")
ax.barh(y-0.2,[i[2] for i in items],0.38,color=PLUM,label="After pipeline: still unknown, or imputed and flagged")
for yy,i in zip(y,items):
    ax.text(i[1]+0.3,yy+0.2,f"{i[1]:.1f}%",va="center",fontsize=7,color=GREY); ax.text(i[2]+0.3,yy-0.2,f"{i[2]:.1f}%",va="center",fontsize=7,color=GREY)
ax.set_yticks(y); ax.set_yticklabels([i[0] for i in items],fontsize=8); ax.set_xlabel("% of rows",fontsize=8,color=GREY); ax.legend(fontsize=7,frameon=False,loc="lower right"); clean_axes(ax)
plt.tight_layout(); plt.savefig("g_missing.png"); plt.close()

# ---- price distribution + stress test
raw=pd.read_csv("raw/events_raw.csv",usecols=["price"]).price; raw=raw[raw>0]; cl=pd.read_csv("cleaned/events_clean.csv",usecols=["price"]).price
fig,(a,b)=plt.subplots(1,2,figsize=(7.6,3.5),dpi=200,gridspec_kw={"width_ratios":[1,1.05]})
bins=np.linspace(0,4,60); a.hist(np.log10(raw),bins=bins,color=ROSE,alpha=.85,label="Raw (price > 0)"); a.hist(np.log10(cl),bins=bins,color=PLUM,alpha=.75,label="Cleaned"); a.set_yscale("log")
a.set_xlabel("log10(price)",fontsize=8,color=GREY); a.set_ylabel("rows (log scale)",fontsize=8,color=GREY); a.legend(fontsize=7,frameon=False); a.set_title("Price distribution",fontsize=9,color=PLUM,loc="left"); clean_axes(a)
mults=["2.5","5","10","100"]; st=M["stress"]; cols={"global z-score":GREY,"global IQR fence":ROSE,"category robust z (MAD)":TEAL,"ratio to list price > 2":PLUM}
for k,c in cols.items(): b.plot(mults,[st[m][k]["recall"]*100 for m in mults],marker="o",color=c,label=k,lw=1.8,ms=4)
b.set_xlabel("size of injected price error (× true price)",fontsize=8,color=GREY); b.set_ylabel("errors detected (%)",fontsize=8,color=GREY); b.set_ylim(-3,105)
b.legend(fontsize=6.3,frameon=False,loc="lower right"); b.set_title("Outlier rules: detection stress test",fontsize=9,color=PLUM,loc="left"); clean_axes(b)
plt.tight_layout(); plt.savefig("g_price.png"); plt.close()

# ---- repeat-rate estimates
Rp=M["repeat"]; labs=["True rate\n(simulation)","Naive: ≥2 purchase\nrows per user","Clean, but ignoring\nfollow-up time","Clean, censoring-\naware cohort"]
vals=[Rp["truth"]*100,Rp["naive_rows"]*100,Rp["clean_no_elig"]*100,Rp["clean_full"]*100]
fig,ax=plt.subplots(figsize=(7.0,3.6),dpi=200); bars=ax.bar(labs,vals,color=[GREY,ROSE,ROSE,PLUM],width=.55)
ax.errorbar([3],[vals[3]],yerr=[1.96*Rp["se"]*100],color="#222",capsize=4,lw=1.2)
for r,v in zip(bars,vals): ax.text(r.get_x()+r.get_width()/2,v+1.0 if r.get_x()<2.5 else v+2.2,f"{v:.1f}%",ha="center",fontsize=9,fontweight="bold",color="#222")
ax.set_ylabel("90-day repeat rate (%)",fontsize=8,color=GREY); ax.set_ylim(0,60); ax.tick_params(axis="x",labelsize=7.5); clean_axes(ax)
plt.tight_layout(); plt.savefig("g_repeat.png"); plt.close(); print("figs ok")
