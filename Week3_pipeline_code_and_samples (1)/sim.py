"""Simulate raw beauty-retail data with injected, *known* quality defects.
Schemas mimic the REES46 cosmetics-shop events and the Sephora products/reviews files."""
import numpy as np, pandas as pd, json
rng = np.random.default_rng(2026)
START = pd.Timestamp("2019-10-01", tz="UTC"); END = pd.Timestamp("2020-03-01", tz="UTC")

CATS = {  # name: (category_code, true size ml, ml per day, mean price, replenishable, weight)
 "cleanser":    ("skincare.face.cleanser",     150, 3.0, 14, 1, .18),
 "moisturiser": ("skincare.face.moisturizer",   50, 1.0, 28, 1, .22),
 "serum":       ("skincare.face.serum",         30, 1.0, 35, 1, .16),
 "sunscreen":   ("skincare.face.sunscreen",     50, 1.25, 22, 1, .14),
 "toner":       ("skincare.face.toner",        200, 4.0, 18, 1, .08),
 "treatment":   ("skincare.face.treatment",     30, 0.5, 40, 0, .07),
 "mask":        ("skincare.face.mask",          75, 5.0, 20, 0, .08),
 "gift set":    ("skincare.sets.gift",          90, 3.0, 55, 0, .07),
}
BRANDS = {"Maybelline":.8,"L'Oreal":.9,"Neutrogena":.85,"Cetaphil":.9,"CeraVe":1.0,"The Ordinary":.7,"La Roche-Posay":1.3,
 "Clinique":1.5,"Estee Lauder":2.0,"Dior":2.6,"Kiehl's":1.6,"Innisfree":.9,"Cosrx":.85,"Paula's Choice":1.4,
 "Drunk Elephant":1.9,"Sunday Riley":2.0,"Biore":.7,"Garnier":.7,"Nivea":.65,"Olay":.85,"Laneige":1.2,"Fenty Skin":1.4}
bnames = list(BRANDS)
NP = 400
cn = list(CATS); cw = np.array([CATS[c][5] for c in cn])
prod = pd.DataFrame({"product_id": 5_000_000 + np.arange(NP)*37})
prod["cat"] = rng.choice(cn, NP, p=cw/cw.sum())
prod["brand"] = rng.choice(bnames, NP)
prod["no_brand"] = rng.random(NP) < 0.08          # genuinely unbranded in source
prod["list_price"] = [round(CATS[c][3]*BRANDS[b]*rng.lognormal(0,.25),2) for c,b in zip(prod.cat,prod.brand)]
prod["category_code"] = prod.cat.map(lambda c: CATS[c][1-1]) 
prod["category_id"] = prod.cat.map({c:2_053_013_552_000_000_000+i*1_000_000_000 for i,c in enumerate(cn)})
prod["size_ml"] = prod.cat.map(lambda c: CATS[c][1]) * rng.choice([.5,1,1,1,1.5], NP)
prod["size_ml"] = prod.size_ml.round().astype(int)
prod["ml_day"] = prod.cat.map(lambda c: CATS[c][2])
prod["supply_days"] = prod.size_ml/prod.ml_day
prod["repl"] = prod.cat.map(lambda c: CATS[c][4])
pidx = {p:i for i,p in enumerate(prod.product_id)}
cat_prods = {c: prod.index[prod.cat==c].to_numpy() for c in cn}

sig = lambda x: 1/(1+np.exp(-x))
rows = []; truth_users = []
NB, NBROWSE, NBOT = 12000, 5000, 25
uid0 = 512_000_000
def sess(): return "%08x-%04x-%04x" % (rng.integers(0,2**32), rng.integers(0,2**16), rng.integers(0,2**16))
def add_order(u, t0, items, disc):
    s = sess()
    for k in items:
        for _ in range(rng.integers(0,3)):      # browsing other products
            j = rng.integers(0,NP); rows.append((t0 - pd.Timedelta(minutes=float(rng.uniform(3,40))), "view", j, prod.list_price[j], u, s))
        rows.append((t0 - pd.Timedelta(minutes=float(rng.uniform(2,25))), "view", k, prod.list_price[k], u, s))
        if rng.random() < .75: rows.append((t0 - pd.Timedelta(minutes=float(rng.uniform(.3,2))), "cart", k, prod.list_price[k], u, s))
        rows.append((t0 + pd.Timedelta(seconds=float(rng.uniform(0,40))), "purchase", k, round(prod.list_price[k]*(1-disc),2), u, s))
T = (END - START).total_seconds()
for i in range(NB):
    u = uid0 + i
    t0 = START + pd.Timedelta(seconds=float(rng.uniform(0, T-86400)))
    n_items = rng.choice([1,2,3], p=[.6,.28,.12])
    fcat = rng.choice(cn, p=cw/cw.sum())
    items = [rng.choice(cat_prods[fcat])] + [rng.integers(0,NP) for _ in range(n_items-1)]
    disc = rng.choice([0,.1,.2,.3,.4], p=[.4,.25,.15,.12,.08])
    repl = CATS[fcat][4]
    p_ever = sig(-1.45 + .85*repl - 2.3*disc + .3*(n_items>1))
    sup = prod.supply_days[items[0]]
    add_order(u, t0, items, disc)
    rep_t = None; second = None
    if rng.random() < p_ever:
        gap = max(7, sup*rng.lognormal(0.1,.45)) if repl else rng.lognormal(np.log(70),.6)
        second = t0 + pd.Timedelta(days=float(gap))
        if second < END:
            add_order(u, second, [rng.choice(cat_prods[rng.choice(cn)]) if rng.random()<.35 else items[0]], rng.choice([0,.1,.2],p=[.7,.2,.1]))
            if rng.random() < .35:
                third = second + pd.Timedelta(days=float(sup*rng.lognormal(0.1,.45)))
                if third < END: add_order(u, third, [items[0]], 0)
    gap_days = None if second is None else (second - t0).total_seconds()/86400
    truth_users.append((u, t0, fcat, repl, disc, n_items, gap_days))
for i in range(NBROWSE):
    u = uid0 + NB + i; t0 = START + pd.Timedelta(seconds=float(rng.uniform(0,T-86400))); s = sess()
    for _ in range(rng.integers(3,15)):
        j = rng.integers(0,NP); t0 += pd.Timedelta(minutes=float(rng.uniform(.2,6)))
        rows.append((t0,"view",j,prod.list_price[j],u,s))
        if rng.random()<.08: rows.append((t0+pd.Timedelta(seconds=30),"cart",j,prod.list_price[j],u,s))
bot_ids = []
for i in range(NBOT):
    u = uid0 + NB + NBROWSE + i; bot_ids.append(u); t = START + pd.Timedelta(days=float(rng.uniform(0,100)))
    s = sess()
    for k in range(rng.integers(800,3000)):
        t += pd.Timedelta(seconds=float(rng.uniform(.2,2)))
        if k % 400 == 0: s = sess()
        j = rng.integers(0,NP); rows.append((t,"view",j,prod.list_price[j],u,s))
ev = pd.DataFrame(rows, columns=["t","event_type","pi","price","user_id","user_session"])
ev["product_id"] = prod.product_id.to_numpy()[ev.pi]
ev["category_id"] = prod.category_id.to_numpy()[ev.pi]
ev["category_code"] = prod.category_code.to_numpy()[ev.pi]
ev["brand"] = np.where(prod.no_brand.to_numpy()[ev.pi], None, prod.brand.to_numpy()[ev.pi])
ev["brand_true"] = ev.brand.copy(); ev["category_code_true"] = ev.category_code.copy(); ev["price_true"] = ev.price.copy()
ev = ev[(ev.t >= START) & (ev.t < END)].sort_values("t", kind="stable").reset_index(drop=True)
N0 = len(ev); print("clean events:", N0)
T_ = pd.DataFrame({"is_dupcopy":False,"neg":False,"zero":False,"typo":False,"bot":ev.user_id.isin(bot_ids).to_numpy(),
                   "brand_missing_inj":False,"cat_missing_inj":False,"brand_variant":False}, index=ev.index)
def pick(frac, mask=None):
    idx = ev.index if mask is None else ev.index[mask]
    return rng.choice(idx, int(len(ev)*frac), replace=False)
i_neg = pick(.001); ev.loc[i_neg,"price"] = -ev.loc[i_neg,"price"]; T_.loc[i_neg,"neg"] = True
i_zero = pick(.012, (ev.event_type=="purchase").to_numpy()); ev.loc[i_zero,"price"] = 0.0; T_.loc[i_zero,"zero"] = True
i_typo = pick(.0012, ~(T_.neg|T_.zero).to_numpy()); ev.loc[i_typo,"price"] = ev.loc[i_typo,"price"]*100; T_.loc[i_typo,"typo"] = True
i_b = pick(.12, ev.brand.notna().to_numpy()); ev.loc[i_b,"brand"] = None; T_.loc[i_b,"brand_missing_inj"] = True
i_c = pick(.06); ev.loc[i_c,"category_code"] = None; T_.loc[i_c,"cat_missing_inj"] = True
i_v = pick(.08, ev.brand.notna().to_numpy())
def vary(b):
    r = rng.random()
    return b.lower() if r<.3 else b.upper() if r<.55 else " "+b if r<.7 else b+"  " if r<.85 else (b[:-1] if len(b)>5 else b.lower())
ev.loc[i_v,"brand"] = ev.loc[i_v,"brand"].map(vary); T_.loc[i_v,"brand_variant"] = True
i_s = pick(.01); ev.loc[i_s,"user_session"] = None
i_e = pick(.005); ev.loc[i_e,"event_type"] = ev.loc[i_e,"event_type"].map(lambda s: rng.choice([s.capitalize(), s+" ", s.upper()]))
ev["event_time"] = ev.t.dt.strftime("%Y-%m-%d %H:%M:%S UTC")
i_t1 = pick(.01); ev.loc[i_t1,"event_time"] = ev.loc[i_t1,"t"].dt.strftime("%d/%m/%Y %H:%M")
i_t2 = pick(.0004); ev.loc[i_t2,"event_time"] = "1970-01-01 00:00:00 UTC"
i_t3 = pick(.0004); ev.loc[i_t3,"event_time"] = "2030-06-15 08:00:00 UTC"
T_["ts_bad"] = False; T_.loc[np.r_[i_t2,i_t3],"ts_bad"] = True
T_["ts_altfmt"] = False; T_.loc[i_t1,"ts_altfmt"] = True
# exact duplicates (copies placed directly after the original)
i_d = rng.choice(ev.index, int(len(ev)*.02), replace=False)
cols = ["event_time","event_type","product_id","category_id","category_code","brand","price","user_id","user_session"]
ev["_ord"] = np.arange(len(ev))*2; dup = ev.loc[i_d].copy(); dup["_ord"] += 1
Td = T_.loc[i_d].copy(); Td["is_dupcopy"] = True
ev_all = pd.concat([ev, dup]); T_all = pd.concat([T_, Td]); ev_all["_k"] = np.r_[np.arange(len(ev)), np.arange(len(dup))+len(ev)]
order = np.argsort(ev_all["_ord"].to_numpy(), kind="stable")
ev_all = ev_all.iloc[order].reset_index(drop=True); T_all = T_all.iloc[order].reset_index(drop=True)
ev_all[cols].to_csv("raw/events_raw.csv", index=False)
T_all.assign(brand_true=ev_all.brand_true, category_code_true=ev_all.category_code_true, price_true=ev_all.price_true,
             t_true=ev_all.t.astype(str)).to_csv("raw/events_truth.csv", index=False)
pd.DataFrame(truth_users, columns=["user_id","first_t","fcat","repl","disc","n_items","gap_days"]).to_csv("raw/users_truth.csv", index=False)
prod.drop(columns=["pi"], errors="ignore").to_csv("raw/products_truth.csv", index=False)
print("raw events:", len(ev_all))

# ---------------- products table (Sephora-like) ----------------
def size_str(ml, cat):
    oz = ml/29.5735; r = rng.random()
    if cat in ("mask","gift set") and r < .25: return f"{ml} g"
    if r < .30: return f"{ml} mL"
    if r < .52: return f"{oz:.1f} oz/ {ml} mL"
    if r < .64: return f"{oz:.1f} fl. oz./ {ml} mL"
    if r < .74: return f"{oz:.1f} oz"
    if r < .82: return f"{ml}ml"
    if r < .90: return f"3 x {ml/3:.0f} mL"
    if r < .95: return f"{ml} ML"
    return "N/A"
ING = {"cleanser":["Aqua","Glycerin","Sodium Lauroyl Sarcosinate","Cocamidopropyl Betaine","Panthenol","Parfum"],
 "moisturiser":["Water","Glycerin","Dimethicone","Hyaluronic Acid","Ceramide NP","Tocopherol","Niacinamide","Phenoxyethanol"],
 "serum":["Eau","Niacinamide","Sodium Hyaluronate","Propanediol","Vitamin C","Retinol","Zinc PCA","Allantoin"],
 "sunscreen":["Aqua","Homosalate","Octocrylene","Avobenzone","Alcohol Denat.","Glycerin","Fragrance","Tocopheryl Acetate"],
 "toner":["Water","Glycerin","Salicylic Acid","Witch Hazel","Alcohol Denat.","Aloe Barbadensis Leaf Juice"],
 "treatment":["Aqua","Salicylic Acid","Retinol","Benzoyl Peroxide","Niacinamide","Glycerin"],
 "mask":["Water","Kaolin","Bentonite","Glycerin","Parfum","Panthenol"],
 "gift set":["Water","Glycerin","Niacinamide","Parfum","Tocopherol"]}
SYN = {"Aqua":["Aqua","Water","Eau","AQUA/WATER/EAU"],"Parfum":["Parfum","Fragrance","PARFUM (FRAGRANCE)"],
       "Vitamin C":["Vitamin C","Ascorbic Acid","L-Ascorbic Acid"],"Tocopherol":["Tocopherol","Vitamin E"],"Niacinamide":["Niacinamide","Vitamin B3"],
       "Glycerin":["Glycerin","Glycerine"],"Sodium Hyaluronate":["Sodium Hyaluronate","Hyaluronic Acid"]}
def ing_str(cat):
    items = list(ING[cat]); rng.shuffle(items); items = items[:rng.integers(5,len(items)+1)]
    out = []
    for it in items:
        key = "Aqua" if it in ("Water","Eau") else "Parfum" if it in ("Fragrance",) else it
        out.append(rng.choice(SYN[key]) if key in SYN else it)
    f = rng.random(); s = ", ".join(out)
    return s.lower() if f<.2 else s.upper() if f<.3 else s.replace(", ",",") if f<.5 else s+"."
names = {"cleanser":["Gentle Foaming Cleanser","Purifying Gel Wash"],"moisturiser":["Barrier Repair Cream","Daily Hydrating Lotion"],
 "serum":["Brightening Serum","Hydra Boost Serum"],"sunscreen":["Daily Shield SPF {s}","Invisible Fluid SPF{s} PA+++"],
 "toner":["Soothing Toner","Balancing Essence"],"treatment":["Clarifying Treatment","Night Renewal Treatment"],
 "mask":["Overnight Mask","Clay Detox Mask"],"gift set":["Skin Essentials Set","Discovery Kit"]}
pr = prod.copy()
pr["product_name"] = [rng.choice(names[c]).format(s=rng.choice([30,50,50,50])) for c in pr.cat]
pr["size"] = [None if rng.random()<.20 else size_str(m,c) for m,c in zip(pr.size_ml,pr.cat)]
pr["ingredients"] = [None if rng.random()<.06 else ing_str(c) for c in pr.cat]
pr["price_usd"] = np.where(rng.random(NP)<.01, np.nan, pr.list_price)
pr["rating"] = np.clip(rng.normal(4.25,.4,NP),1,5).round(2); pr["reviews"] = rng.integers(5,2500,NP).astype(float)
miss = rng.random(NP)<.0327; pr.loc[miss,["rating","reviews"]] = np.nan
pr["brand_name"] = np.where(pr.no_brand, None, pr.brand)
out = pr[["product_id","product_name","brand_name","category_code","price_usd","size","ingredients","rating","reviews"]]
out = pd.concat([out, out.sample(int(NP*.01), random_state=1)]).sample(frac=1, random_state=2)
out.to_csv("raw/products_raw.csv", index=False)

# ---------------- reviews table ----------------
NR = 25000
POS = ["Love this {c}, my skin feels so smooth.","Great {c}, absorbs quickly and works well.","Really happy with the results, will repurchase.","Gentle and hydrating, no irritation at all.","Lovely texture and the packaging is nice."]
NEG = ["This {c} broke me out badly.","Caused redness and irritation, had to stop using it.","Sticky texture and a strong smell, not for me.","Did nothing for my skin, waste of money.","The pump broke after a week, packaging is poor."]
MID = ["It is okay, nothing special.","Decent {c} but I expected more.","Average results so far."]
ES = ["Me encanta este producto, mi piel está muy suave.","No me gustó, muy pegajoso."]
pop = 1/np.arange(1,NP+1)**.8; pop /= pop.sum(); prod_pick = rng.choice(NP, NR, p=pop)
rating = rng.choice([1,2,3,4,5], NR, p=[.05,.04,.08,.20,.63]).astype(float)
def make_text(r, c, k):
    base = rng.choice(POS) if r>=4 else rng.choice(NEG) if r<=2 else rng.choice(MID)
    t = base.format(c=c)
    if r>=4 and rng.random()<.09:
        sup = prod.supply_days[k]*rng.lognormal(0,.25)
        t += f" One bottle lasted me about {max(1,round(sup/7))} weeks." if sup<60 else f" It lasted me {max(1,round(sup/30))} months."
    return t
txt = [make_text(r, prod.cat[k], k) for r,k in zip(rating, prod_pick)]
flip = rng.random(NR)<.015
txt = [ (rng.choice(NEG).format(c="product") if r>=4 else rng.choice(POS).format(c="product")) if f else t for t,r,f in zip(txt,rating,flip)]
sk = rng.choice(["dry","oily","combination","normal"], NR, p=[.25,.25,.35,.15]).astype(object)
tones = ["porcelain","fair","light","lightMedium","medium","mediumTan","tan","olive","deep","dark","ebony"]
tn = rng.choice(tones, NR, p=[.04,.1,.14,.1,.15,.1,.1,.08,.08,.07,.04]).astype(object)
r_sk = rng.random(NR)
sk = np.where(r_sk<.05,"Combo",np.where(r_sk<.09,"COMBINATION ",np.where(r_sk<.12,"dry skin",np.where(r_sk<.15,"Oily ",np.where(r_sk<.22,None,np.where(r_sk<.24,"n/a",sk))))))
r_tn = rng.random(NR)
tn = np.where(r_tn<.18,None,np.where(r_tn<.22,"Light Medium",np.where(r_tn<.25,"medium-tan",np.where(r_tn<.27,"Deep ",tn))))
ts = START + pd.to_timedelta(rng.uniform(0, T, NR), unit="s")
ts_s = ts.strftime("%Y-%m-%d"); alt = rng.random(NR)<.05
ts_s = np.where(alt, ts.strftime("%m/%d/%y"), ts_s)
def dirty(t):
    r = rng.random()
    if r<.05: return t.replace("'", "&#39;").replace("&","&amp;")+"<br>"
    if r<.10: return "  "+t+"   "
    if r<.14: return t+" 😍"
    if r<.16: return t.replace(". ", ".\n")
    return t
txt = [dirty(t) for t in txt]
es = rng.random(NR)<.01; txt = [rng.choice(ES) if e else t for t,e in zip(txt,es)]
empty = rng.random(NR)<.02; txt = [("" if e else t) for t,e in zip(txt,empty)]
rating_out = rating.copy(); bad = rng.random(NR)<.003; rating_out[bad] = rng.choice([0,6,-1],bad.sum())
rating_out[rng.random(NR)<.033] = np.nan
rv = pd.DataFrame({"author_id": rng.integers(1_000_000, 1_000_000+9000, NR), "product_id": prod.product_id.to_numpy()[prod_pick],
  "rating": rating_out, "is_recommended": np.where(rng.random(NR)<.15, np.nan, (rating>=4).astype(float)),
  "submission_time": ts_s, "review_text": txt, "skin_type": sk, "skin_tone": tn})
rv_d = rv.sample(int(NR*.015), random_state=3); rv = pd.concat([rv, rv_d]).sample(frac=1, random_state=4).reset_index(drop=True)
rv.to_csv("raw/reviews_raw.csv", index=False)
json.dump({"n_raw_events":len(ev_all),"n_clean_events":N0,"bots":len(bot_ids),"n_reviews_raw":len(rv),"n_products_raw":len(out)}, open("raw/sim_meta.json","w"))
print("reviews:", len(rv), "products:", len(out))
