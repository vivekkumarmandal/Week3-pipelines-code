import json, time, numpy as np, pandas as pd, warnings
warnings.filterwarnings("ignore")
import pipeline as P
from pipeline import *
from scipy.stats import skew
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score
T0 = time.time()
ev_raw = pd.read_csv("raw/events_raw.csv", dtype=str).astype({"product_id":"int64","category_id":"int64","user_id":"int64","price":"float64"})
tr = pd.read_csv("raw/events_truth.csv"); ut = pd.read_csv("raw/users_truth.csv"); ptruth = pd.read_csv("raw/products_truth.csv")
pr_raw = pd.read_csv("raw/products_raw.csv"); rv_raw = pd.read_csv("raw/reviews_raw.csv")
# ---------------- RAW profile
M["raw_profile"] = dict(
  ev_rows=len(ev_raw), ev_missing_brand=int(ev_raw.brand.isna().sum()), ev_missing_cat=int(ev_raw.category_code.isna().sum()),
  ev_missing_session=int(ev_raw.user_session.isna().sum()), ev_nonpos_price=int((ev_raw.price <= 0).sum()),
  ev_event_types=int(ev_raw.event_type.nunique()), ev_brand_strings=int(ev_raw.brand.nunique()),
  pr_rows=len(pr_raw), pr_missing_size=int(pr_raw["size"].isna().sum()), pr_na_size=int((pr_raw["size"] == "N/A").sum()),
  pr_missing_ing=int(pr_raw.ingredients.isna().sum()), pr_missing_price=int(pr_raw.price_usd.isna().sum()), pr_missing_rating=int(pr_raw.rating.isna().sum()),
  rv_rows=len(rv_raw), rv_missing_rating=int(rv_raw.rating.isna().sum()), rv_missing_skin=int(rv_raw.skin_type.isna().sum()),
  rv_missing_tone=int(rv_raw.skin_tone.isna().sum()), rv_missing_rec=int(rv_raw.is_recommended.isna().sum()))
# ---------------- EVENTS
ev, is_bot, bot_ids = clean_events(ev_raw, tr)
tests = run_tests_events(ev)
# ---------------- PRODUCTS / REVIEWS
pr = clean_products(pr_raw, ptruth)
rv = clean_reviews(rv_raw, pr)
# lasted-text mining vs assumed supply
ls = rv.dropna(subset=["lasted_days"]).groupby("category").lasted_days.median()
ass = (ptruth.assign(c=ptruth.category_code.str.split(".").str[-1]).groupby("c").supply_days.median())
M["lasted"] = {k: dict(mined=float(ls[k]), true_median=float(ass.get(k, np.nan))) for k in ls.index if k in ass.index}
tests += [("no duplicate product_id", pr.product_id.is_unique), ("all parsed sizes > 0", (pr.size_ml.dropna() > 0).all()),
          ("no missing size_ml_filled", pr.size_ml_filled.notna().all()), ("review ratings within 1-5 or missing", rv.rating.dropna().between(1, 5).all()),
          ("skin_type in controlled vocabulary", rv.skin_type.isin(["dry","oily","combination","normal","unknown"]).all()),
          ("no unparsed dates in reviews", rv.submission_time.notna().all()), ("no HTML tags left in review text", not rv.review_text.str.contains("<[^>]+>", regex=True).any())]
# ---------------- CUSTOMERS & evaluation
c = build_customers(ev)
tests += [("one row per customer", c.index.is_unique), ("label_90 in {0,1}", c.label_90.isin([0,1]).all()), ("days_to_second >= 1 when present", (c.days_to_second.dropna() >= 1).all())]
M["tests"] = [dict(name=n, passed=bool(p)) for n, p in tests]
# review mismatch evaluation against template truth
NEGM = r"broke me out|redness and irritation|Sticky texture|Did nothing for my skin|pump broke"; POSM = r"^Love this|^Great |Really happy|Gentle and hydrating|Lovely texture"
t_neg = rv.review_text.str.contains(NEGM, regex=True); t_pos = rv.review_text.str.contains(POSM, regex=True)
truth_mm = ((rv.rating >= 4) & t_neg) | ((rv.rating <= 2) & t_pos)
def prf(flag): tp = int((flag & truth_mm).sum()); return dict(flagged=int(flag.sum()), tp=tp, precision=tp/max(1,int(flag.sum())), recall=tp/max(1,int(truth_mm.sum())))
M["mismatch_eval"] = dict(truth=int(truth_mm.sum()), default=prf(rv.rating_text_mismatch), domain=prf(rv.rating_text_mismatch_domain))
es_truth = rv.review_text.str.contains("Me encanta este producto|No me gustó", regex=True)
M["lang_eval"] = dict(truth=int(es_truth.sum()), flagged=int((~rv.english & ~rv.text_empty).sum()), tp=int((es_truth & ~rv.english).sum()))
# outlier stress test: smaller, more realistic entry errors
def stress(mult, n=500, seed=1):
    g = np.random.default_rng(seed); d = ev[["price", "list_price", "category"]].copy(); idx = g.choice(len(d), n, replace=False)
    d.iloc[idx, 0] = d.price.iloc[idx] * mult; inj = np.zeros(len(d), bool); inj[idx] = True; out = {}
    z = (d.price - d.price.mean())/d.price.std(); q1, q3 = d.price.quantile([.25, .75])
    lp = np.log(d.price); med = lp.groupby(d.category).transform("median"); mad = (lp - med).abs().groupby(d.category).transform("median"); rz = 0.6745*(lp - med)/mad
    for nm, f in {"global z-score": z.abs() > 3, "global IQR fence": d.price > q3 + 1.5*(q3 - q1), "category robust z (MAD)": rz.abs() > 3.5, "ratio to list price > 2": (d.price/d.list_price) > 2}.items():
        f = f.to_numpy(); out[nm] = dict(recall=float((f & inj).sum()/inj.sum()), fp=int((f & ~inj).sum()))
    return out
M["stress"] = {str(m): stress(m) for m in [2.5, 5, 10, 100]}
ut = ut.set_index("user_id"); ut["true90"] = (ut.gap_days <= 90).astype(int)
truth_rate = ut.true90.mean()
ce = c[c.full_followup]
raw_pu = ev_raw[ev_raw.event_type == "purchase"].groupby("user_id").size()
naive = (raw_pu >= 2).mean()
b2 = c.label_90.mean(); full = ce.label_90.mean()
n = len(ce); se = np.sqrt(full*(1-full)/n)
agree = (ce.label_90 == ut.true90.reindex(ce.index)).mean()
M["repeat"] = dict(truth=truth_rate, naive_rows=naive, clean_no_elig=b2, clean_full=full, n_full=n, n_all=len(c), n_raw_buyers=len(raw_pu), se=se,
                   label_agreement=float(agree), buyers_true=len(ut))
# ---------------- outlier effect on features & skewness
f_raw = ev_raw.assign(t=pd.to_datetime(ev_raw.event_time, errors="coerce", utc=True))
p = f_raw[f_raw.event_type == "purchase"].dropna(subset=["t"]).copy(); p["day"] = p.t.dt.floor("D")
fd = p.groupby("user_id").day.min(); p = p.merge(fd.rename("fd"), left_on="user_id", right_index=True); p1 = p[p.day == p.fd]
medp = f_raw.groupby("product_id").price.median(); p1 = p1.assign(disc=(1 - p1.price/p1.product_id.map(medp)).clip(-5, 1))
raw_feat = pd.DataFrame({"basket_value": p1.groupby("user_id").price.sum(), "n_items": p1.groupby("user_id").size(), "discount_depth": p1.groupby("user_id").disc.mean()})
fc = p1.sort_values("t").groupby("user_id").category_code.first().fillna("missing")
raw_feat["replenishable"] = fc.map(lambda s: int(any(k in s for k in REPLENISHABLE)))
raw_feat["first_category"] = fc.str.split(".").str[-1]
vv = f_raw[f_raw.event_type == "view"].dropna(subset=["t"])[["user_id","t"]].merge(fd.rename("fd"), left_on="user_id", right_index=True)
vv = vv[(vv.t < vv.fd + pd.Timedelta(days=1)) & (vv.t >= vv.fd - pd.Timedelta(days=14))]
raw_feat["views_14d"] = vv.groupby("user_id").size(); raw_feat["views_14d"] = raw_feat.views_14d.fillna(0)
M["skew"] = dict(raw=float(skew(raw_feat.basket_value.dropna())), clean=float(skew(c.basket_value)), clean_log=float(skew(np.log1p(c.basket_value))),
                 raw_max=float(raw_feat.basket_value.max()), raw_min=float(raw_feat.basket_value.min()), clean_max=float(c.basket_value.max()))
# ---------------- downstream model experiment (time-based split)
idx = ce.index.intersection(raw_feat.index); y = ut.true90.reindex(idx)
split = pd.Timestamp("2019-11-10", tz="UTC"); trn = ce.loc[idx].first_day <= split; tst = ~trn
def make(X, kind):
    X = X.copy(); X["views_14d"] = np.log1p(X.views_14d)
    if kind == "clean": X["basket_value"] = np.log1p(X.basket_value)
    X = pd.get_dummies(X, columns=["first_category"], dtype=float); return X
Xc = make(ce.loc[idx, ["basket_value","n_items","discount_depth","replenishable","views_14d","first_category"]], "clean")
Xr = make(raw_feat.loc[idx, ["basket_value","n_items","discount_depth","replenishable","views_14d","first_category"]], "raw")
Xr = Xr.reindex(columns=Xc.columns, fill_value=0.0).fillna(0.0)
rng = np.random.default_rng(7); res = {}
def fit_eval(X, name, model):
    model.fit(X[trn], y[trn]); pr_ = model.predict_proba(X[tst])[:, 1]; return pr_
for nm, mk in [("logistic", lambda sc: make_pipeline(sc, LogisticRegression(max_iter=2000))), ("gbm", lambda sc: HistGradientBoostingClassifier(random_state=0))]:
    pc = fit_eval(Xc, "c", mk(RobustScaler() if nm=="logistic" else "passthrough") if nm=="logistic" else mk(None))
    prr = fit_eval(Xr, "r", mk(StandardScaler()) if nm=="logistic" else mk(None))
    yt = y[tst].to_numpy(); a_c, a_r = roc_auc_score(yt, pc), roc_auc_score(yt, prr); d = []
    for _ in range(300):
        i = rng.integers(0, len(yt), len(yt))
        if yt[i].min() == yt[i].max(): continue
        d.append(roc_auc_score(yt[i], pc[i]) - roc_auc_score(yt[i], prr[i]))
    res[nm] = dict(auc_clean=float(a_c), auc_raw=float(a_r), diff_lo=float(np.percentile(d, 2.5)), diff_hi=float(np.percentile(d, 97.5)))
naive_lab = (raw_pu.reindex(idx).fillna(0) >= 2).astype(int)
mn = make_pipeline(RobustScaler(), LogisticRegression(max_iter=2000)).fit(Xc[trn], naive_lab[trn])
auc_naive_label = float(roc_auc_score(y[tst], mn.predict_proba(Xc[tst])[:, 1]))
M["model"] = dict(auc_naive_label=auc_naive_label, naive_pos_rate=float(naive_lab[trn].mean()), res=res, n_train=int(trn.sum()), n_test=int(tst.sum()), pos_rate_test=float(y[tst].mean()), pos_rate_train=float(y[trn].mean()))
# leakage-safe scaling demo: fit scaler on train only
sc = RobustScaler().fit(Xc[trn][["basket_value", "views_14d"]]); M["scaler"] = dict(center=sc.center_.tolist(), scale=sc.scale_.tolist())
# ---------------- save outputs
ev.to_csv("cleaned/events_clean.csv", index=False); c.to_csv("cleaned/customers_clean.csv")
pr.drop(columns=["ingredient_list"]).to_csv("cleaned/products_clean.csv", index=False); rv.to_csv("cleaned/reviews_clean.csv", index=False)
pd.DataFrame(LOG).to_csv("cleaned/cleaning_log.csv", index=False)
M["sizes"] = dict(ev_clean=len(ev), cust=len(c), pr=len(pr), rv=len(rv)); M["total_seconds"] = round(time.time() - T0, 1)
json.dump(M, open("metrics.json", "w"), indent=1, default=float)
print(json.dumps({k: M[k] for k in ["dup","ts","brand","cat_recovery","brand_recovery","price_invalid","outlier_methods","bot_methods","typo","price_imputed","repeat","skew","model","stress","mismatch_eval","lang_eval","size","spf","ing","pprice","rv","lasted","ev_quarantine","bot_rows"]}, indent=1, default=float))
print([ (t["name"], t["passed"]) for t in M["tests"]]); print("sec", M["total_seconds"])
