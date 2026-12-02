"""Beauty & wellness data-cleaning pipeline (Week 3). Run: python pipeline.py"""
import re, html, json, time
import numpy as np, pandas as pd
from rapidfuzz import process, fuzz
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

WINDOW_START = pd.Timestamp("2019-10-01", tz="UTC"); WINDOW_END = pd.Timestamp("2020-03-01", tz="UTC")
EVENT_TYPES = ["view", "cart", "remove_from_cart", "purchase"]
REPLENISHABLE = ("cleanser", "moisturizer", "serum", "sunscreen", "toner")
ML_PER_DAY = {"cleanser": 3.0, "moisturizer": 1.0, "serum": 1.0, "sunscreen": 1.25, "toner": 4.0,
              "treatment": 0.5, "mask": 5.0, "gift": 3.0}          # assumptions from Week 2
LOG, M = [], {}

def log(dataset, step, issue, found, action, after=None):
    LOG.append(dict(dataset=dataset, step=step, issue=issue, found=int(found), action=action, after=None if after is None else int(after)))

# ------------------------------------------------------------------ EVENTS
def clean_events(raw, truth):
    t0 = time.time(); df = raw.copy(); df["_rid"] = np.arange(len(df)); n_raw = len(df)
    raw_cols = [c for c in raw.columns]
    # 1. schema contract
    need = {"event_time","event_type","product_id","category_id","category_code","brand","price","user_id","user_session"}
    assert need.issubset(df.columns), f"missing columns: {need - set(df.columns)}"
    M["ev_raw_rows"] = n_raw
    # 2. exact duplicates (checked on the raw strings, before any normalisation)
    dup = df.duplicated(subset=raw_cols, keep="first")
    tp = int((dup & truth.is_dupcopy.to_numpy()).sum())
    M["dup"] = dict(injected=int(truth.is_dupcopy.sum()), flagged=int(dup.sum()), tp=tp)
    log("events","dedupe","exact duplicate rows", dup.sum(), "drop, keep first", 0)
    df = df[~dup].copy()
    # 3. timestamps: strict format -> alternate format -> quarantine
    ts = pd.to_datetime(df.event_time, format="%Y-%m-%d %H:%M:%S UTC", errors="coerce", utc=True)
    alt_mask = ts.isna()
    alt = pd.to_datetime(df.event_time[alt_mask], format="%d/%m/%Y %H:%M", errors="coerce", utc=True)
    ts = ts.fillna(alt)
    M["ts"] = dict(alt_format_rows=int(alt_mask.sum()), recovered=int(alt.notna().sum()), unparseable=int(ts.isna().sum()))
    out_win = (ts < WINDOW_START) | (ts >= WINDOW_END)
    M["ts"]["out_of_window"] = int(out_win.sum())
    ts_bad_truth = truth.ts_bad.to_numpy()[df._rid.to_numpy()]
    M["ts"]["injected_bad"] = int(ts_bad_truth.sum()); M["ts"]["bad_caught"] = int((out_win.to_numpy() & ts_bad_truth).sum())
    log("events","timestamps","non-standard date format", alt_mask.sum(), "second parser (dd/mm/yyyy hh:mm), UTC", int(ts.isna().sum()))
    log("events","timestamps","sentinel / future dates (1970, 2030)", out_win.sum(), "quarantine (outside study window)", 0)
    df["event_time"] = ts; quarantine_ts = df[out_win | ts.isna()].copy(); df = df[~(out_win | ts.isna())].copy()
    # 4. event_type vocabulary
    et_raw = df.event_type.copy(); df["event_type"] = df.event_type.str.strip().str.lower()
    M["event_type_fixed"] = int((et_raw != df.event_type).sum()); assert df.event_type.isin(EVENT_TYPES).all()
    log("events","vocabulary","event_type case/whitespace variants", M["event_type_fixed"], "strip + lower, validate against allowed set", 0)
    # 5. brand standardisation (whitespace, case, fuzzy)
    b = df.brand.str.strip().str.replace(r"\s+", " ", regex=True)
    key = b.str.lower()
    canon = b.groupby(key).agg(lambda s: s.value_counts().index[0])
    b = key.map(canon)
    freq = b.value_counts(); fmap = {}
    for r, n_r in freq.items():                       # merge into a spelling that is >= 5x more common
        pool = freq[freq >= 5 * n_r].index.tolist()
        if pool:
            m = process.extractOne(r, pool, scorer=fuzz.ratio, score_cutoff=88)
            if m: fmap[r] = m[0]
    b = b.replace(fmap)
    M["brand"] = dict(distinct_before=int(raw.brand.nunique()), distinct_after=int(b.nunique()), fuzzy_merges=len(fmap))
    log("events","vocabulary","brand spelling/case variants", raw.brand.nunique() - b.nunique(), "strip, case-fold to modal form, fuzzy-match rare strings (RapidFuzz >= 88)", b.nunique())
    df["brand"] = b
    # 6. recover missing category/brand from sibling columns
    cat_by_id = df.dropna(subset=["category_code"]).groupby("category_id").category_code.agg(lambda s: s.mode().iat[0])
    miss_c = df.category_code.isna(); df.loc[miss_c, "category_code"] = df.loc[miss_c, "category_id"].map(cat_by_id)
    M["cat_recovery"] = dict(missing_before=int(miss_c.sum()), missing_after=int(df.category_code.isna().sum()))
    ok = df.loc[miss_c, "_rid"].map(lambda r: r)  # row ids for evaluation
    ct = truth.category_code_true.to_numpy()[df.loc[miss_c, "_rid"].to_numpy()]
    M["cat_recovery"]["accuracy"] = float((df.loc[miss_c, "category_code"].to_numpy() == ct).mean())
    log("events","missing","category_code missing", miss_c.sum(), "recover via category_id -> code lookup", df.category_code.isna().sum())
    brand_by_pid = df.dropna(subset=["brand"]).groupby("product_id").brand.agg(lambda s: s.mode().iat[0])
    miss_b = df.brand.isna(); df.loc[miss_b, "brand"] = df.loc[miss_b, "product_id"].map(brand_by_pid)
    bt = truth.brand_true.to_numpy()[df.loc[miss_b, "_rid"].to_numpy()]
    rec = df.loc[miss_b, "brand"].notna().to_numpy(); bt_has = pd.notna(bt)
    M["brand_recovery"] = dict(missing_before=int(miss_b.sum()), recovered=int(rec.sum()),
                               accuracy=float((df.loc[miss_b, "brand"].to_numpy()[rec & bt_has] == bt[rec & bt_has]).mean()))
    df["brand"] = df.brand.fillna("unknown"); df["brand_missing_flag"] = miss_b.to_numpy()
    M["brand_recovery"]["unknown_after"] = int((df.brand == "unknown").sum())
    log("events","missing","brand missing", miss_b.sum(), "recover via product_id -> brand lookup; remainder = 'unknown' + flag", (df.brand=="unknown").sum())
    df["category_code"] = df.category_code.fillna("unknown")
    df["category"] = df.category_code.str.split(".").str[-1]
    # 7. price validity, reference price, outliers
    p_raw = df.price.copy(); invalid = df.price.isna() | (df.price <= 0)
    M["price_invalid"] = dict(negative=int((df.price < 0).sum()), zero=int((df.price == 0).sum()))
    df.loc[invalid, "price"] = np.nan
    view_ok = df[(df.event_type == "view") & df.price.notna()]
    list_price = view_ok.groupby("product_id").price.median()
    df["list_price"] = df.product_id.map(list_price)
    ratio = df.price / df.list_price
    # outlier method comparison (all on rows with a positive price)
    pos = df.price.notna(); typo_t = truth.typo.to_numpy()[df._rid.to_numpy()]
    def score(flag, name):
        f = flag.fillna(False).to_numpy() if hasattr(flag, "fillna") else flag
        M.setdefault("outlier_methods", {})[name] = dict(flagged=int(f.sum()), tp=int((f & typo_t).sum()), fp=int((f & ~typo_t).sum()))
    z = (df.price - df.price[pos].mean()) / df.price[pos].std(); score(z.abs() > 3, "global z-score |z|>3")
    q1, q3 = df.price[pos].quantile([.25, .75]); score((df.price > q3 + 1.5*(q3-q1)), "global IQR fence (1.5xIQR)")
    lp = np.log(df.price); g = lp.groupby(df.category); med = g.transform("median"); mad = (lp - med).abs().groupby(df.category).transform("median")
    rz = 0.6745*(lp - med)/mad; score(rz.abs() > 3.5, "within-category robust z (MAD) > 3.5")
    score(ratio > 2, "product-relative ratio > 2 (chosen)")
    typo = (ratio > 2).fillna(False)
    df.loc[typo, "price"] = np.nan
    M["typo"] = dict(injected=int(typo_t.sum()), flagged=int(typo.sum()))
    log("events","outliers","price entry errors (x100)", typo.sum(), "ratio to product list price > 2 -> set missing, re-impute", 0)
    log("events","invalid","non-positive prices", invalid.sum(), "set missing, re-impute from product list price (flag kept)", 0)
    df["price_imputed"] = df.price.isna(); to_fill = df.price.isna()
    df.loc[to_fill, "price"] = df.loc[to_fill, "list_price"]
    pt = truth.price_true.to_numpy()[df._rid.to_numpy()]
    M["price_imputed"] = dict(n=int(to_fill.sum()), still_missing=int(df.price.isna().sum()),
        mae=float(np.nanmean(np.abs(df.loc[to_fill, "price"].to_numpy() - pt[to_fill.to_numpy()]))))
    df["price"] = df.price.fillna(df.groupby("category").price.transform("median"))
    # 8. bot / non-human traffic
    df = df.sort_values(["user_id", "event_time"]); gap = df.groupby("user_id").event_time.diff().dt.total_seconds()
    u = pd.DataFrame({"n": df.groupby("user_id").size(), "med_gap": gap.groupby(df.user_id).median()})
    bot_t = truth.bot.to_numpy()[df._rid.to_numpy()]; ubot = pd.Series(bot_t, index=df.user_id.to_numpy()).groupby(level=0).max()
    def uscore(flag, name):
        f = flag.reindex(ubot.index).fillna(False)
        M.setdefault("bot_methods", {})[name] = dict(flagged=int(f.sum()), tp=int((f & ubot).sum()), fp=int((f & ~ubot).sum()), injected=int(ubot.sum()))
    q1, q3 = u.n.quantile([.25, .75]); uscore(u.n > q3 + 3*(q3-q1), "Tukey far-out fence on events/user")
    uscore(u.n > u.n.quantile(.999), "99.9th percentile of events/user")
    bots = (u.n >= 200) & (u.med_gap < 3); uscore(bots, "events >= 200 and median gap < 3s (chosen)")
    bot_ids = bots[bots].index; is_bot = df.user_id.isin(bot_ids)
    log("events","outliers","automated / bot traffic (users)", len(bot_ids), "quarantine all events of the user", 0)
    M["bot_rows"] = int(is_bot.sum()); quarantine_bots = df[is_bot].copy(); df = df[~is_bot].copy()
    # 9. sessions: rebuild missing ids with a 30-minute inactivity rule
    df = df.sort_values(["user_id", "event_time"]); g = df.groupby("user_id").event_time.diff().dt.total_seconds()
    new = (g.isna() | (g > 1800)); sid = df.user_id.astype(str) + "-" + new.groupby(df.user_id).cumsum().astype(str)
    miss_s = df.user_session.isna(); df.loc[miss_s, "user_session"] = sid[miss_s]
    log("events","missing","user_session missing", miss_s.sum(), "rebuild: new session after 30 min inactivity", df.user_session.isna().sum())
    df = df.sort_values("event_time")
    M["ev_clean_rows"] = len(df); M["ev_quarantine"] = dict(timestamp=len(quarantine_ts), bots=len(quarantine_bots), duplicates=int(dup.sum()))
    M["ev_seconds"] = round(time.time() - t0, 2)
    keep = ["event_time","event_type","product_id","category","category_code","brand","brand_missing_flag","price","price_imputed","list_price","user_id","user_session","_rid"]
    return df[keep].reset_index(drop=True), is_bot, bot_ids

def run_tests_events(df):
    T = []
    def chk(name, cond): T.append((name, bool(cond)))
    chk("no exact duplicate rows", not df.drop(columns=["_rid"]).duplicated().any())
    chk("event_type in allowed set", df.event_type.isin(EVENT_TYPES).all())
    chk("all prices > 0", (df.price > 0).all())
    chk("timestamps inside study window", ((df.event_time >= WINDOW_START) & (df.event_time < WINDOW_END)).all())
    chk("no missing brand or category", df.brand.notna().all() and df.category.notna().all())
    chk("no missing user_session", df.user_session.notna().all())
    chk("no price above 2x product list price", (df.price/df.list_price <= 2).all())
    return T

# ------------------------------------------------------------------ CUSTOMERS
def build_customers(ev):
    pu = ev[ev.event_type == "purchase"].copy(); pu["day"] = pu.event_time.dt.floor("D")
    od = pu[["user_id", "day"]].drop_duplicates().sort_values(["user_id", "day"]); od["k"] = od.groupby("user_id").cumcount()
    first_day = od[od.k == 0].set_index("user_id").day.rename("first_day")
    c = pd.DataFrame(first_day); c["n_order_days"] = od.groupby("user_id").size()
    c["second_day"] = od[od.k == 1].set_index("user_id").day
    c["days_to_second"] = (c.second_day - c.first_day).dt.days
    c["followup_days"] = (WINDOW_END - c.first_day).dt.days
    c["label_90"] = (c.days_to_second <= 90).astype(int)
    c["full_followup"] = c.followup_days >= 90
    f = pu.merge(first_day, left_on="user_id", right_index=True); f = f[f.day == f.first_day]
    top = f.sort_values("price", ascending=False).groupby("user_id").first()
    c["first_category"] = top.category; c["replenishable"] = top.category.isin(REPLENISHABLE).astype(int)
    c["n_items"] = f.groupby("user_id").size(); c["basket_value"] = f.groupby("user_id").price.sum()
    c["discount_depth"] = (1 - (f.price / f.list_price)).clip(0, 1).groupby(f.user_id).mean()
    vw = ev[ev.event_type == "view"][["user_id", "event_time"]].merge(first_day, left_on="user_id", right_index=True)
    vw = vw[(vw.event_time < vw.first_day + pd.Timedelta(days=1)) & (vw.event_time >= vw.first_day - pd.Timedelta(days=14))]
    c["views_14d"] = vw.groupby("user_id").size(); c["views_14d"] = c.views_14d.fillna(0)
    return c

# ------------------------------------------------------------------ PRODUCTS
OZ = 29.5735
def parse_size(s):
    """-> (volume_ml, pack_count, estimated_flag). Handles '1.7 oz/ 50 mL', '3 x 15 mL', '50ml', '1.7 oz', '75 g'."""
    if not isinstance(s, str): return (np.nan, np.nan, False)
    t = s.lower().replace("fl.", "fl").strip()
    m = re.search(r"(\d+)\s*x\s*(\d+(?:\.\d+)?)\s*ml", t)
    if m: return (float(m[1])*float(m[2]), int(m[1]), False)
    m = re.search(r"(\d+(?:\.\d+)?)\s*ml", t)
    if m: return (float(m[1]), 1, False)
    m = re.search(r"(\d+(?:\.\d+)?)\s*g\b", t)
    if m: return (float(m[1]), 1, True)           # density ~1 g/mL assumed
    m = re.search(r"(\d+(?:\.\d+)?)\s*(?:fl\s*)?oz", t)
    if m: return (float(m[1])*OZ, 1, True)
    return (np.nan, np.nan, False)
SYN = {"aqua":"water","eau":"water","aqua/water/eau":"water","parfum (fragrance)":"fragrance","parfum":"fragrance",
       "vitamin c":"ascorbic acid","l-ascorbic acid":"ascorbic acid","vitamin e":"tocopherol","vitamin b3":"niacinamide",
       "glycerine":"glycerin","hyaluronic acid":"sodium hyaluronate"}
def norm_ingredients(s):
    if not isinstance(s, str): return []
    toks = [t.strip().strip(".").lower() for t in s.split(",")]
    out = []
    for t in toks:
        t = SYN.get(t, t)
        if t and t not in out: out.append(t)
    return out
def clean_products(raw, truth):
    df = raw.copy(); n0 = len(df)
    dups = df.duplicated(subset="product_id", keep="first").sum(); df = df.drop_duplicates("product_id", keep="first").copy()
    log("products","dedupe","re-scraped duplicate product rows", dups, "drop on product_id", 0)
    ps = df["size"].map(parse_size); df["size_ml"] = ps.map(lambda x: x[0]); df["pack_count"] = ps.map(lambda x: x[1]); df["size_estimated"] = ps.map(lambda x: x[2])
    tr = truth.set_index("product_id").size_ml; t_ml = df.product_id.map(tr)
    parsed = df.size_ml.notna(); err = (df.size_ml - t_ml).abs()
    M["size"] = dict(rows=len(df), had_text=int(df["size"].notna().sum()), parsed=int(parsed.sum()), unparsed_text=int((df["size"].notna() & ~parsed).sum()),
                     accurate=float((err[parsed] <= 2).mean()), estimated_flag=int(df.size_estimated.sum()))
    df["category"] = df.category_code.str.split(".").str[-1]
    med = df.groupby("category").size_ml.transform("median"); miss = df.size_ml.isna()
    M["size"]["mae_imputed"] = float((med[miss] - t_ml[miss]).abs().mean()); M["size"]["imputed"] = int(miss.sum())
    df["size_ml_filled"] = df.size_ml.fillna(med); df["size_imputed"] = miss
    log("products","parse","free-text size strings", df["size"].notna().sum(), "regex parser -> ml (oz, g, multipacks handled)", M["size"]["unparsed_text"])
    log("products","missing","size missing or 'N/A'", miss.sum(), "category median + imputed flag (never silently)", 0)
    df["spf"] = df.product_name.str.extract(r"SPF\s?(\d{1,3})", expand=False, flags=re.I).astype(float)
    M["spf"] = dict(sunscreens=int((df.category == "sunscreen").sum()), spf_found=int(df.loc[df.category == "sunscreen", "spf"].notna().sum()))
    toks = df.ingredients.map(lambda s: [t.strip().strip(".").lower() for t in s.split(",")] if isinstance(s, str) else [])
    ntok = df.ingredients.map(norm_ingredients)
    M["ing"] = dict(vocab_before=len({t for l in toks for t in l}), vocab_after=len({t for l in ntok for t in l}), missing=int(df.ingredients.isna().sum()))
    df["ingredient_list"] = ntok
    for k in ("niacinamide", "retinol", "salicylic acid", "fragrance", "alcohol denat"): df[f"has_{k.replace(' ','_')}"] = ntok.map(lambda l, k=k: int(k in l))
    pm = df.price_usd.isna(); tp = df.product_id.map(truth.set_index("product_id").list_price)
    fill = df.groupby(["category", "brand_name"]).price_usd.transform("median").fillna(df.groupby("category").price_usd.transform("median"))
    M["pprice"] = dict(missing=int(pm.sum()), mae=float((fill[pm] - tp[pm]).abs().mean()))
    df["price_imputed"] = pm; df["price_usd"] = df.price_usd.fillna(fill)
    df["rating_missing"] = df.rating.isna()
    df["ml_per_day"] = df.category.map(lambda c: ML_PER_DAY.get(c.replace("moisturiser","moisturizer"), np.nan))
    df["supply_days"] = (df.size_ml_filled / df.ml_per_day)
    M["pr_rows"] = dict(raw=n0, clean=len(df))
    return df.drop(columns=["size"])

# ------------------------------------------------------------------ REVIEWS
SK = {"combo":"combination","combination":"combination","dry":"dry","dry skin":"dry","oily":"oily","normal":"normal"}
TONES = ["porcelain","fair","light","lightmedium","medium","mediumtan","tan","olive","deep","dark","ebony"]
EN = set("the and is it to of my this for was with i not but so in on that are very all at about had have will after one me nothing expected more".split())
ES = set("el la los las de que y en un una es muy mi se por con para este esta está no pegajoso suave piel producto encanta gustó".split())
vader = SentimentIntensityAnalyzer()
vader_dom = SentimentIntensityAnalyzer()
vader_dom.lexicon.update({"irritation": -2.2, "redness": -2.0, "breakout": -2.2, "breakouts": -2.2, "broke": -1.8, "sticky": -1.6, "greasy": -1.6,
    "pilling": -1.5, "clogged": -2.0, "stinging": -2.2, "burning": -2.4, "hydrating": 1.8, "smooth": 1.6, "gentle": 1.6,
    "absorbs": 1.4, "glowing": 2.0, "soothing": 1.8, "repurchase": 2.0, "waste": -2.0})
def clean_reviews(raw, products):
    df = raw.copy(); n0 = len(df)
    ex = df.duplicated(keep="first").sum(); df = df.drop_duplicates(keep="first").copy()
    log("reviews","dedupe","exact duplicate reviews", ex, "drop, keep first", 0)
    r = df.rating; bad = r.notna() & ~r.between(1, 5)
    M["rv"] = dict(raw=n0, rating_out_of_range=int(bad.sum()), rating_missing_before=int(r.isna().sum()))
    df.loc[bad, "rating"] = np.nan; M["rv"]["rating_missing_after"] = int(df.rating.isna().sum())
    log("reviews","invalid","ratings outside 1-5", bad.sum(), "set missing (not clipped: 0 or 6 is not a real star rating)", 0)
    st = df.skin_type.astype("string").str.strip().str.lower().map(SK); M["rv"]["skin_variants_before"] = int(df.skin_type.nunique())
    df["skin_type"] = st.fillna("unknown"); M["rv"]["skin_levels_after"] = int(df.skin_type.nunique())
    log("reviews","vocabulary","skin_type spellings", M["rv"]["skin_variants_before"] - M["rv"]["skin_levels_after"], "case-fold + dictionary map; unknown = explicit level", df.skin_type.nunique())
    tk = df.skin_tone.astype("string").str.lower().str.replace(r"[^a-z]", "", regex=True)
    M["rv"]["tone_variants_before"] = int(df.skin_tone.nunique()); df["skin_tone_ord"] = tk.map({t: i for i, t in enumerate(TONES)})
    df["skin_tone"] = tk.where(tk.isin(TONES), "unknown"); M["rv"]["tone_levels_after"] = int(df.skin_tone.nunique())
    d = pd.to_datetime(df.submission_time, format="%Y-%m-%d", errors="coerce"); d2 = pd.to_datetime(df.submission_time[d.isna()], format="%m/%d/%y", errors="coerce")
    M["rv"]["date_alt"] = int(d.isna().sum()); df["submission_time"] = d.fillna(d2); M["rv"]["date_unparsed"] = int(df.submission_time.isna().sum())
    t = df.review_text.fillna("").map(lambda s: re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", html.unescape(s))).strip())
    M["rv"]["text_changed"] = int((t != df.review_text.fillna("")).sum()); df["review_text"] = t
    df["has_emoji"] = t.map(lambda s: bool(re.search(r"[\U0001F300-\U0001FAFF]", s)))
    df["text_empty"] = t.str.len() == 0
    def is_en(s):
        w = re.findall(r"[a-záéíóúñ']+", s.lower()); return (len(w) == 0) or (sum(x in EN for x in w) >= sum(x in ES for x in w))
    df["english"] = t.map(is_en)
    M["rv"]["empty"] = int(df.text_empty.sum()); M["rv"]["non_english"] = int((~df.english & ~df.text_empty).sum())
    near = df.assign(k=t.str.lower().str.replace(r"[^a-z0-9 ]", "", regex=True)).duplicated(subset=["author_id", "product_id", "k"], keep="first") & ~df.text_empty
    M["rv"]["near_dups"] = int(near.sum()); df = df[~near].copy()
    comp = df.review_text.map(lambda s: vader.polarity_scores(s)["compound"] if s else np.nan)
    df["sentiment"] = comp
    comp2 = df.review_text.map(lambda s: vader_dom.polarity_scores(s)["compound"] if s else np.nan); df["sentiment_domain"] = comp2
    df["rating_text_mismatch"] = ((df.rating >= 4) & (comp <= -0.4)) | ((df.rating <= 2) & (comp >= 0.4))
    df["rating_text_mismatch_domain"] = ((df.rating >= 4) & (comp2 <= -0.4)) | ((df.rating <= 2) & (comp2 >= 0.4))
    M["rv"]["mismatch"] = int(df.rating_text_mismatch.sum()); M["rv"]["mismatch_domain"] = int(df.rating_text_mismatch_domain.sum())
    df["is_recommended_missing"] = df.is_recommended.isna()
    m = df.review_text.str.extract(r"lasted(?: me)?(?: about| around)? (\d+) (week|month)", flags=re.I)
    df["lasted_days"] = m[0].astype(float) * m[1].str.lower().map({"week": 7, "month": 30})
    M["rv"]["lasted_mentions"] = int(df.lasted_days.notna().sum())
    df = df.merge(products[["product_id", "category"]], on="product_id", how="left")
    M["rv"]["clean"] = len(df)
    return df
