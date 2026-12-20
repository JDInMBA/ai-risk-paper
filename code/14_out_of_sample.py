"""
14_out_of_sample.py
Holdout check on every trading day between the end of the estimation sample and the date the
paper was submitted: 6 November to 18 December 2026, thirty days the paper's estimates
never saw. The window contains the first frontier-lab listing (19 November 2026), the AI
sell-offs of 20 November, 4 December and 10 December, Oracle's second-quarter results of
14 December and the rebound in the AI complex over the final week.

Prices are downloaded once into data/prices_oos.csv and read from that file afterwards, so
the main results stay reproducible from data/prices.csv alone and this check is reproducible
from its own file. Yahoo re-adjusts historical closes for later splits and dividends, so
re-downloading the main sample would change published numbers; keeping the windows in
separate files avoids that.

A window this short cannot support the 5% tail used in Section 7.2, so the tail statistic here
is the mean return on the worst quartile of the AI index's days and the downside beta is
estimated on the days when the index was below its window median. The FLD-3 label is tested
by reshuffling it among the AI-complex firms, as in 05b_robustness.py.

Output: results/oos_by_group.csv, results/oos_worst_days.csv, results/oos_fld3_firms.csv
"""
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from common import *

OOS_START, OOS_END = "2026-11-06", "2026-12-18"   # first and last trading day of the holdout
DL_START, DL_END = "2026-11-04", "2026-12-19"     # 5 Nov close is the base for the 6 Nov return
QTAIL, NPERM = 0.25, 1999                         # the finest tail a window this short supports
LAB = "ANT"                                       # the lab that listed inside the window
OOS = DATA / "prices_oos.csv"


def fetch():
    """Download the holdout window once. Kept out of 01_download_data.py on purpose."""
    import yfinance as yf, time
    tickers = sorted({t for v in [CORE_AI, CONTROL, list(FLD)] for t in v} |
                     {"SPY", "QQQ", "^VIX", LAB})
    frames = []
    for i in range(0, len(tickers), 15):
        chunk = tickers[i:i+15]
        for attempt in range(4):
            try:
                d = yf.download(chunk, start=DL_START, end=DL_END, auto_adjust=True,
                                progress=False, threads=False)["Close"]
                frames.append(d); break
            except Exception as e:
                print("retry", chunk, e); time.sleep(5*(attempt+1))
        time.sleep(2)
    px = pd.concat(frames, axis=1)
    px = px.loc[:, ~px.columns.duplicated()]
    px.index.name = "date"
    px.to_csv(OOS)
    print("downloaded", px.shape, px.index.min().date(), px.index.max().date())


if not OOS.exists():
    fetch()

px = pd.read_csv(OOS, index_col=0, parse_dates=True).sort_index()
r = np.log(px[px["SPY"].notna()]).diff().loc[OOS_START:OOS_END]
assert len(r) == 30, f"holdout is {len(r)} trading days, expected 30"
KWORST = int(round(QTAIL * len(r)))

ai = r[CORE_AI].mean(axis=1, skipna=True)          # AI-complex index, as in common.py
ctl = r[CONTROL].mean(axis=1)
worst = ai.nsmallest(KWORST).sort_index().index    # the worst quartile of AI days
lo = ai < ai.median()                              # the ten lower days, for downside beta

firms = [t for t in FLD if t in r.columns and r[t].notna().sum() == len(r)]
assert set(FLD) - set(firms) == set(), f"no holdout prices for {set(FLD) - set(firms)}"

# ---------- firm level ----------
# Section 7.2's convention: when a firm is evaluated against the system it is removed from
# the index, so the two measures below are comparable with Table 7 rather than only internally.
def loo_index(x, t):
    return x[[c for c in CORE_AI if c != t]].mean(axis=1, skipna=True)


def tail_measures(x, t, q):
    """Mean return in the worst q of the leave-one-out index's days, and downside beta."""
    s = loo_index(x, t)
    cut = s.nsmallest(max(1, int(round(q * len(s))))).index
    low = s < s.median()
    return x.loc[cut, t].mean() * 100, float(np.polyfit(s[low], x[t][low], 1)[0])


Q = QTAIL
F = pd.DataFrame(index=firms)
F["fld"] = [FLD[t] for t in firms]
F["cum_ret"] = [(np.exp(r[t].sum()) - 1) * 100 for t in firms]
F[["worst_mean", "down_beta"]] = [tail_measures(r, t, Q) for t in firms]
F["worst_day"] = [r[t].min() * 100 for t in firms]
F.sort_values(["fld", "worst_mean"]).to_csv(OUT / "oos_fld3_firms.csv", index_label="ticker")

# ---------- group level, against the same statistics estimated in sample on P2 ----------
rP2 = period_slice(pd.read_csv(OUT / "returns.csv", index_col=0, parse_dates=True), "P2 backlog era")
I = pd.DataFrame([tail_measures(rP2, t, Q) for t in firms], index=firms,
                 columns=["worst_mean_P2", "down_beta_P2"]).join(F["fld"])
G = F.groupby("fld").agg(n_firms=("fld", "size"), cum_ret=("cum_ret", "mean"),
                         worst_mean=("worst_mean", "mean"), down_beta=("down_beta", "mean"),
                         worst_day=("worst_day", "mean"))
G = G.join(I.groupby("fld")[["worst_mean_P2", "down_beta_P2"]].mean())
G = G.sort_index(ascending=False)
G.to_csv(OUT / "oos_by_group.csv", index_label="fld")

# ---------- day by day, and how often FLD 3 was the weakest group ----------
D = pd.DataFrame({f"fld{g}": r[sorted(F.index[F.fld == g])].mean(axis=1) for g in [3, 2, 1, 0]})
D["ai_idx"] = ai; D["ctl_idx"] = ctl; D["spy"] = r["SPY"]; D["qqq"] = r["QQQ"]
D = (D * 100).round(4)
D["is_worst5"] = D.index.isin(worst)
D.to_csv(OUT / "oos_worst_days.csv", index_label="date")
cols = ["fld3", "fld2", "fld1", "fld0"]
weakest = (D.loc[worst, cols].idxmin(axis=1) == "fld3").sum()

# ---------- permutation test on the FLD-3 label, among the AI-complex firms ----------
aif = F.index[F.fld >= 1]
k = int((F.fld == 3).sum())
rng = np.random.default_rng(31)


def gap(pick, col):
    """Treated minus untreated mean, with the label on `pick` and the rest of the AI complex."""
    other = aif.difference(pick)
    return F.loc[pick, col].mean() - F.loc[other, col].mean()


perm = {}
for col in ["worst_mean", "down_beta"]:
    obs = gap(F.index[F.fld == 3], col)
    draws = np.array([gap(aif[rng.choice(len(aif), k, replace=False)], col) for _ in range(NPERM)])
    perm[col] = (obs, float((np.abs(draws) >= abs(obs)).mean()))

# Same test with the size and leverage controls of Table 10. Two of the five treated firms
# have no XBRL market cap or leverage (Cerebras, SoftBank), so this version rests on three.
C = pd.read_csv(OUT / "cross_section_P2.csv").set_index("ticker")[["logmcap", "lev"]]
W = F.join(C).loc[aif].dropna(subset=["logmcap", "lev", "worst_mean"])
kc = int((W.fld == 3).sum())


def coef(pick):
    X = np.column_stack([np.ones(len(W)), W.index.isin(pick).astype(float),
                         W.logmcap.values, W.lev.values])
    return float(np.linalg.pinv(X)[1] @ W.worst_mean.values)


obs_c = coef(W.index[W.fld == 3])
draws_c = np.array([coef(W.index[rng.choice(len(W), kc, replace=False)]) for _ in range(NPERM)])
perm["worst_mean|size,lev"] = (obs_c, float((np.abs(draws_c) >= abs(obs_c)).mean()))

bench = {b: (np.exp(r[b].sum()) - 1) * 100 for b in ["SPY", "QQQ"]}
bench["AI_IDX"] = (np.exp(ai.sum()) - 1) * 100
bench["CTL_IDX"] = (np.exp(ctl.sum()) - 1) * 100
rebound = D[cols].sum(axis=1).idxmax()

lab_ret = lab_beta = lab_first = np.nan; lab_days = 0
if LAB in px.columns and px[LAB].notna().sum() > 2:
    s = px[LAB].dropna()
    lab_days = len(s)
    lab_first, lab_ret = s.iloc[0], (s.iloc[-1] / s.iloc[0] - 1) * 100
    lr = np.log(s).diff().dropna()
    j = ai.index.intersection(lr.index)
    lab_beta = np.polyfit(ai[j], lr[j], 1)[0]

print(f"holdout {r.index[0].date()} to {r.index[-1].date()}, {len(r)} trading days")
print(f"worst {KWORST} AI days: {', '.join(d.strftime('%d %b') for d in worst)}")
print(G.round(2).to_string())
print("\nwindow cumulative (%): " + "  ".join(f"{b} {v:+.2f}" for b, v in bench.items()))
print(f"best AI day {rebound.date()}: FLD 3 {D.loc[rebound,'fld3']:+.2f}%, index {D.loc[rebound,'ai_idx']:+.2f}%")
print(f"\nFLD 3 was the weakest of the four groups on {weakest} of the {KWORST} worst AI days")
for col, (obs, p) in perm.items():
    print(f"permutation {col}: FLD-3 gap {obs:+.3f}, p = {p:.3f}")
print(f"{LAB}: {lab_days} days, first close {lab_first:.2f}, window end {lab_ret:+.1f}%, beta to AI index {lab_beta:.2f}")
print("\nday by day (%):"); print(D.to_string())
print("\nFLD-3 firms on the worst AI day:")
wd = D.loc[worst, cols].sum(axis=1).idxmin()
print(r.loc[wd, sorted(F.index[F.fld == 3])].mul(100).round(2).to_string(), f"  ({wd.date()})")

pd.DataFrame([dict(start=str(r.index[0].date()), end=str(r.index[-1].date()), n_days=len(r),
                   kworst=KWORST, fld3_weakest_of_worst=int(weakest),
                   perm_worst_mean_gap=perm["worst_mean"][0], perm_worst_mean_p=perm["worst_mean"][1],
                   perm_down_beta_gap=perm["down_beta"][0], perm_down_beta_p=perm["down_beta"][1],
                   perm_cond_gap=perm["worst_mean|size,lev"][0],
                   perm_cond_p=perm["worst_mean|size,lev"][1], perm_cond_treated=kc,
                   lab_ticker=LAB, lab_first_close=lab_first, lab_ret_pct=lab_ret,
                   lab_beta_ai=lab_beta, lab_days=lab_days, nperm=NPERM,
                   **{f"ret_{b.lower()}": v for b, v in bench.items()},
                   best_day=str(rebound.date()), best_day_fld3=D.loc[rebound, "fld3"],
                   )]).to_csv(OUT / "oos_summary.csv", index=False)
