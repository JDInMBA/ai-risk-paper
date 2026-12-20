"""
Check the numbers quoted in the manuscript prose against results/.

Tables and figures are filled from results/ when the manuscript is built, so they
cannot drift. Sentences are written by hand and can. This recomputes the quantities
the prose quotes and reports whether the manuscript still contains them.

    python code/check_prose_numbers.py
"""
import re, sys
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
MS = ROOT / "drafts" / "02_Financial_Innovation" / "Manuscript_Financial_Innovation.md"
if not MS.exists():
    sys.exit(f"build the manuscript first: {MS} not found")
TEXT = MS.read_text().split("# References")[0]

checks, failed = [], 0
def want(label, snippet, value=None):
    """Assert the prose contains `snippet`, which was computed from results/."""
    global failed
    hit = snippet in TEXT
    failed += not hit
    checks.append((hit, label, snippet if value is None else f"{snippet}   (from results: {value})"))

csv = lambda n, **kw: pd.read_csv(OUT / n, **kw)

# tail measures by FLD
tb = csv("audit_tail_beta_with_intercepts.csv")
row = tb[(tb.period == "P2 backlog era") & tb.term.str.startswith("mean tail-day")].note.iloc[0]
f3, f1, f2, f0 = [float(x) for x in row.split(" / ")]
want("mean tail-day return, FLD 3", f"{abs(f3):.1f}%", f3)
want("mean tail-day return, FLD 2", f"{abs(f2):.1f}%", f2)

# connectedness
dy = csv("dy_static_by_period.csv", index_col=0)["total"]
want("connectedness P0", f"{dy.iloc[0]:.0f}%", dy.iloc[0])
want("connectedness P2", f"{dy.iloc[-1]:.0f}%", dy.iloc[-1])

# VaR backtests at 95%
vb = csv("var_backtests.csv")
b = vb[(vb.portfolio == "FLD3_basket") & (vb.level == 95)].rate * 100
want("FLD-3 basket 95% exceedance range, low", f"{b.min():.1f}%", b.min())
want("FLD-3 basket 95% exceedance range, high", f"{b.max():.1f}%", b.max())

# placebo and random baskets
pv = csv("placebo_var_backtests.csv")
fails = pv[pv.level == 95].groupby("portfolio").fail.sum()
m = [p for p in fails.index if p.startswith("PLACEBO matched")][0]
want("matched placebo rejections at 95%", f"{int(fails[m])} of 5")
rs = csv("placebo_random_summary.csv").set_index("model")
want("FLD-3 percentile among random baskets", f"{rs.loc['HS 95%','percentile_of_fld3']:.0f}rd percentile",
     rs.loc["HS 95%", "percentile_of_fld3"])

# permutation p-values
rb = csv("cs_robustness.csv")
perm = rb[rb["drop"].str.startswith("PERM")].set_index("spec")["t"]
for spec, lab in (("MES", "MES"), ("ES5", "ES"), ("LTD", "tail dependence")):
    want(f"permutation p, {lab}", f"{perm[spec]:.3f}", perm[spec])

# design-based power of that test
pw = csv("cs_power.csv").set_index("spec")
want("permutation test size", f"{pw.loc['MES','size_at_null']:.3f}", pw.loc["MES", "size_at_null"])
for col, lab in (("power_4", "MES power at 4 points"), ("power_3", "MES power at 3 points"),
                 ("power_2", "MES power at 2 points")):
    want(lab, f"{pw.loc['MES', col]*100:.0f}%", pw.loc["MES", col])
want("LTD power at 0.3", f"{pw.loc['LTD','power_0.3']*100:.0f}%", pw.loc["LTD", "power_0.3"])
want("LTD power at 0.2", f"{pw.loc['LTD','power_0.2']*100:.0f}%", pw.loc["LTD", "power_0.2"])

# machine learning
for h in (1, 5, 10):
    mm = csv(f"ml_metrics_h{h}.csv")
    mm = mm[mm["sample"].str.startswith("All")]
    if h == 1:
        for model in ("Logit (vol only)", "Logit (all)", "Random forest", "LightGBM (all)",
                      "LightGBM (no AI/lab features)"):
            v = mm[mm.model == model].AUC.iloc[0]
            want(f"h=1 AUC, {model}", f"{v:.3f}", v)
sd = csv("ml_stress_day_results.csv")
sd = sd[(sd.split == "Train P0-P1 / Test P2") & (sd.features == "market-only")]
want("stress-day logit AUC", f"{sd[sd.model=='logit'].AUC.iloc[0]:.3f}")
want("stress-day LightGBM AUC", f"{sd[sd.model=='lgbm'].AUC.iloc[0]:.3f}")

# commitment stress
st = csv("stress_results.csv")
ex = st[(st.margin == 0.30) & (st.case == "base") & (st.scenario == "Extreme")].set_index("ticker")["loss_pct_mcap"]
trio = ex.reindex(["ORCL", "CRWV", "CBRS"])
want("extreme-scenario loss, low end", f"{trio.min():.0f}%", trio.min())
want("extreme-scenario loss, high end", f"{trio.max():.0f}%", trio.max())

# holdout window, Section 7.10
og = csv("oos_by_group.csv").set_index("fld")
os_ = csv("oos_summary.csv").iloc[0]
for g in (3, 2, 1, 0):
    want(f"holdout tail-day return, FLD {g}", f"{abs(og.loc[g,'worst_mean']):.2f}%", og.loc[g, "worst_mean"])
    want(f"holdout downside beta, FLD {g}", f"{og.loc[g,'down_beta']:.2f}", og.loc[g, "down_beta"])
    want(f"in-sample tail-day return, FLD {g}", f"{abs(og.loc[g,'worst_mean_P2']):.2f}%", og.loc[g, "worst_mean_P2"])
    want(f"in-sample downside beta, FLD {g}", f"{og.loc[g,'down_beta_P2']:.2f}", og.loc[g, "down_beta_P2"])
want("holdout FLD-3 cumulative return", f"returned {og.loc[3,'cum_ret']:.1f}%", og.loc[3, "cum_ret"])
want("holdout FLD-2 cumulative return", f"{abs(og.loc[2,'cum_ret']):.2f}%", og.loc[2, "cum_ret"])
want("holdout FLD-1 cumulative return", f"{og.loc[1,'cum_ret']:.1f}%", og.loc[1, "cum_ret"])
want("holdout downside-beta gap p", f"(p = {os_.perm_down_beta_p:.3f})", os_.perm_down_beta_p)
want("holdout Nasdaq-100 ETF return", f"ETF gained {os_.ret_qqq:.1f}%", os_.ret_qqq)
want("holdout S&P 500 ETF return", f"{abs(os_.ret_spy):.2f}%", os_.ret_spy)
want("holdout length", f"{os_.n_days:.0f} trading days", os_.n_days)
want("holdout tail-day count", "eight worst days", os_.kworst)
want("lab trading days", f"first {('twenty-one' if os_.lab_days == 21 else os_.lab_days)} trading days", os_.lab_days)
assert og.cum_ret.idxmax() == 3, \
    "prose says FLD 3 led the window; results disagree"
assert os_.fld3_weakest_of_worst == os_.kworst, \
    "prose says FLD 3 was weakest on every one of the worst days; results disagree"
assert os_.perm_worst_mean_p > 0.05 >= os_.perm_cond_p and os_.perm_down_beta_p <= 0.05, \
    "prose says the unconditional tail test clears 10% but not 5% while the conditional and beta tests clear 5%; results disagree"
want("holdout permutation gap", f"{abs(os_.perm_worst_mean_gap):.2f} percentage points", os_.perm_worst_mean_gap)
want("holdout permutation p", f"(p = {os_.perm_worst_mean_p:.3f})", os_.perm_worst_mean_p)
want("holdout conditional gap", f"{abs(os_.perm_cond_gap):.2f} points", os_.perm_cond_gap)
want("holdout conditional p", f"(p = {os_.perm_cond_p:.3f})", os_.perm_cond_p)
want("lab first close", f"${os_.lab_first_close:.2f}", os_.lab_first_close)
want("lab return over holdout", f"{os_.lab_ret_pct:.1f}%", os_.lab_ret_pct)
want("lab beta to AI index", f"beta to the AI index was {os_.lab_beta_ai:.2f}", os_.lab_beta_ai)
want("best AI day, FLD 3", f"group {os_.best_day_fld3:.1f}%", os_.best_day_fld3)
want("lab return over holdout, sign", f"{os_.lab_ret_pct:.1f}% above its first close", os_.lab_ret_pct)

# report
for hit, label, detail in checks:
    print(f"[{'PASS ' if hit else 'CHECK'}] {label}: {detail}")
print(f"\n{len(checks) - failed} of {len(checks)} quoted values found in the prose")
print("PROSE MATCHES RESULTS" if not failed else "CHECK THE LINES ABOVE")
