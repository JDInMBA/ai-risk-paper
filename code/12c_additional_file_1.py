"""
12c_additional_file_1.py
Builds Additional file 1, the data-sources document: every dataset used in the paper
with the URL it was downloaded from. Price and SEC tables are generated from the same
universe the pipeline runs on, so they cannot drift from the code.
Output: drafts/02_Financial_Innovation/Additional_file_1_Data_sources.pdf
"""
import json, subprocess, sys
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA, DR = ROOT / "data", ROOT / "drafts"
OUTDIR = DR / "02_Financial_Innovation"
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import FLD

PRICE_DATE = "5 November 2026"
SEC_DATE = "18 November 2026"
SAMPLE = "4 January 2021 to 5 November 2026"

# universe straight from the download script
_u = Path(__file__).with_name("01_download_data.py").read_text()
UNIVERSE = eval("{" + _u.split("UNIVERSE = {", 1)[1].split("\n}", 1)[0] + "\n}")
GROUPS = {t: g for g, v in UNIVERSE.items() for t in v}
_firms = {t for g, v in UNIVERSE.items() if g != "etf" for t in v}
assert _firms == set(FLD), f"universe parse incomplete: {_firms ^ set(FLD)}"   # fail loudly, not short

FRED_NOTES = {
    "DGS10":        ("10-year Treasury constant-maturity yield", "Yes (state variable, ML feature)"),
    "DGS2":         ("2-year Treasury yield", "Yes (term spread; Merton risk-free rate)"),
    "BAMLH0A0HYM2": ("ICE BofA US High Yield OAS", "No (downloaded only)"),
    "BAMLC0A0CM":   ("ICE BofA US Corporate (IG) OAS", "No"),
    "BAMLC0A4CBBB": ("ICE BofA BBB US Corporate OAS", "No"),
    "VIXCLS":       ("CBOE VIX (FRED copy)", "No (VIX taken from Yahoo ^VIX)"),
    "NFCI":         ("Chicago Fed National Financial Conditions Index", "No"),
}


def esc(s):
    return str(s).replace("|", "\\|")


def prices_table():
    rows = ["| Ticker | Group | Yahoo Finance history page |", "|:--|:--|:--|"]
    for t in sorted(GROUPS, key=lambda x: (list(UNIVERSE).index(GROUPS[x]), x)):
        q = t.replace("^", "%5E")
        rows.append(f"| {esc(t)} | {GROUPS[t]} | https://finance.yahoo.com/quote/{q}/history/ |")
    return "\n".join(rows)


def fred_table():
    rows = ["| Series | Description | Used in models | Link |", "|:--|:--|:--|:--|"]
    for sid, (desc, used) in FRED_NOTES.items():
        rows.append(f"| {sid} | {desc} | {used} | https://fred.stlouisfed.org/series/{sid} |")
    return "\n".join(rows)


def sec_table():
    tick = json.load(open(DATA / "company_tickers.json"))
    cik = {v["ticker"]: (str(v["cik_str"]).zfill(10), v["title"]) for v in tick.values()}
    facts = pd.read_csv(DATA / "sec_facts_long.csv")
    col = [c for c in facts.columns if c.lower() in ("ticker", "tic", "symbol")][0]
    have = set(facts[col].unique())
    rows = ["| Ticker | SEC registrant | XBRL company-facts URL |", "|:--|:--|:--|"]
    listed, skipped = 0, []
    for t in sorted(FLD):
        if t not in cik:
            skipped.append(t); continue
        c, title = cik[t]
        if t not in have:
            skipped.append(t); continue
        rows.append(f"| {esc(t)} | {esc(title)} | https://data.sec.gov/api/xbrl/companyfacts/CIK{c}.json |")
        listed += 1
    return "\n".join(rows), listed, skipped


# sections not derived from a dataset
FILINGS = """| Document | Used for | Link |
|:--|:--|:--|
| Anthropic, PBC Form S-1/A (filed 2 Nov 2026) | Revenue, cash, $895.4bn committed spend, take-or-pay terms (Google, Amazon, Microsoft), Broadcom lease, RPO $13.8bn (Tables 2, 3; Figure 12) | https://www.sec.gov/Archives/edgar/data/2130357/000162828026068676/0001628280-26-068676-index.htm |
| Anthropic S-1/A main document | Text extracted to data/raw_sec/anthropic_s1a.txt | https://www.sec.gov/Archives/edgar/data/2130357/000162828026068676/anthropicpbc-sx1ax1.htm |
| Anthropic, PBC Form S-1 (filed 26 Oct 2026) | Filing date and timeline | https://www.sec.gov/Archives/edgar/data/2130357/000162828026067168/0001628280-26-067168-index.htm |
| Anthropic filing list | All filings | https://www.sec.gov/cgi-bin/browse-edgar?action=getcompany&CIK=0002130357 |
| Cerebras Systems 10-Q (quarter to 30 Jun 2026) | Shares outstanding (market value), OpenAI agreement, RPO $25.4bn, OpenAI loan and warrant | https://www.sec.gov/Archives/edgar/data/2021728/000162828026056357/cbrs-20260630.htm |
| ExxonMobil Holdings Corp filing list | Explains the 2026 change of SEC filer | https://www.sec.gov/cgi-bin/browse-edgar?action=getcompany&CIK=0002115436 |"""

ANNOUNCEMENTS = """| Item | Date | Link |
|:--|:--|:--|
| Stargate Project announced (OpenAI, SoftBank, Oracle, MGX) | 21 Jan 2025 | https://openai.com/index/announcing-the-stargate-project/ |
| DeepSeek sell-off: Nvidia -17%, about $589bn lost | 27 Jan 2025 | https://www.bloomberg.com/news/articles/2025-01-27/asml-sinks-as-china-ai-startup-triggers-panic-in-tech-stocks |
| Oracle Q1 FY2026 results: RPO $455bn | 9 Sep 2025 | https://investor.oracle.com/investor-news/news-details/2025/Oracle-Announces-Fiscal-Year-2026-First-Quarter-Financial-Results/default.aspx |
| Nvidia-OpenAI letter of intent: 10 GW, up to $100bn | 22 Sep 2025 | https://investor.nvidia.com/news/press-release-details/2025/OpenAI-and-NVIDIA-Announce-Strategic-Partnership-to-Deploy-10-Gigawatts-of-NVIDIA-Systems/default.aspx |
| CoreWeave-OpenAI contracts up to $22.4bn in total | 25 Sep 2025 | https://www.coreweave.com/news/coreweave-expands-agreement-with-openai-by-up-to-6-5b |
| AMD-OpenAI 6 GW agreement with warrant | 6 Oct 2025 | https://newsroom.amd.com/news/amd-and-openai-announce-strategic-partnership-to-d/ |
| Broadcom-OpenAI 10 GW custom accelerators | 13 Oct 2025 | https://openai.com/index/openai-and-broadcom-announce-strategic-collaboration/ |
| Microsoft-OpenAI restructuring: about 27% stake, $250bn Azure commitment | 28 Oct 2025 | https://geekwire.com/2025/microsoft-secures-27-stake-in-openai-in-new-deal-with-commitment-for-250b-in-azure-usage/ |
| AWS-OpenAI $38bn agreement | 3 Nov 2025 | https://openai.com/index/aws-and-openai-partnership/ |
| Microsoft, Nvidia and Anthropic partnerships ($30bn Azure; up to $10bn and $5bn investments) | 18 Nov 2025 | https://builtin.com/articles/anthropic-microsoft-nvidia-partnership-20251118 |
| OpenAI-Cerebras 750 MW agreement (reported over $10bn) | 14 Jan 2026 | https://techcrunch.com/2026/01/14/openai-signs-deal-reportedly-worth-10-billion-for-compute-from-cerebras/ |
| Oracle $45-50bn financing plan; CDS reaction | 2 Feb 2026 | https://www.cnbc.com/2026/02/02/oracles-credit-default-swaps-are-plummeting-after-financing-plans.html |
| OpenAI $122bn round at $852bn post-money | 31 Mar 2026 | https://thenextweb.com/news/openai-122-billion-round-852-billion-valuation-retail-investors |
| Cerebras IPO at $185 | 14 May 2026 | https://www.cnbc.com/2026/05/14/cerebras-ipo-mints-two-billionaires-sets-stage-for-potential-ai-wave.html |
| Anthropic Series H: $65bn at $965bn post-money | 28 May 2026 | https://www.anthropic.com/news/series-h |
| OpenAI confidential IPO filing reported | 8 Jun 2026 | https://www.cnbc.com/2026/06/08/openai-confidentially-files-for-ipo-prepping-wall-street-for-ai-debut.html |
| OpenAI run-rate revenue below earlier reports; supplier stocks fall | 8 Oct 2026 | https://www.cnbc.com/2026/10/08/open-ai-revenue-nvidia-oracle-coreweave.html |
| IMF GFSR October 2026 on circular AI deals and wrong-way risk (press summary) | 13 Oct 2026 | https://thenextweb.com/news/imf-circular-ai-deals-financial-stability-report |
| Oracle debt and CDS near record, S&P BBB- | 19 Oct 2026 | https://www.cnbc.com/2026/10/19/oracle-debt-faces-an-ai-stress-test-why-some-investors-arent-worried-.html |
| AI sell-off of 5 Nov 2026 (context only; paper uses own price data) | 5 Nov 2026 | https://finance.yahoo.com/markets/stocks/articles/ai-selloff-getting-worse-nvidia-163927045.html |"""

TRACKERS = """- https://www.implicator.ai/openai-pays-amazon-38-billion-to-escape-microsoft/
- https://tomtunguz.com/openai-hardware-spending-2025-2035/
- https://stackpath.ie/global/ai-compute-commitments"""


def build_md():
    sec, n_sec, skipped = sec_table()
    n_px = len(GROUPS)
    note = ""
    if skipped:
        note = ("\n\nNo company-facts endpoint exists for " + ", ".join(skipped) +
                ": SoftBank Group trades in the US as an unsponsored ADR and does not file with the SEC. "
                "Its fundamentals are not used; it enters the study through price data only.")
    return f"""# Data sources and links

Every dataset used in the paper, with the exact URL it was downloaded from. Prices were downloaded on {PRICE_DATE} (sample {SAMPLE}); SEC company facts on {SEC_DATE}.

## 1. Daily stock, ETF and VIX prices (Yahoo Finance)

Downloaded with the open-source yfinance package (adjusted closes, `auto_adjust=True`) from Yahoo Finance's chart service. Script: `code/01_download_data.py`. Output: `data/prices.csv`.

Package: https://pypi.org/project/yfinance/

Service endpoint pattern: https://query1.finance.yahoo.com/v8/finance/chart/TICKER

Human-readable history page pattern: https://finance.yahoo.com/quote/TICKER/history/

All {n_px} tickers follow.

{prices_table()}

## 2. Interest rates (FRED, Federal Reserve Bank of St. Louis)

Script: `code/01_download_data.py`. Output: `data/fred.csv`. CSV endpoint pattern: https://fred.stlouisfed.org/graph/fredgraph.csv?id=SERIES

{fred_table()}

## 3. Company fundamentals (SEC EDGAR XBRL)

Script: `code/02_sec_fundamentals.py`. Output: `data/sec_facts_long.csv`. Concepts used: remaining performance obligations, capex, operating cash flow, revenue, debt, liabilities, assets, equity, leases, diluted shares.

Ticker-to-CIK map: https://www.sec.gov/files/company_tickers.json

API documentation: https://www.sec.gov/search-filings/edgar-application-programming-interfaces

Facts were pulled for all {n_sec} registrants below.{note}

{sec}

## 4. Primary filings read directly

{FILINGS}

## 5. Announcements behind contract amounts and event dates

These sources support the OpenAI contract values in Table 2 and the event dates in Table A2. Amounts marked as press reports or analyst estimates in Table 2 are not confirmed by filings.

{ANNOUNCEMENTS}

## 6. Secondary trackers consulted for OpenAI commitment totals

Used only to cross-check the OpenAI amounts in Table 2; each one mixes disclosed figures with estimates.

{TRACKERS}

## 7. Firm lists not taken from a dataset

The frontier-lab dependence (FLD) scores (Table A1) and the event list (Table A2) were hand-coded from the filings and announcements above. The 20 control firms and 15 core AI firms were chosen by the author; the lists are in `code/common.py`.
"""


if __name__ == "__main__":
    OUTDIR.mkdir(parents=True, exist_ok=True)
    md = build_md()
    mdp = OUTDIR / "Additional_file_1_Data_sources.md"
    html = OUTDIR / "Additional_file_1_Data_sources.html"
    pdf = OUTDIR / "Additional_file_1_Data_sources.pdf"
    mdp.write_text(md)
    subprocess.run(["pandoc", str(mdp), "-s", "--embed-resources", "-c", str(DR / "print.css"),
                    "-o", str(html)], check=True)
    subprocess.run(["node", str(Path(__file__).with_name("html2pdf.js")), str(html), str(pdf)],
                   check=True, timeout=300)
    html.unlink(); mdp.unlink()
    n_px = len(GROUPS); _, n_sec, _ = sec_table()
    print(f"Additional file 1: {n_px} price tickers, {n_sec} SEC registrants -> {pdf.name}")
