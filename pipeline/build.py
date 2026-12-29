"""Daily build: market-correlation 3D map (view 5).

Steps
1. Download ~1y of adjusted closes for the universe + SPY.
2. Daily returns -> remove the market factor (beta to SPY) -> residual returns.
3. Residual correlation over the last WINDOW trading days.
4. Distance d = sqrt(2 * (1 - rho)) -> UMAP to 3D (precomputed metric).
5. Align to yesterday's coordinates (orthogonal Procrustes) so the map doesn't flip.
6. Hierarchical clusters + top correlated neighbours per ticker (for category validation).
7. Per-ticker layers: market-adjusted 1-day return, 12-1 momentum, 60-day volatility.
8. Write docs/data/latest.json and docs/data/history/<date>.json.

Usage
    python pipeline/build.py              # real data via yfinance
    python pipeline/build.py --synthetic  # offline test with simulated returns
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import pathlib
import warnings

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.linalg import orthogonal_procrustes
from scipy.spatial.distance import squareform

warnings.filterwarnings("ignore")

ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA = ROOT / "docs" / "data"
WINDOW = 90          # trading days used for correlation
N_CLUSTERS = 14      # market groups (for comparing with category anchors)
N_NEIGHBOURS = 5     # top correlated peers stored per ticker
MARKET = "SPY"
COVERAGE = 0.9       # min share of real prices a ticker needs inside a window
MAX_FFILL = 5        # trading days a missing price may be carried forward
MOM_SKIP, MOM_LOOKBACK = 21, 252   # 12-1 momentum: skip the last month of a ~1y lookback
VOL_WINDOW = 60      # trading days for realised volatility


# ---------- data ----------
def load_universe() -> pd.DataFrame:
    return pd.read_csv(ROOT / "universe.csv")


def fetch_real(tickers: list[str]) -> tuple[pd.DataFrame, dict[str, float]]:
    import yfinance as yf

    px = yf.download(tickers + [MARKET], period="400d", auto_adjust=True,
                     progress=False, threads=True)["Close"]
    mcap: dict[str, float] = {}
    for t in tickers:
        try:
            v = yf.Ticker(t).fast_info.get("marketCap")
            if v:
                mcap[t] = float(v)
        except Exception:
            pass
    return px, mcap


def fetch_synthetic(tickers: list[str], days: int = 300, seed: int = 7):
    """Factor model: market + 12 hidden groups + noise. Lets us check the pipeline offline."""
    rng = np.random.default_rng(seed)
    n, k = len(tickers), 12
    grp = rng.integers(0, k, n)
    grp2 = rng.integers(0, k, n)          # some tickers load on two groups
    mix = rng.uniform(0, 0.5, n) * (rng.random(n) < 0.25)
    mkt = rng.normal(0.0004, 0.01, days)
    fac = rng.normal(0, 0.008, (days, k))
    beta = rng.uniform(0.7, 1.4, n)
    r = (mkt[:, None] * beta + fac[:, grp] * (1 - mix) + fac[:, grp2] * mix
         + rng.normal(0, 0.012, (days, n)))
    idx = pd.bdate_range(end=dt.date.today(), periods=days)
    px = pd.DataFrame(100 * np.exp(np.cumsum(r, 0)), index=idx, columns=tickers)
    px[MARKET] = 100 * np.exp(np.cumsum(mkt))
    mcap = {t: float(np.exp(rng.normal(26.5, 1.0))) for t in tickers}
    return px, mcap


# ---------- analytics ----------
def clean_window(px: pd.DataFrame, n: int) -> pd.DataFrame:
    """Last n+1 price rows, tickers with enough coverage, short gaps carried forward.

    Gaps are filled on PRICES, never on returns: a missing day then counts as a 0% move and
    the real move lands on the next observed day. Forward-filling returns would copy
    yesterday's move into the gap and count it twice.
    """
    win = px.tail(n + 1)
    keep = win.columns[win.notna().mean() > COVERAGE]
    return win[keep].ffill(limit=MAX_FFILL)


def residual_returns(px: pd.DataFrame) -> pd.DataFrame:
    """Log returns over the last WINDOW days with the SPY factor removed (for the map)."""
    win = clean_window(px, WINDOW)
    if MARKET not in win:
        raise SystemExit(f"{MARKET} prices missing; cannot remove the market factor")
    # Anything still missing is a gap longer than MAX_FFILL or pre-listing: treat as no move.
    rets = np.log(win).diff().iloc[1:].fillna(0)
    m = rets.pop(MARKET)
    mc = m - m.mean()
    beta = (rets.sub(rets.mean())).mul(mc, axis=0).sum() / (mc ** 2).sum()
    return rets - np.outer(m, beta)


def stock_metrics(px: pd.DataFrame, tickers: list[str]) -> dict[str, dict]:
    """Per-ticker numbers for the colour layers and the info card. NaN = not computable.

    chg1 / chg5   raw simple return; today's price must be a real print (no carry-forward)
    beta, alpha   market model on simple returns, WINDOW days ending YESTERDAY
    exp1          alpha + beta * SPY today  (the part of today's move the market explains)
    abn1          chg1 - exp1               (market-adjusted return)
    mom           12-1 momentum: P[t-21] / P[t-252] - 1
    vol           annualised realised volatility of the last VOL_WINDOW daily returns
    """
    raw = px
    filled = px.ffill(limit=MAX_FFILL)
    r_raw = raw.pct_change(fill_method=None)
    r_fill = filled.pct_change(fill_method=None)
    est = r_fill.iloc[-WINDOW - 1:-1]          # estimation window excludes today
    m_est = est[MARKET]
    today_ok = raw.iloc[-1].notna()
    chg1 = raw.iloc[-1] / raw.iloc[-2] - 1     # NaN if either day lacks a real print
    chg5 = (raw.iloc[-1] / filled.iloc[-6] - 1).where(today_ok)
    m1 = chg1[MARKET]
    n = len(px)

    out = {}
    for t in tickers:
        ok = est[t].notna() & m_est.notna()
        if ok.sum() >= COVERAGE * WINDOW:
            y, x = est[t][ok], m_est[ok]
            beta = float(((y - y.mean()) * (x - x.mean())).sum() / ((x - x.mean()) ** 2).sum())
            alpha = float(y.mean() - beta * x.mean())
        else:
            beta = alpha = np.nan
        exp1 = alpha + beta * m1
        vol_r = r_raw[t].iloc[-VOL_WINDOW:].dropna()
        out[t] = {
            "chg1": chg1[t], "chg5": chg5[t], "beta": beta, "exp1": exp1,
            "abn1": chg1[t] - exp1,
            "mom": (filled[t].iloc[-1 - MOM_SKIP] / filled[t].iloc[-1 - MOM_LOOKBACK] - 1
                    if n > MOM_LOOKBACK else np.nan),
            "vol": (vol_r.std() * np.sqrt(252) if len(vol_r) >= COVERAGE * VOL_WINDOW else np.nan),
            "stale": not bool(today_ok[t]),
            "price": raw[t].dropna().iloc[-1] if raw[t].notna().any() else np.nan,
            "price_date": (raw[t].last_valid_index().date().isoformat()
                           if raw[t].notna().any() else None),
        }
    return out


def num(v, nd: int):
    """JSON-safe rounding: NaN/inf/None -> null (json.dumps would emit invalid NaN)."""
    if v is None:
        return None
    v = float(v)
    return round(v, nd) if np.isfinite(v) else None


def embed(dist: np.ndarray, seed: int = 42) -> np.ndarray:
    import umap

    reducer = umap.UMAP(n_components=3, metric="precomputed", n_neighbors=12,
                        min_dist=0.35, random_state=seed)
    xyz = reducer.fit_transform(dist)
    xyz -= xyz.mean(0)
    return xyz / np.sqrt((xyz ** 2).sum(1).mean())   # unit RMS radius


def align_to_previous(xyz: np.ndarray, tickers: list[str]) -> np.ndarray:
    prev_path = DATA / "latest.json"
    if not prev_path.exists():
        return xyz
    prev = {d["t"]: (d["x"], d["y"], d["z"]) for d in json.loads(prev_path.read_text())["items"]}
    common = [i for i, t in enumerate(tickers) if t in prev]
    if len(common) < 10:
        return xyz
    A = xyz[common]
    B = np.array([prev[tickers[i]] for i in common])
    R, _ = orthogonal_procrustes(A - A.mean(0), B - B.mean(0))
    return (xyz - A.mean(0)) @ R + B.mean(0)


# ---------- main ----------
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--force", action="store_true", help="write even if date unchanged")
    args = ap.parse_args()

    uni = load_universe()
    tickers = uni["ticker"].tolist()
    px, mcap = (fetch_synthetic if args.synthetic else fetch_real)(tickers)
    px = px.dropna(how="all")
    asof = px.index[-1].date().isoformat()

    latest = DATA / "latest.json"
    if latest.exists() and not args.force:
        if json.loads(latest.read_text()).get("date") == asof:
            print(f"No new trading day ({asof}); nothing to do.")
            return

    resid = residual_returns(px)
    cols = list(resid.columns)
    met = stock_metrics(px, cols)
    dropped = [{"t": t, "reason": "no_data" if t not in px or px[t].isna().all() else "coverage"}
               for t in tickers if t not in cols]
    rho = np.corrcoef(resid.values.T)
    rho = np.clip(np.nan_to_num(rho), -1, 1)
    dist = np.sqrt(np.maximum(2 * (1 - rho), 0))
    np.fill_diagonal(dist, 0)

    xyz = align_to_previous(embed(dist), cols)
    # sqrt(2(1-rho)) is the Euclidean distance between standardized residual series,
    # so Ward linkage is valid and avoids the one-giant-cluster chaining of "average".
    clusters = fcluster(linkage(squareform(dist, checks=False), "ward"),
                        N_CLUSTERS, criterion="maxclust")

    names = dict(zip(uni["ticker"], uni["name"]))
    items = []
    for i, t in enumerate(cols):
        order = np.argsort(-rho[i])
        nbrs = [[cols[j], round(float(rho[i, j]), 3)] for j in order if j != i][:N_NEIGHBOURS]
        k = met[t]
        item = {
            "t": t, "name": names.get(t, t),
            "mcap": mcap.get(t), "price": num(k["price"], 2),
            "chg1": num(k["chg1"], 5), "chg5": num(k["chg5"], 5),
            "abn1": num(k["abn1"], 5), "exp1": num(k["exp1"], 5), "beta": num(k["beta"], 3),
            "mom": num(k["mom"], 4), "vol": num(k["vol"], 4),
            "x": round(float(xyz[i, 0]), 4), "y": round(float(xyz[i, 1]), 4),
            "z": round(float(xyz[i, 2]), 4),
            "cluster": int(clusters[i]), "nbrs": nbrs,
        }
        if k["stale"]:
            item["stale"] = True
            item["price_date"] = k["price_date"]
        items.append(item)

    out = {"date": asof, "window": WINDOW, "synthetic": bool(args.synthetic),
           "market_chg1": num(px[MARKET].iloc[-1] / px[MARKET].iloc[-2] - 1, 5),
           "metrics": {"beta_window": WINDOW, "mom": [MOM_LOOKBACK, MOM_SKIP],
                       "vol_window": VOL_WINDOW},
           "dropped": dropped, "items": items}
    DATA.mkdir(parents=True, exist_ok=True)
    (DATA / "history").mkdir(exist_ok=True)
    txt = json.dumps(out, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    latest.write_text(txt)
    (DATA / "history" / f"{asof}.json").write_text(txt)
    print(f"Wrote {len(items)} tickers for {asof} (dropped: {sorted(set(tickers) - set(cols))})")


if __name__ == "__main__":
    main()
