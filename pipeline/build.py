"""Daily build: market-correlation 3D map (view 5).

Steps
1. Download ~1y of adjusted closes for the universe + SPY.
2. Daily returns -> remove the market factor (beta to SPY) -> residual returns.
3. Residual correlation over the last WINDOW trading days.
4. Distance d = sqrt(2 * (1 - rho)) -> UMAP to 3D (precomputed metric).
5. Align to yesterday's coordinates (orthogonal Procrustes) so the map doesn't flip.
6. Hierarchical clusters + top correlated neighbours per ticker (for category validation).
7. Write docs/data/latest.json and docs/data/history/<date>.json.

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
def residual_returns(px: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rets = np.log(px).diff().iloc[1:]
    win = rets.tail(WINDOW)
    win = win.loc[:, win.notna().mean() > 0.9].ffill().fillna(0)
    m = win.pop(MARKET)
    mc = m - m.mean()
    beta = (win.sub(win.mean())).mul(mc, axis=0).sum() / (mc ** 2).sum()
    resid = win - np.outer(m, beta)
    return rets, resid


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

    rets, resid = residual_returns(px)
    cols = list(resid.columns)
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
    last = px.iloc[-1]
    chg1 = (px.iloc[-1] / px.iloc[-2] - 1)
    chg5 = (px.iloc[-1] / px.iloc[-6] - 1)
    items = []
    for i, t in enumerate(cols):
        order = np.argsort(-rho[i])
        nbrs = [[cols[j], round(float(rho[i, j]), 3)] for j in order if j != i][:N_NEIGHBOURS]
        items.append({
            "t": t, "name": names.get(t, t),
            "mcap": mcap.get(t), "price": round(float(last[t]), 2),
            "chg1": round(float(chg1[t]), 5), "chg5": round(float(chg5[t]), 5),
            "x": round(float(xyz[i, 0]), 4), "y": round(float(xyz[i, 1]), 4),
            "z": round(float(xyz[i, 2]), 4),
            "cluster": int(clusters[i]), "nbrs": nbrs,
        })

    out = {"date": asof, "window": WINDOW, "synthetic": bool(args.synthetic),
           "market_chg1": round(float(chg1[MARKET]), 5), "items": items}
    DATA.mkdir(parents=True, exist_ok=True)
    (DATA / "history").mkdir(exist_ok=True)
    txt = json.dumps(out, ensure_ascii=False, separators=(",", ":"))
    latest.write_text(txt)
    (DATA / "history" / f"{asof}.json").write_text(txt)
    print(f"Wrote {len(items)} tickers for {asof} (dropped: {sorted(set(tickers) - set(cols))})")


if __name__ == "__main__":
    main()
