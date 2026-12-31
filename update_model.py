"""Download the newest data, check accuracy on the last 30 days, retrain, and save.

Needs a free EIA key in the EIA_API_KEY environment variable.
pip install requests pandas numpy xgboost
"""
import datetime as dt
import os
import time
import numpy as np
import pandas as pd
import requests
from xgboost import XGBRegressor

LAT, LON = 33.7177, -84.2549                     # Atlanta area, as in the paper
WEATHER = ["ALLSKY_SFC_SW_DWN", "CLRSKY_SFC_SW_DWN", "T2M", "RH2M", "WS10M"]
START, H = "2023-01-01", 24

def get_json(url, params):
    for attempt in range(4):
        try:
            r = requests.get(url, params=params, timeout=180)
            r.raise_for_status()
            return r.json()
        except requests.RequestException as e:
            if attempt == 3:                     # never print the URL: it holds the key
                raise SystemExit(f"Download failed from {url}: {type(e).__name__}")
            time.sleep(10 * (attempt + 1))

def load_solar(last):
    rows, offset = [], 0
    while True:
        page = get_json("https://api.eia.gov/v2/electricity/rto/fuel-type-data/data/", {
            "api_key": os.environ["EIA_API_KEY"], "frequency": "hourly", "data[0]": "value",
            "facets[respondent][]": "SOCO", "facets[fueltype][]": "SUN",
            "start": f"{START}T00", "end": f"{last}T23", "offset": offset, "length": 5000,
            "sort[0][column]": "period", "sort[0][direction]": "asc"})["response"]["data"]
        rows += page
        offset += 5000
        if len(page) < 5000:
            break
    if not rows:
        raise SystemExit("EIA returned no rows. Check the key.")
    # UTC end-of-hour -> local solar time (UTC-6), start of hour
    idx = pd.to_datetime([r["period"] for r in rows]) - pd.Timedelta(hours=7)
    s = pd.Series(pd.to_numeric([r["value"] for r in rows], errors="coerce"), index=idx)
    return s[~s.index.duplicated()].sort_index()

def load_weather(last):
    years = []
    for year in range(int(START[:4]), last.year + 1):
        p = get_json("https://power.larc.nasa.gov/api/temporal/hourly/point", {
            "parameters": ",".join(WEATHER), "community": "RE", "format": "JSON",
            "latitude": LAT, "longitude": LON, "time-standard": "LST",
            "start": f"{year}0101",
            "end": min(dt.date(year, 12, 31), last).strftime("%Y%m%d")})
        d = pd.DataFrame(p["properties"]["parameter"])
        d.index = pd.to_datetime(d.index, format="%Y%m%d%H")
        years.append(d)
    return pd.concat(years).replace(-999, np.nan)

def fit(X, y, rows):
    return XGBRegressor(n_estimators=600, learning_rate=0.02, max_depth=4, subsample=0.8,
                        colsample_bytree=0.8, min_child_weight=10,
                        random_state=0).fit(X[rows], y[rows])

def main():
    last = dt.date.today() - dt.timedelta(days=1)
    s, w = load_solar(last), load_weather(last)
    end = min(s.last_valid_index(), w["ALLSKY_SFC_SW_DWN"].last_valid_index())
    grid = pd.date_range(START, end, freq="h")
    power = s.reindex(grid).clip(lower=0)
    w = w.reindex(grid)
    past = power.rolling(720, min_periods=336).quantile(0.99).shift(1)
    power = power.mask((past > 0) & (power > 1.5 * past))       # reporting spikes
    scale = power.rolling(720, min_periods=336).quantile(0.99).replace(0, np.nan)

    clear = w["CLRSKY_SFC_SW_DWN"]
    X = pd.DataFrame(index=grid)
    clearness = w["ALLSKY_SFC_SW_DWN"] / clear.where(clear > 20)
    for c, v in list(w.items()) + [("clearness", clearness), ("power", power / scale)]:
        X[f"{c}_now"] = v
        X[f"{c}_lag24"] = v.shift(H)
        X[f"{c}_mean24"] = v.rolling(24, min_periods=6).mean()
    target = grid + pd.Timedelta(hours=H)
    for name, val, period in (("hour", target.hour, 24), ("day", target.dayofyear, 365.25)):
        X[f"{name}_sin"] = np.sin(2 * np.pi * val / period)
        X[f"{name}_cos"] = np.cos(2 * np.pi * val / period)

    y = power.shift(-H)
    y_norm = y / scale
    ok = y_norm.notna() & power.notna()

    # Honest check: train without the last 30 days, then forecast them
    cut = end - pd.Timedelta(days=30)
    test = ok & (target > cut) & (clear.shift(-H) > 20)
    model = fit(X, y_norm, ok & (target <= cut))
    err = (model.predict(X[test]).clip(0) * scale[test] - y[test]).to_numpy()
    base = (power[test] - y[test]).to_numpy()
    rmse = lambda e: float(np.sqrt(np.mean(e ** 2)))
    row = pd.DataFrame([{
        "run_date": dt.date.today(), "data_through": end.date(), "hours_scored": int(test.sum()),
        "model_rmse": round(rmse(err), 1), "persistence_rmse": round(rmse(base), 1),
        "model_mae": round(float(np.abs(err).mean()), 1),
        "persistence_mae": round(float(np.abs(base).mean()), 1),
        "skill": round(1 - rmse(err) / rmse(base), 3)}])
    row.to_csv("accuracy_log.csv", mode="a", index=False,
               header=not os.path.exists("accuracy_log.csv"))
    print(row.to_string(index=False))

    fit(X, y_norm, ok).save_model("model.json")   # final model uses everything
    print("Saved model.json")

if __name__ == "__main__":
    main()
