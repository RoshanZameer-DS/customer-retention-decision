"""Export the out-of-fold predictions the Streamlit app needs (no customer IDs).

Run: python src/export_app_data.py   (after src/download_data.py)
Re-runs run_analysis.py, then writes app/customers.csv.gz: one row per customer with tenure, contract,
monthly charges, senior-citizen flag, actual churn and the calibrated gradient boosting churn
probability (out of fold, averaged over the three repeats).
"""
import pathlib
import runpy

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
ns = runpy.run_path(str(ROOT / "src" / "run_analysis.py"))
df, y, oof = ns["df"], ns["y"], ns["oof"]
out = pd.DataFrame({
    "tenure": df["tenure"].to_numpy(), "contract": df["Contract"].to_numpy(),
    "monthly": df["MonthlyCharges"].to_numpy(), "senior": df["SeniorCitizen"].to_numpy(),
    "churn": y, "p": oof["gradient boosting (calibrated)"].mean(axis=0).round(4)})
(ROOT / "app").mkdir(exist_ok=True)
out.to_csv(ROOT / "app" / "customers.csv.gz", index=False, compression="gzip")
print("wrote", len(out), "rows")
