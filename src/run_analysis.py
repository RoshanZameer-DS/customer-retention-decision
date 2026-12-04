"""Customer retention decision: churn propensity priced against offer cost.

Run: python src/run_analysis.py   (from the project folder)
Writes results/results.json and figures in results/.
All business numbers (margin, offer cost, save rate) are ASSUMPTIONS, not data.
"""
import json
import pathlib

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)
SEED = 7

# ---------- assumptions (illustrative, change them in the dashboard/notebook) ----------
MARGIN = 0.50          # contribution margin on monthly charges
HORIZON = 24           # months of margin protected if a customer is saved
CREDIT_MONTHS = 0.5    # offer = one-off credit worth half a month of charges
OUTREACH = 5.0         # fixed cost of contacting one customer
SAVE_RATE = 0.30       # share of would-be churners the offer actually keeps (UNKNOWN in the data)

# ---------- load and clean ----------
df = pd.read_csv(ROOT / "data/raw/dataset.csv")
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"].str.strip(), errors="coerce")
blank = int(df["TotalCharges"].isna().sum())
df["TotalCharges"] = df["TotalCharges"].fillna(0.0)  # all blanks have tenure 0 (new customers)
assert (df.loc[df["TotalCharges"] == 0, "tenure"] == 0).all()
y = (df["Churn"] == "Yes").astype(int).to_numpy()

# gender is dropped on purpose (not a driver we should price on); SeniorCitizen is kept
# only so we can audit performance by group, and is excluded from the model.
audit_senior = df["SeniorCitizen"].to_numpy()
X = df.drop(columns=["customerID", "Churn", "gender", "SeniorCitizen"])
cat = [c for c in X.columns if X[c].dtype == object or str(X[c].dtype) == "str"]
num = [c for c in X.columns if c not in cat]


def prep():
    return ColumnTransformer(
        [("c", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat),
         ("n", StandardScaler(), num)])


def models():
    return {
        "contract-only baseline": make_pipeline(
            ColumnTransformer([("c", OneHotEncoder(handle_unknown="ignore"), ["Contract"])]),
            LogisticRegression(max_iter=1000)),
        "logistic regression": make_pipeline(prep(), LogisticRegression(max_iter=2000, C=0.5)),
        "gradient boosting (calibrated)": CalibratedClassifierCV(
            make_pipeline(prep(), HistGradientBoostingClassifier(
                max_depth=3, learning_rate=0.05, max_iter=200, random_state=SEED)),
            method="isotonic", cv=3),
    }


# ---------- out-of-fold predictions, 5 folds x 3 repeats ----------
REPEATS = 3
oof = {k: np.zeros((REPEATS, len(y))) for k in models()}
for r in range(REPEATS):
    skf = StratifiedKFold(5, shuffle=True, random_state=SEED + r)
    for tr, te in skf.split(X, y):
        for name, m in models().items():
            m.fit(X.iloc[tr], y[tr])
            oof[name][r, te] = m.predict_proba(X.iloc[te])[:, 1]

metrics = {}
for name, p in oof.items():
    pm = p.mean(axis=0)
    per_rep_auc = [roc_auc_score(y, p[r]) for r in range(REPEATS)]
    metrics[name] = {
        "roc_auc": float(np.mean(per_rep_auc)),
        "roc_auc_spread": float(np.std(per_rep_auc)),
        "pr_auc": float(np.mean([average_precision_score(y, p[r]) for r in range(REPEATS)])),
        "brier": float(np.mean([brier_score_loss(y, p[r]) for r in range(REPEATS)])),
    }
metrics["base_rate"] = float(y.mean())

# ---------- decision layer ----------
mc = df["MonthlyCharges"].to_numpy()
value = mc * MARGIN * HORIZON                      # margin protected if saved
cost = OUTREACH + CREDIT_MONTHS * mc              # paid for every customer we target


def net(target, p_true=y, s=SAVE_RATE):
    """Expected net value of targeting `target` (bool mask). Saves are expected, not observed."""
    return float((p_true[target] * s * value[target] - cost[target]).sum())


def policies(p, s=SAVE_RATE):
    ev = p * s * value - cost
    k = int(0.2 * len(y))
    top = np.zeros(len(y), bool)
    top[np.argsort(-p)[:k]] = True
    return {
        "contact nobody": np.zeros(len(y), bool),
        "contact everyone": np.ones(len(y), bool),
        "top 20% by churn risk": top,
        "contact if expected value > 0": ev > 0,
    }


best = "gradient boosting (calibrated)"
res = {}
for r in range(REPEATS):
    for pname, mask in policies(oof[best][r]).items():
        res.setdefault(pname, []).append(net(mask))
decision = {k: {"net_mean": float(np.mean(v)), "net_spread": float(np.std(v)),
                "contacted_share": float(policies(oof[best][0])[k].mean())}
            for k, v in res.items()}

# sensitivity: net saving of the EV policy vs contact-everyone, over save rate and discount
sens = {}
for s in (0.05, 0.10, 0.20, 0.30, 0.50):
    row = {}
    p = oof[best].mean(axis=0)
    ev_mask = (p * s * value - cost) > 0
    row["EV policy net"] = net(ev_mask, s=s)
    row["contact everyone net"] = net(np.ones(len(y), bool), s=s)
    row["contacted share"] = float(ev_mask.mean())
    sens[str(s)] = row

# break-even save rate: lowest s at which contacting the best-scored customers pays at all
be = None
p = oof[best].mean(axis=0)
for s in np.arange(0.01, 1.0, 0.01):
    if ((p * s * value - cost) > 0).any():
        be = round(float(s), 2)
        break

# ---------- audit: performance by senior-citizen group (model never saw this column) ----------
audit = {}
pm = oof[best].mean(axis=0)
for g, label in ((0, "not senior"), (1, "senior citizen")):
    mk = audit_senior == g
    audit[label] = {
        "n": int(mk.sum()),
        "churn_rate": float(y[mk].mean()),
        "mean_predicted": float(pm[mk].mean()),
        "roc_auc": float(roc_auc_score(y[mk], pm[mk])),
        "share_contacted_by_EV_rule": float(((pm * SAVE_RATE * value - cost) > 0)[mk].mean()),
    }

# ---------- experiment design: what test would measure the true save rate? ----------
from statistics import NormalDist
z = NormalDist().inv_cdf
def n_per_arm(p0, p1, alpha=0.05, power=0.8):
    pbar = (p0 + p1) / 2
    num = (z(1 - alpha / 2) * (2 * pbar * (1 - pbar)) ** 0.5
           + z(power) * (p0 * (1 - p0) + p1 * (1 - p1)) ** 0.5) ** 2
    return int(np.ceil(num / (p1 - p0) ** 2))
# among customers we would target, baseline churn is high (use the mean predicted risk of the EV group)
_g = (pm * SAVE_RATE * value - cost) > 0
target_risk = float(pm[_g].mean()) if _g.any() else float(pm.max())
design = {"baseline_churn_in_targeted_group": target_risk}
for s in (0.10, 0.20, 0.30):
    design[f"save_rate_{s}"] = n_per_arm(target_risk, target_risk * (1 - s))

# ---------- what drives churn (permutation-free, readable): logistic coefficients ----------
lr = models()["logistic regression"].fit(X, y)
names = lr[0].get_feature_names_out()
coef = pd.Series(lr[-1].coef_[0], index=names).sort_values()
drivers = {"lowers churn": coef.head(5).round(2).to_dict(), "raises churn": coef.tail(5).round(2).to_dict()}

# ---------- figures ----------
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
names_p = ["contact nobody", "contact everyone", "top 20% by churn risk", "contact if expected value > 0"]
vals = [decision[n]["net_mean"] for n in names_p]
ax[0].bar(range(4), vals, color=["#999", "#c44", "#e90", "#2a7"])
ax[0].set_xticks(range(4)); ax[0].set_xticklabels(["nobody", "everyone", "top 20%\nby risk", "expected\nvalue > 0"])
ax[0].axhline(0, color="k", lw=.6); ax[0].set_ylabel("expected net value, 7,043 customers")
ax[0].set_title(f"Pricing the call (save rate {int(SAVE_RATE*100)}%, assumed)")
ss = list(sens)
ax[1].plot([float(s) for s in ss], [sens[s]["EV policy net"] for s in ss], "o-", color="#2a7", label="expected value > 0")
ax[1].plot([float(s) for s in ss], [sens[s]["contact everyone net"] for s in ss], "o-", color="#c44", label="contact everyone")
ax[1].axhline(0, color="k", lw=.6); ax[1].set_xlabel("assumed save rate"); ax[1].legend()
ax[1].set_title("It all hinges on a number the data cannot give us")
plt.tight_layout(); plt.savefig(OUT / "decision.png", dpi=140); plt.close()

# calibration plot
fig, ax = plt.subplots(figsize=(4.5, 4.5))
for name, c in zip(oof, ["#999", "#48c", "#2a7"]):
    p = oof[name].mean(axis=0)
    bins = pd.qcut(p, 10, duplicates="drop")
    g = pd.DataFrame({"p": p, "y": y}).groupby(bins, observed=True).mean()
    ax.plot(g["p"], g["y"], "o-", color=c, label=name)
ax.plot([0, 1], [0, 1], "k--", lw=.6); ax.set_xlabel("predicted churn probability"); ax.set_ylabel("observed churn rate")
ax.legend(fontsize=7); ax.set_title("Calibration (out of fold)")
plt.tight_layout(); plt.savefig(OUT / "calibration.png", dpi=140); plt.close()

out = {"rows": int(len(y)), "blank_totalcharges_filled_zero": blank,
       "assumptions": {"margin": MARGIN, "horizon_months": HORIZON, "credit_months": CREDIT_MONTHS,
                       "outreach_cost": OUTREACH, "save_rate": SAVE_RATE},
       "metrics": metrics, "decision": decision, "sensitivity": sens,
       "breakeven_save_rate": be, "audit": audit, "experiment_design": design, "drivers": drivers}
(OUT / "results.json").write_text(json.dumps(out, indent=2))
print(json.dumps(out, indent=2))
