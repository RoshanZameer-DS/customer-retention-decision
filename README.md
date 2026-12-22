# Customer Retention Decision: Who Is Worth a Call?

**Live app:** [https://customer-retention-decision.streamlit.app/](https://customer-retention-decision.streamlit.app/) (set your own assumptions and watch the decision change).

A churn model tells you who might leave. It does not tell you who is **worth spending money on**. This project predicts churn for a telecom customer base and then prices the retention decision: contact a customer only when the expected value protected is greater than the cost of the offer.

I spent 14 years in aviation planning, where every maintenance action is a cost-versus-risk trade. This applies the same thinking to customers. See also my [aviation engine project](https://github.com/RoshanZameer-DS/aviation-engine-predictive-maintenance), which prices pull-or-fly decisions the same way.

## Data

IBM's fictional telecom sample set (7,043 customers, 26.5% churned, 20 attributes), mirrored on Hugging Face as `scikit-learn/churn-prediction` under CC-BY-4.0. It is **fictional and widely used**, so treat this as a method demonstration, not a finding about real customers. It is a single snapshot: no dates, and no record of any retention offer ever being made.

## Results (5-fold cross-validation, repeated 3 times, out-of-fold predictions)

| Model | ROC AUC | PR AUC | Brier (lower is better) |
|---|---|---|---|
| Contract type only | 0.733 | 0.411 | 0.162 |
| Logistic regression | 0.845 | 0.655 | 0.136 |
| Gradient boosting, calibrated | 0.846 | 0.661 | 0.135 |

Gradient boosting is **barely better** than logistic regression, so the simple model is just as good here. Short tenure, month-to-month contracts and fibre internet raise churn risk; long tenure and two-year contracts lower it.

## The decision layer

Expected value of contacting customer *i* = P(churn) x save rate x margin protected, minus the cost of the offer. Contact only when that is positive.

Assumptions (illustrative, **not from the data**): 50% margin, 24 months of margin protected if saved, an offer worth half a month of charges, 5 units of outreach cost, and a 30% save rate.

| Policy (7,043 customers, save rate 30%) | Net value | Share contacted |
|---|---|---|
| Contact nobody | 0 | 0% |
| Contact everyone | 237,600 | 100% |
| Top 20% by churn risk | 208,500 | 20% |
| **Contact when expected value > 0** | **301,300** | 52% |

Targeting by value beats both "everyone" and "top 20% by risk". Ranking by risk alone is the wrong rule: a high-risk, low-bill customer can cost more to keep than they are worth.

## Assumptions and next step

The save rate is an assumption you can change in the app. To measure it, an A/B test needs about **202 customers per arm to detect a 30% save rate, 464 for 20%, and 1,886 for 10%** (80% power, 5% significance).

## Run it

```
pip install -r requirements.txt
python src/download_data.py
python src/run_analysis.py
```

Results land in `results/` (`results.json`, `decision.png`, `calibration.png`).

A Kaggle notebook version, built from the same script by `kaggle/make_nb.py`, is here: https://www.kaggle.com/code/roshanrz/customer-retention-decision-who-is-worth-a-call . Its numbers differ slightly from the tables above (library versions on Kaggle), for example calibrated boosting ROC AUC 0.845 there against 0.846 here; the conclusions are the same.

## About this project

Data: IBM Sample Datasets, via Hugging Face `scikit-learn/churn-prediction` (CC-BY-4.0).
