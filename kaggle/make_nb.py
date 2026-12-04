"""Build the Kaggle notebook from src/run_analysis.py so the two cannot drift apart.

Run from the project folder: python kaggle/make_nb.py
Writes kaggle/customer-retention-decision.ipynb and kaggle/notebook_code.py (the same code as one script, for testing).
"""
import json
import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parents[1]
src = (ROOT / "src/run_analysis.py").read_text(encoding="utf-8")

# cut the final "write results" block: the notebook prints its own tables
src = src[: src.index("out = {")]

# notebook-specific swaps
src = src.replace('ROOT = pathlib.Path(__file__).resolve().parents[1]', 'ROOT = pathlib.Path(".")')
src = src.replace(
    'df = pd.read_csv(ROOT / "data/raw/dataset.csv")',
    'CSV = next(iter(list(pathlib.Path("/kaggle/input").rglob("dataset.csv")) + list(pathlib.Path(".").rglob("dataset.csv"))))\n'
    'df = pd.read_csv(CSV)')
src = src.replace('matplotlib.use("Agg")\n', '')
src = re.sub(r'plt\.savefig\(OUT / "[a-z]+\.png", dpi=140\); plt\.close\(\)', 'plt.show()', src)
src = src.replace('OUT.mkdir(exist_ok=True)', 'OUT.mkdir(exist_ok=True)  # (unused in the notebook)')

head, *sections = re.split(r"^# ---------- (.*?) ----------\n", src, flags=re.M)
# head = docstring + imports ; sections = [title, code, title, code, ...]
titles = sections[0::2]
codes = sections[1::2]

cells = []


def md(text):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(True)})


def code(text):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                  "source": text.strip("\n").splitlines(True)})


md("""# Customer Retention Decision: Who Is Worth a Call?

*A churn model says who might leave. This notebook prices the decision: contact a customer only when the value protected beats the cost of the offer.*

I spent 14 years in aviation planning, where every maintenance action is a cost-versus-risk trade. This applies the same idea to customers. It follows my aviation project, [Jet Engine Remaining Life: Pull or Fly?](https://www.kaggle.com/code/roshanrz/jet-engine-remaining-life-pull-or-fly-nasa).

**Data:** IBM's fictional telecom sample set (7,043 customers, 26.5% churned), CC-BY-4.0. It is fictional and widely used, so this demonstrates a method, not a finding about real customers. It is a single snapshot with no record of any retention offer.

**What to take from it**
1. Calibrated gradient boosting is barely better than logistic regression here (see the table below).
2. Contacting customers by expected value beats both "contact everyone" and "top 20% by risk".
3. The result hinges on a **save rate the data cannot provide**. Section 5 shows what happens as it changes, and section 7 sizes the A/B test that would measure it.
4. I changed my assumptions after a first run found nobody worth contacting. The final ones are stated, and that change is disclosed in the limits.
""")

code(head.split('"""', 2)[-1])  # imports (docstring removed)

explain = {
    "assumptions (illustrative, change them in the dashboard/notebook)":
        ("1. Assumptions (illustrative, not from the data)",
         "Margin, horizon, offer cost and save rate are **assumptions**. Change them and re-run to see the policy move."),
    "load and clean": ("2. Load and clean",
                       "Eleven blank `TotalCharges` are all brand-new customers (tenure 0), so they are set to 0. Gender is dropped on purpose; senior-citizen status is kept out of the model and used only to audit results by group."),
    "out-of-fold predictions, 5 folds x 3 repeats": ("3. Models, scored out of fold (5 folds, repeated 3 times)",
                                                       "Every customer is scored by models that never saw them. Probabilities from the boosted model are calibrated (isotonic) so they can be used as probabilities in the decision."),
    "decision layer": ("4. The decision layer",
                       "Expected value of contacting a customer = P(churn) x save rate x margin protected, minus the cost of the offer. Saves are *expected* (assumed save rate), not observed."),
    "audit: performance by senior-citizen group (model never saw this column)": ("6. Group check",
                                                                                   "Senior-citizen status was not a model input. Does the model and the rule treat the groups differently?"),
    "experiment design: what test would measure the true save rate?": ("7. What experiment would measure the save rate?",
                                                                        "The data cannot say how many customers an offer keeps. A randomised test could. Customers needed per arm (80% power, 5% significance):"),
    "what drives churn (permutation-free, readable): logistic coefficients": ("8. What drives churn",
                                                                                 "Readable logistic-regression coefficients (standardised numeric features)."),
    "figures": ("5. Pricing the call, and what it hinges on",
                "Left: net value by policy at the assumed save rate. Right: how the picture changes with the save rate."),
}

order = list(zip(titles, codes))
fig = [x for x in order if x[0] == "figures"][0]
order = [x for x in order if x[0] != "figures"]
idx = [i for i, x in enumerate(order) if x[0] == "decision layer"][0]
order.insert(idx + 1, fig)
for t, c in order:
    head_txt, note = explain[t]
    md(f"## {head_txt}\n\n{note}")
    code(c)
    if t.startswith("out-of-fold"):
        code("""print(f"base churn rate: {metrics['base_rate']:.3f}\\n")
print(pd.DataFrame({k: v for k, v in metrics.items() if k != 'base_rate'}).T.round(3).to_string())""")
    if t == "decision layer":
        code("""print(pd.DataFrame(decision).T[['net_mean', 'contacted_share']].round(2).to_string())
print('\\nSensitivity to the assumed save rate (net value):')
print(pd.DataFrame(sens).T.round(2).to_string())
print('\\nBreak-even save rate (lowest rate at which anyone is worth contacting):', be)""")
    if t.startswith("audit"):
        code("""print(pd.DataFrame(audit).T.round(3).to_string())""")
    if t.startswith("experiment"):
        code("""print(pd.Series(design).round(3).to_string())""")
    if t.startswith("what drives"):
        code("""print(json.dumps(drivers, indent=2))""")

md("""## Limits

- **The save rate is unknown.** No offer was ever recorded, so every net-value figure rests on an assumed rate. At about 5% nothing pays; the sensitivity table shows the rest.
- **I changed my assumptions after the first run.** My first setup (10% discount for a year, 30% margin, 12 months) found that no customer was worth contacting, because the offer cost more than the margin it protected. I then moved to a one-off half-month credit and a 24-month horizon. That is legitimate only because it is stated here.
- **Propensity is not persuadability.** The model finds who is likely to leave, not who would change their mind because of an offer. Only an experiment measures that.
- **Fictional, single-snapshot data.** No dates, no offers, unstated currency.
- **Group gap.** Senior citizens churn more, so the rule contacts a larger share of them, and the model is less accurate for them. Review before use.

## Credits

Data: IBM Sample Datasets (telco customer churn), via the Hugging Face mirror `scikit-learn/churn-prediction`, CC-BY-4.0.
Built with AI assistance (Claude); I review the code and own the decisions.
Code: https://github.com/RoshanZameer-DS/customer-retention-decision
""")

nb = {"cells": cells,
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 5}
out = ROOT / "kaggle"
(out / "customer-retention-decision.ipynb").write_text(json.dumps(nb, indent=1), encoding="utf-8")

# the same code as one script, for a local test
script = [head.split('"""', 2)[-1]]
for cell in cells:
    if cell["cell_type"] == "code":
        script.append("".join(cell["source"]))
(out / "notebook_code.py").write_text("\n\n".join(script).replace("plt.show()", "plt.close()"), encoding="utf-8")
print("cells:", len(cells), "| notebook:", out / "customer-retention-decision.ipynb")
