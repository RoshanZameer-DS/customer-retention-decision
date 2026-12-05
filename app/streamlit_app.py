"""Customer retention decision: who is worth a call?

Interactive layer on the project's out-of-fold churn forecasts (IBM telco sample, 7,043 fictional customers).
Change the business assumptions and the rule, the break-even and the experiment size update live.
Margin, offer cost, outreach cost and save rate are ASSUMPTIONS, not data.
Run: streamlit run app/streamlit_app.py
"""
from pathlib import Path
from statistics import NormalDist

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

REPO = "https://github.com/RoshanZameer-DS/customer-retention-decision"
NOTEBOOK = "https://www.kaggle.com/code/roshanrz/customer-retention-decision-who-is-worth-a-call"

st.set_page_config(page_title="Customer Retention Decision: Who Is Worth a Call?", page_icon="📞", layout="wide")
st.markdown(
    """
    <style>
    .block-container{padding-top:2rem;max-width:1150px}
    .big{font-size:2rem;font-weight:800;line-height:1.1}
    .card{border:1px solid rgba(128,128,128,.28);border-radius:16px;padding:18px 20px;height:100%}
    .card .k{font-size:.82rem;opacity:.7;text-transform:uppercase;letter-spacing:.06em}
    .take{background:rgba(47,214,163,.13);border-color:rgba(47,214,163,.5)}
    .wait{background:rgba(110,168,255,.13);border-color:rgba(110,168,255,.5)}
    .warn{border-left:4px solid #ffb454;background:rgba(255,180,84,.10);padding:10px 14px;border-radius:0 10px 10px 0}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def load() -> pd.DataFrame:
    return pd.read_csv(Path(__file__).parent / "customers.csv.gz")


data = load()
Y = data["churn"].to_numpy()
P = data["p"].to_numpy()
MC = data["monthly"].to_numpy()

# ---------------------------------------------------------------- sidebar
st.title("Customer retention: who is worth a call?")
st.write(
    "A churn model says who is likely to leave. A retention team needs a different answer: **who is worth the "
    "cost of a call and an offer?** Set your own business numbers on the left and watch the answer change."
)
with st.sidebar:
    st.header("Your assumptions")
    margin = st.slider("Contribution margin on monthly charges (%)", 10, 90, 50, 5) / 100
    horizon = st.slider("Months of margin protected if saved", 6, 48, 24, 1)
    credit = st.slider("Offer: one-off credit (months of charges)", 0.0, 2.0, 0.5, 0.1)
    outreach = st.slider("Cost of contacting one customer", 0.0, 30.0, 5.0, 0.5)
    save = st.slider("Save rate: share of would-be churners the offer keeps (%)", 5, 60, 30, 1) / 100
    st.caption("The save rate cannot be learned from this data (no offer was ever made), so it is yours to set. "
               "Defaults match the project: 50%, 24 months, half a month, 5, 30%.")
    st.markdown(f"[Code on GitHub]({REPO})  \n[Kaggle notebook]({NOTEBOOK})")


def values(mc, margin, horizon, credit, outreach):
    return mc * margin * horizon, outreach + credit * mc


VALUE, COST = values(MC, margin, horizon, credit, outreach)


def net(mask, s):
    """Expected net value of contacting `mask`: saved churners' margin minus the cost of every contact."""
    return float((Y[mask] * s * VALUE[mask] - COST[mask]).sum())


def policies(s):
    ev = P * s * VALUE - COST
    top = np.zeros(len(Y), bool)
    top[np.argsort(-P)[: int(0.2 * len(Y))]] = True
    return {"Contact nobody": np.zeros(len(Y), bool), "Contact everyone": np.ones(len(Y), bool),
            "Top 20% by churn risk": top, "Contact if expected value > 0": ev > 0}


pol = policies(save)
nets = {k: net(m, save) for k, m in pol.items()}
rule_mask = pol["Contact if expected value > 0"]

m1, m2, m3, m4 = st.columns(4)
for col, k, v in ((m1, "Net value, value-based rule", nets["Contact if expected value > 0"]),
                  (m2, "Net value, contact everyone", nets["Contact everyone"]),
                  (m3, "Net value, top 20% by risk", nets["Top 20% by churn risk"])):
    col.markdown(f'<div class="card"><div class="k">{k}</div><div class="big">{v:,.0f}</div></div>',
                 unsafe_allow_html=True)
m4.markdown(f'<div class="card"><div class="k">Customers the rule contacts</div>'
            f'<div class="big">{rule_mask.mean():.0%}</div><div>{int(rule_mask.sum()):,} of {len(Y):,}</div></div>',
            unsafe_allow_html=True)

t_one, t_cmp, t_save, t_aud, t_about = st.tabs(
    ["Try a customer", "Policies compared", "Save rate and A/B test", "Fairness audit", "Limits and data"])

# ---------------------------------------------------------------- try a customer
with t_one:
    st.subheader("Is this customer worth a call?")
    a, b = st.columns(2)
    charge = a.slider("Monthly charges", 18.0, 120.0, 85.0, 1.0)
    prob = b.slider("Model's churn probability for this customer (%)", 1, 95, 45) / 100
    v1, c1 = values(charge, margin, horizon, credit, outreach)
    ev = prob * save * v1 - c1
    p_star = c1 / (save * v1)
    l, r = st.columns([1, 1.2])
    with l:
        yes = ev > 0
        st.markdown(
            f'<div class="card {"take" if yes else "wait"}"><div class="k">Expected value of calling</div>'
            f'<div class="big">{ev:+,.1f}</div><p><b>{"CALL" if yes else "DO NOT CALL"}</b>. '
            f"A saved customer is worth {v1:,.0f}; the call and offer cost {c1:,.1f}. "
            f"At this charge a call pays only above a churn probability of <b>{min(p_star, 1):.0%}</b>"
            f"{' (never at these assumptions)' if p_star > 1 else ''}.</p></div>", unsafe_allow_html=True)
    with r:
        grid = pd.DataFrame({"p": np.linspace(0, 1, 101)})
        grid["ev"] = grid["p"] * save * v1 - c1
        line = alt.Chart(grid).mark_line(color="#6ea8ff", strokeWidth=3).encode(
            x=alt.X("p:Q", axis=alt.Axis(format="%"), title="Churn probability"),
            y=alt.Y("ev:Q", title="Expected value of a call"))
        zero = alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(color="#ffb454").encode(y="y:Q")
        pt = alt.Chart(pd.DataFrame({"p": [prob], "ev": [ev]})).mark_point(size=160, filled=True, color="#2fd6a3").encode(x="p:Q", y="ev:Q")
        st.altair_chart((line + zero + pt).properties(height=260), width="stretch")
    st.caption("Expected value = churn probability x save rate x protected margin - (outreach + credit).")

# ---------------------------------------------------------------- compare policies
with t_cmp:
    st.subheader("Expected net value of each way of choosing who to call")
    df = pd.DataFrame({"policy": list(nets), "net": list(nets.values())})
    df["color"] = df["policy"].map({"Contact nobody": "#8a94b8", "Contact everyone": "#ff6b81",
                                    "Top 20% by churn risk": "#ffb454", "Contact if expected value > 0": "#2fd6a3"})
    bars = alt.Chart(df).mark_bar(cornerRadiusEnd=6).encode(
        y=alt.Y("policy:N", sort=None, title=None), x=alt.X("net:Q", title="Expected net value, 7,043 customers"),
        color=alt.Color("color:N", scale=None), tooltip=["policy", alt.Tooltip("net:Q", format=",.0f")])
    txt = bars.mark_text(align="left", dx=4).encode(text=alt.Text("net:Q", format=",.0f"))
    st.altair_chart((bars + txt).properties(height=250), width="stretch")
    gain = nets["Contact if expected value > 0"] - nets["Contact everyone"]
    st.markdown(f"The value-based rule is worth **{gain:+,.0f}** against calling everyone, and contacts "
                f"**{rule_mask.mean():.0%}** of customers. Predicted churn probabilities are out-of-fold from a calibrated "
                f"gradient boosting model, averaged over three repeats of 5-fold cross-validation. The README's headline (301,323 for the rule) averages the three repeats' results separately, so it differs slightly from the figure here at the default assumptions.")
    st.markdown('<div class="warn"><b>Honest limit:</b> saves are expected, not observed. The data holds no record of any '
                "offer, so the save rate is an assumption. Gradient boosting (AUC 0.846) is barely better than plain "
                "logistic regression (0.845); what moves the money is pricing the call, not the model.</div>",
                unsafe_allow_html=True)

# ---------------------------------------------------------------- save rate and A/B
with t_save:
    st.subheader("It all hinges on a number the data cannot give us")
    rates = np.round(np.arange(0.05, 0.61, 0.025), 3)
    sens = pd.DataFrame({"save": rates,
                         "Value-based rule": [net(policies(s)["Contact if expected value > 0"], s) for s in rates],
                         "Contact everyone": [net(np.ones(len(Y), bool), s) for s in rates]}).melt("save", var_name="policy", value_name="net")
    ch = alt.Chart(sens).mark_line(strokeWidth=3, point=True).encode(
        x=alt.X("save:Q", axis=alt.Axis(format="%"), title="Assumed save rate"), y=alt.Y("net:Q", title="Expected net value"),
        color=alt.Color("policy:N", scale=alt.Scale(range=["#ff6b81", "#2fd6a3"]), title=None))
    zero = alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(color="#8a94b8").encode(y="y:Q")
    st.altair_chart((ch + zero).properties(height=300), width="stretch")
    be = next((round(s, 2) for s in np.arange(0.01, 1.0, 0.01) if ((P * s * VALUE - COST) > 0).any()), None)
    st.markdown(f"Break-even save rate at your other assumptions: **{be:.0%}**." if be else
                "At these costs no customer is worth a call at any save rate.")

    st.subheader("How big a test would measure the real save rate?")
    z = NormalDist().inv_cdf
    risk = float(P[rule_mask].mean()) if rule_mask.any() else float(P.max())
    s_test = st.slider("Save rate you want to be able to detect (%)", 5, 50, 20) / 100
    alpha, power = 0.05, 0.8
    p0, p1 = risk, risk * (1 - s_test)
    pbar = (p0 + p1) / 2
    n = int(np.ceil((z(1 - alpha / 2) * (2 * pbar * (1 - pbar)) ** 0.5 + z(power) * (p0 * (1 - p0) + p1 * (1 - p1)) ** 0.5) ** 2 / (p1 - p0) ** 2))
    st.markdown(f"Among customers the rule would target, predicted churn averages **{risk:.0%}**. To detect a **{s_test:.0%}** "
                f"cut in churn with 80% power at the 5% level you need about **{n:,} customers per arm** ({2 * n:,} in total).")

# ---------------------------------------------------------------- audit
with t_aud:
    st.subheader("Does the rule treat groups differently?")
    st.write("The model never saw the senior-citizen column. I check anyway, because a rule can still treat groups "
             "unequally through the features it did use.")

    def auc(y, s):
        r = pd.Series(s).rank().to_numpy()
        n1 = y.sum()
        return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1)))

    rows = []
    for g, label in ((0, "Not senior"), (1, "Senior citizen")):
        mk = data["senior"].to_numpy() == g
        rows.append({"Group": label, "Customers": int(mk.sum()), "Actual churn": f"{Y[mk].mean():.0%}",
                     "Mean predicted churn": f"{P[mk].mean():.0%}", "ROC AUC": f"{auc(Y[mk], P[mk]):.3f}",
                     "Contacted by the rule": f"{rule_mask[mk].mean():.0%}"})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.markdown("Senior citizens churn much more (about 42% against 24%), so the rule contacts a larger share of them, "
                "and the model ranks them less well (lower AUC). Whether that is acceptable is a policy decision, "
                "not something a model can settle.")

# ---------------------------------------------------------------- about
with t_about:
    st.subheader("What this is and what it is not")
    st.markdown(
        f"""
- **Data:** IBM's fictional telecom customer sample (7,043 customers, 26.5% churned), licensed CC BY 4.0, via
  Hugging Face. No real people are in it. A single snapshot, with no record of any retention offer.
- **Forecasts:** out-of-fold probabilities from a calibrated gradient boosting model, averaged over three repeats
  of 5-fold cross-validation, so no customer is scored by a model that saw them.
- **Assumptions you set:** margin, months protected, offer credit, outreach cost and save rate.
  My first assumptions found nobody worth calling, so I changed them and disclosed it in the repository.
- **Propensity is not persuadability:** a customer likely to leave is not necessarily a customer an offer can keep.
  Only a randomised test, sized in the A/B tab, can tell.
- **Why customer IDs are missing:** the app ships six columns per customer, none of them an identifier.

[Code]({REPO}) · [Kaggle notebook]({NOTEBOOK}) · Built by Roshan Zameer with AI tools (ChatGPT, Claude); numbers come from the repository.
        """)
