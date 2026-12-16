import json, os
import joblib, numpy as np, pandas as pd, streamlit as st
import altair as alt

st.set_page_config(page_title="Olist: which orders to expedite?", page_icon="📦", layout="wide")

INPUT_NUM = ["price", "freight", "n_items", "n_sellers", "weight_g", "volume_cm3", "promised_days",
             "distance_km", "purchase_hour", "purchase_dow", "seller_past_late_rate"]
INPUT_CAT = ["customer_state", "seller_state", "category"]
INPUTS = INPUT_NUM + INPUT_CAT
DOW = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
SEED = 42


@st.cache_resource
def load_bundle():
    return joblib.load("late_model.joblib")


@st.cache_data
def load_config():
    with open("app_config.json", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def load_orders():
    # Test orders (Jun to Aug 2018) scored by the same saved model, written by the Part 4 notebook
    if not os.path.exists("dashboard_orders.csv"):
        return None
    return pd.read_csv("dashboard_orders.csv")


bundle, cfg = load_bundle(), load_config()
CARD, DEFAULTS = cfg["card"], cfg["defaults"]
SCENARIOS = list(bundle["scenarios"])


# ---------------- the model logic (same as the notebook) ----------------
def decide(p, price, freight, scenario="central"):
    s = bundle["scenarios"][scenario]
    c_late = bundle["delta_bad"] * s["v"] * (price + freight)
    c_exp = s["m"] * freight
    return s["e"] * p * c_late - c_exp, c_exp / np.maximum(s["e"] * c_late, 1e-9)


def prepare(order):
    df = pd.DataFrame([order]).copy()
    missing = [c for c in INPUTS if c not in df.columns]
    if missing:
        raise ValueError(f"Order is missing: {missing}")
    for c in INPUT_NUM:
        df[c] = pd.to_numeric(df[c], errors="raise").astype(float)
    if (df[INPUT_NUM] < 0).any().any() or (df["price"] <= 0).any():
        raise ValueError("Numbers cannot be negative and price must be above zero")
    if not df["purchase_dow"].between(0, 6).all() or not df["purchase_hour"].between(0, 23).all():
        raise ValueError("purchase_dow must be 0 to 6 and purchase_hour 0 to 23")
    if not df["seller_past_late_rate"].between(0, 1).all():
        raise ValueError("seller_past_late_rate must be between 0 and 1")
    for c in ["customer_state", "seller_state"]:
        df[c] = df[c].astype(str).str.upper().str.strip()
        if not set(df[c]) <= set(bundle["states"]):
            raise ValueError(f"Unknown {c}")
    df["freight_share"] = df["freight"] / (df["price"] + df["freight"])
    df["same_state"] = (df["customer_state"] == df["seller_state"]).astype(int)
    df["route"] = df["seller_state"] + ">" + df["customer_state"]
    return df[bundle["features"]]


def predict(order, scenario="central"):
    X = prepare(order)
    risk = float(bundle["pipeline"].predict_proba(X)[0, 1])
    saving, be = decide(risk, X["price"].iloc[0], X["freight"].iloc[0], scenario)
    return {"risk": round(risk, 3), "action": "Expedite" if saving > 0 else "No action",
            "break_even_risk": round(float(be), 3), "expected_saving_R$": round(float(saving), 2),
            "scenario": scenario}


# ---------------- the weekly budget (same as Part 3, section 6) ----------------
METHODS = {"Model: by expected saving": "exp_saving", "Model: by risk": "p_late",
           "Rule: longest route": "distance_km", "Random pick": "rand"}


def with_costs(df, scenario):
    s = bundle["scenarios"][scenario]
    c_late = bundle["delta_bad"] * s["v"] * (df["price"] + df["freight"])
    c_exp = s["m"] * df["freight"]
    return df.assign(c_late=c_late, c_exp=c_exp, exp_saving=s["e"] * df["p_late"] * c_late - c_exp,
                     rand=np.random.default_rng(SEED).random(len(df))), s["e"]


def run_budget(df, N, scenario):
    d, e = with_costs(df, scenario)
    rows = []
    for name, col in METHODS.items():
        sel = d.sort_values(col, ascending=False).groupby("week").head(N)
        rows.append({"method": name, "orders expedited": len(sel), "late orders reached": int(sel["late"].sum()),
                     "share of all late orders": sel["late"].sum() / max(1, d["late"].sum()),
                     "net saving (R$)": float((e * sel["late"] * sel["c_late"]).sum() - sel["c_exp"].sum())})
    return pd.DataFrame(rows)


# ---------------- page ----------------
st.title("Which orders should Olist expedite?")
tab_dash, tab_order, tab_card = st.tabs(["Owner dashboard", "Check one order", "Model card"])

with tab_dash:
    orders = load_orders()
    if orders is None:
        st.warning("dashboard_orders.csv is missing. Run the Part 4 cell that writes it and upload it with the app.")
    else:
        n_weeks = orders["week"].nunique()
        st.caption(f"Tested on {len(orders):,} real orders bought June to August 2018 ({n_weeks} weeks), which "
                   "the model never saw while training. 'Late' means delivered after the date promised to the customer.")

        c1, c2 = st.columns([2, 3])
        N = c1.select_slider("Orders we can expedite each week", options=[25, 50, 100, 150, 250, 400], value=100)
        scen = c2.radio("Cost of expediting", SCENARIOS, index=SCENARIOS.index("central"), horizontal=True,
                        help="pessimistic: 2 x freight, works 50% of the time. central: 1 x freight, works 75%. "
                             "optimistic: 0.5 x freight, always works.")

        res = run_budget(orders, N, scen).set_index("method")
        model = res.loc["Model: by expected saving"]
        rule, rand = res.loc["Rule: longest route"], res.loc["Random pick"]
        d_scen, _ = with_costs(orders, scen)
        n_pay = int((d_scen["exp_saving"] > 0).sum())

        k1, k2, k3, k4 = st.columns(4)
        k1.metric(f"Late orders caught ({N}/week)", f"{int(model['late orders reached'])}",
                  f"{int(model['late orders reached'] - rule['late orders reached']):+d} vs longest-route rule")
        k2.metric(f"Net saving, {scen} costs", f"R$ {model['net saving (R$)']:,.0f}",
                  f"R$ {model['net saving (R$)'] - rule['net saving (R$)']:+,.0f} vs longest-route rule")
        k3.metric("Orders where expediting pays", f"{n_pay:,} ({n_pay / len(orders):.1%})",
                  help=f"Test orders whose expected saving is above zero under {scen} costs.")
        k4.metric("Late rate: model's average risk vs actual", f"{orders['p_late'].mean():.1%} vs {orders['late'].mean():.1%}")

        verdict = ("pays for itself" if model["net saving (R$)"] > 0 else "costs more than it saves")
        st.info(f"**In one line:** expediting the model's top {N} orders a week would have caught "
                f"**{int(model['late orders reached'])}** late orders over {n_weeks} weeks, against "
                f"{int(rule['late orders reached'])} for the longest-route rule and {int(rand['late orders reached'])} "
                f"for a random pick. Under **{scen}** costs it **{verdict}** "
                f"(R$ {model['net saving (R$)']:,.0f}). The model finds the right orders; whether it pays depends "
                "on the price Olist negotiates for expediting.")

        left, right = st.columns(2)
        with left:
            st.subheader("Late orders caught, same budget")
            chart_df = res.reset_index()
            chart_df["who"] = np.where(chart_df["method"].str.startswith("Model"), "Model", "Baseline")
            bars = alt.Chart(chart_df).mark_bar(cornerRadiusEnd=4, height=22).encode(
                x=alt.X("late orders reached:Q", title=f"Late orders caught over {n_weeks} weeks"),
                y=alt.Y("method:N", sort=list(METHODS), title=None, axis=alt.Axis(labelLimit=260)),
                color=alt.Color("who:N", scale=alt.Scale(domain=["Model", "Baseline"], range=["#257de0", "#9c9c9c"]),
                                legend=None),
                tooltip=[alt.Tooltip("method:N", title="Method"),
                         alt.Tooltip("late orders reached:Q", title="Late orders caught"),
                         alt.Tooltip("share of all late orders:Q", title="Share of all late", format=".0%"),
                         alt.Tooltip("net saving (R$):Q", title="Net saving R$", format=",.0f")])
            labels = bars.mark_text(align="left", dx=4).encode(text="late orders reached:Q", color=alt.value("#666666"))
            st.altair_chart((bars + labels).properties(height=200), width="stretch")
            st.caption("Longer bar = more late orders reached for the same number of expedites. Blue = the model.")

        with right:
            st.subheader(f"Net saving by cost scenario, {N}/week")
            money = pd.DataFrame({sc: run_budget(orders, N, sc).set_index("method")["net saving (R$)"]
                                  for sc in SCENARIOS})
            st.dataframe(money.style.format("R$ {:,.0f}"), width="stretch")
            st.caption("Money saved (reviews protected) minus money spent on expediting, over the test weeks. "
                       "Negative = expediting costs more than it saves.")

        st.subheader("The expedite list for the last full week")
        weeks = sorted(orders["week"].unique())
        last = weeks[-2] if len(weeks) > 1 else weeks[-1]          # the final week is usually partial
        wk = d_scen[d_scen["week"] == last].sort_values("exp_saving", ascending=False).head(N)
        show = pd.DataFrame({
            "order": wk["order_id"].str[:8],
            "category": wk["category"],
            "route": wk["seller_state"] + " to " + wk["customer_state"],
            "price R$": wk["price"].round(2),
            "freight R$": wk["freight"].round(2),
            "late risk": wk["p_late"],
            "expected saving R$": wk["exp_saving"].round(2),
            "action": np.where(wk["exp_saving"] > 0, "Expedite", "Expedite (budget only)"),
            "was it late?": np.where(wk["late"] == 1, "Yes", "No"),
        })
        st.caption(f"Week starting {last}: the {len(show)} orders the model would expedite first, best expected "
                   f"saving at the top. 'Expedite' means expediting is expected to pay under {scen} costs; "
                   "'budget only' means it is in the top N but not expected to pay. The last column is what "
                   "really happened, shown here only because this is past data.")
        st.dataframe(show.style.format({"late risk": "{:.1%}", "price R$": "{:,.2f}", "freight R$": "{:,.2f}",
                                        "expected saving R$": "{:,.2f}"}),
                     hide_index=True, width="stretch", height=320)

with tab_order:
    st.subheader("The order, as known at purchase")
    with st.form("order"):
        c1, c2 = st.columns(2)
        v = {}
        v["price"] = c1.number_input("price (R$)", min_value=0.0, value=float(DEFAULTS["price"]))
        v["freight"] = c2.number_input("freight (R$)", min_value=0.0, value=float(DEFAULTS["freight"]))
        v["n_items"] = c1.number_input("n_items", min_value=1, step=1, value=int(DEFAULTS["n_items"]))
        v["n_sellers"] = c2.number_input("n_sellers", min_value=1, step=1, value=int(DEFAULTS["n_sellers"]))
        v["weight_g"] = c1.number_input("weight_g", min_value=0.0, value=float(DEFAULTS["weight_g"]))
        v["volume_cm3"] = c2.number_input("volume_cm3", min_value=0.0, value=float(DEFAULTS["volume_cm3"]))
        v["promised_days"] = c1.number_input("promised_days", min_value=0.0, value=float(DEFAULTS["promised_days"]))
        v["distance_km"] = c2.number_input("distance_km", min_value=0.0, value=float(DEFAULTS["distance_km"]))
        v["purchase_hour"] = c1.number_input("purchase_hour (0 to 23)", min_value=0, max_value=23, step=1,
                                             value=int(DEFAULTS["purchase_hour"]))
        v["purchase_dow"] = c2.selectbox("purchase_dow", list(range(7)), index=int(DEFAULTS["purchase_dow"]),
                                         format_func=lambda d: f"{d} = {DOW[d]}")
        states, cats = bundle["states"], bundle["categories"]
        v["customer_state"] = c1.selectbox("customer_state", states, index=states.index(DEFAULTS["customer_state"]))
        v["seller_state"] = c2.selectbox("seller_state", states, index=states.index(DEFAULTS["seller_state"]))
        v["category"] = c1.selectbox("category", cats, index=cats.index(DEFAULTS["category"]))
        v["seller_past_late_rate"] = c2.number_input(
            "seller_past_late_rate (new seller: keep the default)", min_value=0.0, max_value=1.0,
            step=0.001, format="%.3f", value=float(DEFAULTS["seller_past_late_rate"]))
        scenario = st.radio("cost scenario", SCENARIOS, index=SCENARIOS.index("central"), horizontal=True)
        submitted = st.form_submit_button("Score this order", type="primary")

    if submitted:
        try:
            r = predict({c: v[c] for c in INPUTS}, scenario)
        except ValueError as err:
            st.error(f"Cannot score this order: {err}")
        else:
            m1, m2 = st.columns(2)
            m1.metric("Risk of arriving late", f"{r['risk']:.1%}")
            m2.metric("Action", r["action"])
            why = (f"Late risk {r['risk']:.1%}. Expediting pays only above {r['break_even_risk']:.1%} "
                   f"for this order under {scenario} costs (expected saving R$ {r['expected_saving_R$']:,.2f}). "
                   "This is an estimate, not a delivery date.")
            (st.success if r["action"] == "Expedite" else st.info)(why)
    st.caption("'No action' does not mean the order is safe: usually it means expediting costs more than it would save.")

with tab_card:
    st.markdown("\n\n".join(f"**{k}.** {v}" for k, v in CARD.items()))
