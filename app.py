import os
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="RouteRanker", page_icon="🚌", layout="wide")
st.title("🚌 RouteRanker: AI-Powered Bus Route Optimization")
st.caption("Bengaluru (BMTC) GTFS data. Overcrowding is ESTIMATED from schedule data, because GTFS has no passenger counts.")

up = st.sidebar.file_uploader("Upload a routes CSV (same columns as routes_final.csv)", type="csv")
@st.cache_data
def load(path):
    return pd.read_csv(path)
if up is not None:
    df = pd.read_csv(up)
elif os.path.exists("routes_final.csv"):
    df = load("routes_final.csv")
else:
    st.error("routes_final.csv not found. Run Cell A first.")
    st.stop()

cols = list(df.columns)
name_col = next((c for c in ["route", "route_short_name", "route_name", "route_id"] if c in cols), None)
if name_col is None:
    df["route"] = df.index.astype(str); name_col = "route"
trips_col = next((c for c in ["trips", "total_trips", "n_trips"] if c in cols), None)
demand_col = "load" if "load" in cols else None
head_col = next((c for c in cols if "headway" in c.lower()), None)
len_col = next((c for c in cols if "length" in c.lower() and pd.api.types.is_numeric_dtype(df[c])), None)
num_cols = [c for c in cols if pd.api.types.is_numeric_dtype(df[c])]
for need in ["predicted", "suggestion", "cluster"]:
    if need not in cols:
        st.error(f"Column '{need}' is missing. Run Cell A and use routes_final.csv.")
        st.stop()

st.sidebar.header("Filters")
types = st.sidebar.multiselect("Route type", ["overcrowded", "balanced", "underused"],
                               default=["overcrowded", "balanced", "underused"])
clusters = st.sidebar.multiselect("Cluster", sorted(df.cluster.unique()), default=sorted(df.cluster.unique()))
search = st.sidebar.text_input("Search route name")
view = df[df.predicted.isin(types) & df.cluster.isin(clusters)]
if search:
    view = view[view[name_col].astype(str).str.contains(search, case=False, na=False)]

tab1, tab2, tab3, tab4, tab5 = st.tabs(["Overview", "Route explorer", "Clusters", "Optimization simulator", "Model & notes"])

with tab1:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Routes analysed", f"{len(df):,}")
    c2.metric("Overcrowded", f"{(df.predicted == 'overcrowded').sum():,}")
    c3.metric("Balanced", f"{(df.predicted == 'balanced').sum():,}")
    c4.metric("Underused", f"{(df.predicted == 'underused').sum():,}")
    a, b = st.columns(2)
    cnt = df.predicted.value_counts().reset_index()
    cnt.columns = ["type", "routes"]
    a.plotly_chart(px.bar(cnt, x="type", y="routes", color="type", title="Routes by predicted type",
                          color_discrete_map={"overcrowded": "#d62728", "balanced": "#2ca02c", "underused": "#1f77b4"}),
                   width="stretch")
    sg = df.suggestion.value_counts().reset_index()
    sg.columns = ["suggestion", "routes"]
    b.plotly_chart(px.pie(sg, names="suggestion", values="routes", title="Recommended actions"), width="stretch")
    if os.path.exists("hourly_demand.csv"):
        h = pd.read_csv("hourly_demand.csv")
        st.plotly_chart(px.line(h, x="hour", y="demand", markers=True, title="Estimated demand by hour of day"),
                        width="stretch")

with tab2:
    st.subheader(f"{len(view):,} routes match the filters")
    show = [c for c in [name_col, "predicted", "suggestion", "cluster", trips_col, head_col, len_col, demand_col] if c]
    st.dataframe(view[show].round(1), width="stretch", height=420)
    st.download_button("Download this table (CSV)", view[show].to_csv(index=False), "routes_filtered.csv")
    if demand_col and trips_col:
        st.markdown("**Top 10 overcrowded routes that need more buses**")
        oc = df[df.predicted == "overcrowded"].copy()
        oc["load_per_trip"] = oc[demand_col]
        st.dataframe(oc.nlargest(10, "load_per_trip")[[name_col, trips_col, "load_per_trip", "suggestion"]].round(1),
                     width="stretch")

with tab3:
    st.write("Routes grouped by similar usage (KMeans). Pick any two features to explore.")
    dx = num_cols.index(head_col) if head_col in num_cols else 0
    dy = num_cols.index(trips_col) if trips_col in num_cols else min(1, len(num_cols) - 1)
    x = st.selectbox("X axis", num_cols, index=dx)
    y = st.selectbox("Y axis", num_cols, index=dy)
    plot_df = view.copy(); plot_df["cluster"] = plot_df["cluster"].astype(str)
    st.plotly_chart(px.scatter(plot_df, x=x, y=y, color="cluster", symbol="predicted",
                               hover_name=name_col, opacity=0.7, log_x=(x == head_col), log_y=(y == trips_col)),
                    width="stretch")
    if "dbscan" in df.columns:
        odd = df[df.dbscan == -1]
        st.markdown(f"**{len(odd)} unusual routes found by DBSCAN** (they do not fit any normal group)")
        st.dataframe(odd[[c for c in [name_col, "predicted", trips_col, head_col, len_col] if c]].round(1),
                     width="stretch", height=250)

with tab4:
    st.write("Test a change: add trips on overcrowded routes and take them from underused ones.")
    if trips_col and demand_col:
        s1, s2 = st.columns(2)
        add = s1.slider("Add trips on overcrowded routes (%)", 0, 100, 25)
        cut = s2.slider("Remove trips from underused routes (%)", 0, 50, 15)
        t = df[trips_col].astype(float)
        new_t = t.copy()
        new_t[df.predicted == "overcrowded"] = t[df.predicted == "overcrowded"] * (1 + add / 100)
        new_t[df.predicted == "underused"] = t[df.predicted == "underused"] * (1 - cut / 100)
        load0, load1 = df[demand_col], df[demand_col] * t / new_t
        hi, lo = load0.quantile(0.75), load0.quantile(0.25)
        res = pd.DataFrame({"Before": [t.sum(), (load0 >= hi).sum(), (load0 <= lo).sum(),
                                       load0[df.predicted == "overcrowded"].mean()],
                            "After": [new_t.sum(), (load1 >= hi).sum(), (load1 <= lo).sum(),
                                      load1[df.predicted == "overcrowded"].mean()]},
                           index=["Total trips", "Overcrowded routes", "Underused routes", "Avg load on overcrowded routes"])
        m1, m2, m3 = st.columns(3)
        m1.metric("Overcrowded routes", int(res.loc["Overcrowded routes", "After"]),
                  int(res.loc["Overcrowded routes", "After"] - res.loc["Overcrowded routes", "Before"]), delta_color="inverse")
        m2.metric("Underused routes", int(res.loc["Underused routes", "After"]),
                  int(res.loc["Underused routes", "After"] - res.loc["Underused routes", "Before"]), delta_color="inverse")
        m3.metric("Total trips", int(res.loc["Total trips", "After"]),
                  int(res.loc["Total trips", "After"] - res.loc["Total trips", "Before"]), delta_color="off")
        st.dataframe(res.round(1), width="stretch")
        long = res.iloc[1:3].reset_index().melt(id_vars="index", var_name="Scenario", value_name="Routes")
        st.plotly_chart(px.bar(long, x="index", y="Routes", color="Scenario", barmode="group",
                               title="Before vs after (simulated)"), width="stretch")
        st.caption("This is a what-if simulation on estimated demand, not measured passenger data.")
    else:
        st.info("Trips or load column not found, so the simulator is unavailable.")

with tab5:
    if os.path.exists("model_results.csv"):
        st.markdown("**Model testing results (on unseen routes)**")
        st.dataframe(pd.read_csv("model_results.csv", index_col=0), width="stretch")
    st.markdown("""
**How it works:** GTFS bus timetable data is cleaned, features are created (trips, bus gap, route length, load estimate),
routes are grouped with KMeans and DBSCAN, and Random Forest / XGBoost predict whether a route is overcrowded, balanced or underused.

**Limitations:** GTFS has schedules, not passenger counts, so the labels come from an estimated load score.
The before/after numbers are a simulation. Real passenger or GPS data would make the results stronger.
""")
