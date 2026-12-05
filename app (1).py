import os
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="RouteRanker", page_icon="🚌", layout="wide")

@st.cache_data
def read(path):
    return pd.read_csv(path)

def analyze_gtfs(routes, trips, st_times):
    """Quick rule-based analysis of any uploaded GTFS feed."""
    st_times = st_times.merge(trips[["trip_id", "route_id"]], on="trip_id", how="inner")
    st_times["hour"] = pd.to_numeric(st_times["arrival_time"].str.strip().str[:2], errors="coerce") % 24
    st_times = st_times.dropna(subset=["hour"])
    pop = st_times.groupby("stop_id")["route_id"].nunique()
    st_times["pop"] = st_times["stop_id"].map(pop)
    per_trip = st_times.groupby(["route_id", "trip_id"]).agg(
        start=("hour", "min"), stops=("stop_id", "size"), activity=("pop", "sum")).reset_index()
    out = per_trip.groupby("route_id").agg(
        trips=("trip_id", "nunique"), avg_stops=("stops", "mean"), activity=("activity", "sum")).reset_index()
    out["load"] = out.activity / out.trips
    out["headway_min"] = (18 * 60) / out.trips
    hi, lo = out.load.quantile(0.75), out.load.quantile(0.25)
    out["type"] = np.where(out.load >= hi, "overcrowded", np.where(out.load <= lo, "underused", "balanced"))
    out["suggestion"] = out.type.map({"overcrowded": "Add buses / increase frequency",
                                      "underused": "Reduce trips, move buses to busy routes",
                                      "balanced": "Keep as is"})
    rn = routes.set_index("route_id")
    out.insert(1, "route", out.route_id.map(rn["route_short_name"]) if "route_short_name" in rn.columns else out.route_id)
    if "route_long_name" in rn.columns:
        out.insert(2, "from_to", out.route_id.map(rn["route_long_name"]))
    hourly = st_times.groupby("hour").trip_id.nunique().rename("trips_active").reset_index()
    return out.round(1), hourly

# ====================== data ======================
if not os.path.exists("routes_final.csv"):
    st.error("routes_final.csv not found.")
    st.stop()
df = read("routes_final.csv").copy()
cols = list(df.columns)
name_col = "route" if "route" in cols else next(c for c in ["route_short_name", "route_id"] if c in cols)
trips_col = next((c for c in ["trips", "total_trips", "n_trips"] if c in cols), None)
load_col = "load" if "load" in cols else None
head_col = next((c for c in cols if "headway" in c.lower()), None)
len_col = next((c for c in cols if "length" in c.lower() and pd.api.types.is_numeric_dtype(df[c])), None)
long_col = "route_long_name" if "route_long_name" in cols else None
num_cols = [c for c in cols if pd.api.types.is_numeric_dtype(df[c])]
COLORS = {"overcrowded": "#d62728", "balanced": "#2ca02c", "underused": "#1f77b4"}

# readable route label: "108-B | Ganga Nagara ⇔ Kempegowda Bus Station(Majestic/KBS)"
df["from_to"] = df[long_col].astype(str) if long_col else ""
df["label"] = df[name_col].astype(str) + (" | " + df["from_to"] if long_col else "")

# ---- concrete action for every route (how many trips to add or remove)
if trips_col and load_col and head_col:
    t = df[trips_col].astype(float)
    hi, lo = df[load_col].quantile(0.75), df[load_col].quantile(0.25)
    add = np.where(df.predicted == "overcrowded", np.maximum(1, np.ceil(t * df[load_col] / hi) - t), 0)
    add = np.minimum(add, t)                                           # at most double the trips
    keep = np.where(df.predicted == "underused", np.maximum(2, np.floor(t * df[load_col] / lo)), t)
    remove = np.where(df.predicted == "underused", np.minimum(np.maximum(t - keep, 0), np.floor(0.3 * t)), 0)
    df["trip_change"] = (add - remove).astype(int)
    new_t = (t + df.trip_change).clip(lower=1)
    df["new_gap_min"] = (df[head_col] * t / new_t).round(0)
    def plan_text(r):
        if r.trip_change > 0:
            return f"Add {r.trip_change} trips/day (bus every {r[head_col]:.0f} → {r.new_gap_min:.0f} min)"
        if r.trip_change < 0:
            return f"Remove {-r.trip_change} trips/day and move those buses to crowded routes"
        return "Keep as is"
    df["plan"] = df.apply(plan_text, axis=1)
else:
    df["trip_change"], df["plan"] = 0, df.get("suggestion", "")

# ====================== sidebar ======================
st.sidebar.header("Filters")
st.sidebar.caption("These filters change the Dashboard, Route explorer, Clusters and Merge tabs.")
types = st.sidebar.multiselect("Route type", ["overcrowded", "balanced", "underused"],
                               default=["overcrowded", "balanced", "underused"])
clusters = st.sidebar.multiselect("Cluster", sorted(df.cluster.unique()), default=sorted(df.cluster.unique()))
search = st.sidebar.text_input("Search by place or route number", placeholder="e.g. Majestic, Whitefield, 335E")
view = df[df.predicted.isin(types) & df.cluster.isin(clusters)]
if search:
    view = view[view.label.str.contains(search.strip(), case=False, na=False, regex=False)]
st.sidebar.success(f"Showing {len(view):,} of {len(df):,} routes")

# ====================== header ======================
st.title("🚌 RouteRanker")
st.markdown("**AI-powered bus route optimization for Bengaluru (BMTC).** Find overcrowded and underused routes, "
            "see exactly what to change, and test the impact before acting.")
with st.expander("What is this and how do I use it?"):
    st.markdown("""
**Problem:** some buses are packed, some run almost empty, and some routes overlap. Planners cannot check thousands of routes by hand.

**What this tool does:** it reads public bus timetable data (GTFS), estimates how loaded each route is, groups similar routes
with machine learning, predicts whether each route is **overcrowded, balanced or underused**, and says how many trips to add or remove.

**How to use it:**
1. **Dashboard:** the big picture and the total trips to add or move.
2. **Route explorer:** search by **place name** (like Majestic) or route number and see the exact action.
3. **Map:** where bus stop activity is concentrated.
4. **Merge suggestions:** routes that cover almost the same stops.
5. **Optimization simulator:** move the sliders to add or remove trips and see the before and after.
6. **Analyze your GTFS:** upload your own GTFS files for a quick analysis.
""")

tabs = st.tabs(["Dashboard", "Route explorer", "Map", "Merge suggestions", "Clusters",
                "Optimization simulator", "Analyze your GTFS", "Model & notes"])

# ---------- 1. Dashboard
with tabs[0]:
    n_over, n_bal, n_under = [(view.predicted == t_).sum() for t_ in ["overcrowded", "balanced", "underused"]]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Routes shown", f"{len(view):,}")
    c2.metric("Overcrowded", f"{n_over:,}")
    c3.metric("Balanced", f"{n_bal:,}")
    c4.metric("Underused", f"{n_under:,}")
    ov_n = len(read("overlapping_routes.csv")) if os.path.exists("overlapping_routes.csv") else 0
    st.info(f"**Key findings:** {n_over:,} routes need more buses, {n_under:,} routes can give up trips, "
            f"and {ov_n:,} pairs of routes overlap on almost all of their stops.")
    add_total = int(view.trip_change[view.trip_change > 0].sum())
    rem_total = int(-view.trip_change[view.trip_change < 0].sum())
    p1, p2, p3 = st.columns(3)
    p1.metric("Trips to add on crowded routes", f"{add_total:,}")
    p2.metric("Trips that can be freed from underused routes", f"{rem_total:,}")
    p3.metric("Extra trips still needed", f"{max(add_total - rem_total, 0):,}")
    a, b = st.columns(2)
    if len(view):
        cnt = view.predicted.value_counts().reset_index(); cnt.columns = ["type", "routes"]
        a.plotly_chart(px.bar(cnt, x="type", y="routes", color="type", color_discrete_map=COLORS,
                              title="Routes by predicted type"), width="stretch")
        sg = view.suggestion.value_counts().reset_index(); sg.columns = ["suggestion", "routes"]
        b.plotly_chart(px.pie(sg, names="suggestion", values="routes", title="Recommended actions"), width="stretch")
    if os.path.exists("hourly_demand.csv"):
        h = read("hourly_demand.csv")
        st.plotly_chart(px.line(h, x="hour", y=h.columns[1], markers=True,
                                title="Bus activity by hour of day (peaks = busiest times)"), width="stretch")

# ---------- 2. Route explorer
with tabs[1]:
    st.subheader(f"{len(view):,} routes match the filters")
    st.caption("Tip: type a place in the sidebar, for example **Majestic**, **Whitefield** or **Banashankari**.")
    show = [c for c in ["label", "predicted", "plan", "cluster", trips_col, head_col, len_col, load_col] if c]
    if len(view):
        pick = st.selectbox("Pick a route to see details", view.label.unique())
        for _, r in view[view.label == pick].head(1).iterrows():
            st.markdown(f"#### {r[name_col]}: {r.from_to}")
            d1, d2, d3, d4 = st.columns(4)
            d1.metric("Predicted type", r.predicted)
            if trips_col: d2.metric("Trips per day", f"{r[trips_col]:.0f}")
            if head_col: d3.metric("Gap between buses (min)", f"{r[head_col]:.0f}")
            if len_col: d4.metric("Route length (km)", f"{r[len_col]:.1f}")
            st.success(f"Recommended action: **{r.plan}**")
    st.dataframe(view[show].rename(columns={"label": "route (from ⇔ to)", "plan": "recommended action"}).round(1),
                 width="stretch", height=380)
    st.download_button("Download this table (CSV)", view[show].to_csv(index=False), "routes_filtered.csv")
    if load_col:
        st.markdown("**Top 10 overcrowded routes that need more buses**")
        top = view[view.predicted == "overcrowded"].nlargest(10, load_col)
        st.dataframe(top[[c for c in ["label", trips_col, head_col, load_col, "plan"] if c]]
                     .rename(columns={"label": "route (from ⇔ to)", "plan": "recommended action"}).round(1), width="stretch")

# ---------- 3. Map
with tabs[2]:
    if os.path.exists("stops_activity.csv"):
        sm = read("stops_activity.csv")
        sm = sm[sm.visits > 0].sort_values("visits")
        st.write("Each dot is a bus stop. **Redder = more bus visits.** The busiest stops are named on the map.")
        mode = st.radio("Map style", ["Simple (always works)", "Street map"], horizontal=True)
        names = sm.groupby("stop_name").agg(visits=("visits", "sum"), lat=("stop_lat", "mean"),
                                            lon=("stop_lon", "mean")).reset_index().nlargest(10, "visits")
        if mode.startswith("Simple"):
            fig = px.scatter(sm, x="stop_lon", y="stop_lat", color="visits", color_continuous_scale="YlOrRd",
                             hover_name="stop_name", opacity=0.8, height=650)
            fig.update_traces(marker=dict(size=4))
            fig.update_yaxes(scaleanchor="x", scaleratio=1, title="Latitude")
            fig.update_xaxes(title="Longitude")
            for _, r in names.head(6).iterrows():
                fig.add_annotation(x=r.lon, y=r.lat, text=r.stop_name.split("(")[0], showarrow=True, arrowhead=2,
                                   ax=40, ay=-40, font=dict(size=11))
        else:
            st.caption("If this shows an empty blue box in your browser, switch back to the Simple view.")
            fig = px.scatter_map(sm, lat="stop_lat", lon="stop_lon", color="visits", size="visits", size_max=12,
                                 hover_name="stop_name", color_continuous_scale="YlOrRd", zoom=10,
                                 center=dict(lat=float(sm.stop_lat.mean()), lon=float(sm.stop_lon.mean())), height=650)
            fig.update_layout(map_style="open-street-map", margin=dict(l=0, r=0, t=0, b=0))
        st.plotly_chart(fig, width="stretch")
        st.markdown("**10 busiest bus stops**")
        st.dataframe(names[["stop_name", "visits"]].rename(columns={"stop_name": "stop", "visits": "bus visits per day"}),
                     width="stretch")
    else:
        st.info("Map data (stops_activity.csv) not found.")

# ---------- 4. Merge suggestions
with tabs[3]:
    if os.path.exists("overlapping_routes.csv"):
        ov = read("overlapping_routes.csv").copy()
        st.write("These pairs of routes share almost all of their stops. **Merging or re-timing them can free buses** "
                 "for crowded routes. Treat each pair as a candidate to review, not an automatic decision.")
        st.metric("Overlapping route pairs", f"{len(ov):,}")
        if long_col and "route_a" in ov.columns and "route_b" in ov.columns:
            lk = df.drop_duplicates(name_col).set_index(name_col)["from_to"]
            ov.insert(1, "route_a_from_to", ov.route_a.astype(str).map(lk))
            ov.insert(3, "route_b_from_to", ov.route_b.astype(str).map(lk))
        sortc = next((c for c in ov.columns if any(k in c.lower() for k in ["overlap", "jaccard", "similar"])), None)
        if sortc:
            ov = ov.sort_values(sortc, ascending=False)
        q = st.text_input("Search a place or route in this list", placeholder="e.g. Majestic or 213")
        if q:
            ov = ov[ov.astype(str).apply(lambda r: r.str.contains(q, case=False, regex=False).any(), axis=1)]
        st.dataframe(ov.head(500), width="stretch", height=420)
        st.download_button("Download merge candidates (CSV)", ov.to_csv(index=False), "merge_candidates.csv")
    else:
        st.info("overlapping_routes.csv not found.")

# ---------- 5. Clusters
with tabs[4]:
    st.write("Routes grouped by similar usage using **KMeans**. Pick any two features to explore. Hover over a dot to see the route.")
    dx = num_cols.index(head_col) if head_col in num_cols else 0
    dy = num_cols.index(trips_col) if trips_col in num_cols else min(1, len(num_cols) - 1)
    x = st.selectbox("X axis", num_cols, index=dx)
    y = st.selectbox("Y axis", num_cols, index=dy)
    plot_df = view.copy(); plot_df["cluster"] = plot_df["cluster"].astype(str)
    if len(plot_df):
        st.plotly_chart(px.scatter(plot_df, x=x, y=y, color="cluster", symbol="predicted", hover_name="label",
                                   opacity=0.7, log_x=(x == head_col), log_y=(y == trips_col)), width="stretch")
    if "dbscan" in df.columns:
        odd = view[view.dbscan == -1]
        st.markdown(f"**{len(odd)} unusual routes found by DBSCAN** (they do not fit any normal group)")
        st.dataframe(odd[[c for c in ["label", "predicted", trips_col, head_col, len_col] if c]]
                     .rename(columns={"label": "route (from ⇔ to)"}).round(1), width="stretch", height=250)

# ---------- 6. Simulator
with tabs[5]:
    st.write("**What if we move buses?** Add trips on overcrowded routes and take them from underused ones.")
    if trips_col and load_col:
        s1, s2 = st.columns(2)
        add_p = s1.slider("Add trips on overcrowded routes (%)", 0, 100, 25)
        cut_p = s2.slider("Remove trips from underused routes (%)", 0, 50, 15)
        t = df[trips_col].astype(float)
        new_t = t.copy()
        new_t[df.predicted == "overcrowded"] = t[df.predicted == "overcrowded"] * (1 + add_p / 100)
        new_t[df.predicted == "underused"] = t[df.predicted == "underused"] * (1 - cut_p / 100)
        load0, load1 = df[load_col], df[load_col] * t / new_t
        hi_, lo_ = load0.quantile(0.75), load0.quantile(0.25)
        res = pd.DataFrame({"Before": [t.sum(), (load0 >= hi_).sum(), (load0 <= lo_).sum()],
                            "After": [new_t.sum(), (load1 >= hi_).sum(), (load1 <= lo_).sum()]},
                           index=["Total trips", "Overcrowded routes", "Underused routes"])
        m1, m2, m3 = st.columns(3)
        m1.metric("Overcrowded routes", int(res.loc["Overcrowded routes", "After"]),
                  int(res.loc["Overcrowded routes", "After"] - res.loc["Overcrowded routes", "Before"]), delta_color="inverse")
        m2.metric("Underused routes", int(res.loc["Underused routes", "After"]),
                  int(res.loc["Underused routes", "After"] - res.loc["Underused routes", "Before"]), delta_color="inverse")
        m3.metric("Total trips", int(res.loc["Total trips", "After"]),
                  int(res.loc["Total trips", "After"] - res.loc["Total trips", "Before"]), delta_color="off")
        long_df = res.iloc[1:3].reset_index().melt(id_vars="index", var_name="Scenario", value_name="Routes")
        st.plotly_chart(px.bar(long_df, x="index", y="Routes", color="Scenario", barmode="group",
                               title="Current vs optimized (simulated)"), width="stretch")
        st.dataframe(res.round(0), width="stretch")
        st.caption("A what-if simulation on estimated load, not measured passenger data.")
    else:
        st.info("Trips or load column not found.")

# ---------- 7. Upload GTFS
with tabs[6]:
    st.write("Upload the three GTFS files of any city for a **quick analysis**: `routes.txt`, `trips.txt`, `stop_times.txt`.")
    files = st.file_uploader("Choose the 3 files", type=["txt", "csv"], accept_multiple_files=True)
    got = {f.name.lower().replace(".csv", ".txt"): f for f in files}
    if all(k in got for k in ["routes.txt", "trips.txt", "stop_times.txt"]):
        with st.spinner("Analyzing..."):
            r_ = pd.read_csv(got["routes.txt"], dtype=str)
            t_ = pd.read_csv(got["trips.txt"], dtype=str, usecols=["route_id", "trip_id"])
            s_ = pd.read_csv(got["stop_times.txt"], dtype=str, usecols=["trip_id", "arrival_time", "stop_id"])
            res_up, hourly_up = analyze_gtfs(r_, t_, s_)
        k1, k2, k3 = st.columns(3)
        for k, t_name in zip([k1, k2, k3], ["overcrowded", "balanced", "underused"]):
            k.metric(t_name.capitalize(), f"{(res_up.type == t_name).sum():,}")
        st.plotly_chart(px.bar(hourly_up, x="hour", y="trips_active", title="Trips active by hour"), width="stretch")
        st.dataframe(res_up.drop(columns=["activity"]), width="stretch", height=380)
        st.download_button("Download analysis (CSV)", res_up.to_csv(index=False), "uploaded_gtfs_analysis.csv")
        st.caption("Quick rule-based view (load ranking). The trained models are shown in the other tabs.")
    elif files:
        st.warning("Please upload all three files: routes.txt, trips.txt and stop_times.txt.")

# ---------- 8. Model & notes
with tabs[7]:
    st.markdown("### How it works")
    st.markdown("""
1. **Data:** BMTC bus timetable data (GTFS): routes, trips, stops and timings.
2. **Cleaning and features:** times converted to seconds (GTFS has times like 25:30), trips per route, route length, gap between buses, estimated load.
3. **Clustering:** KMeans groups similar routes. DBSCAN finds unusual routes.
4. **Classification:** Random Forest and XGBoost predict overcrowded, balanced or underused.
5. **Suggestions:** for crowded routes, the trips needed to bring the load back to normal. For underused routes, the trips that can be moved (never more than 30%, and at least 2 trips kept). The simulator shows the effect.
""")
    if os.path.exists("model_results.csv"):
        st.markdown("### Model testing results (on routes the models never saw)")
        mr = read("model_results.csv").rename(columns={"Unnamed: 0": "model"})
        st.dataframe(mr, width="stretch")
    st.markdown("""
### Limitations
GTFS has schedules, not passenger counts, so overcrowding is **estimated** from a load score. The trip numbers and the before/after results are estimates from a simulation.
Real passenger or GPS data would make the results stronger.
""")
