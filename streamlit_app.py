import streamlit as st
import requests
import pandas as pd

API = "http://127.0.0.1:8000"

st.set_page_config(
    page_title="F1 Prediction System",
    page_icon="🏎️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# -----------------------------
# Styling
# -----------------------------
st.markdown("""
<style>
.stApp {
    background: linear-gradient(180deg, #ffffff 0%, #f5f6f8 100%);
    color: #111827;
}

.block-container {
    max-width: 1500px;
    padding-top: 1rem;
    padding-bottom: 2rem;
}

h1, h2, h3, p, label, .stMarkdown {
    color: #111827;
}

h1 {
    font-size: 2.8rem !important;
    font-weight: 900 !important;
    letter-spacing: -1px;
}

h2, h3 {
    font-weight: 850 !important;
}

.top-nav {
    height: 72px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    border-bottom: 1px solid #e5e7eb;
    margin-bottom: 24px;
}

.brand-wrap {
    display: flex;
    align-items: center;
    gap: 14px;
}

.brand-mark {
    color: #e10600;
    font-size: 34px;
    font-weight: 950;
    font-style: italic;
    letter-spacing: -3px;
}

.brand-title {
    color: #111827;
    font-size: 22px;
    font-weight: 850;
    line-height: 1.05;
}

.brand-subtitle {
    color: #6b7280;
    font-size: 12px;
    margin-top: 4px;
}

.nav-links {
    display: flex;
    gap: 28px;
    color: #4b5563;
    font-size: 14px;
    font-weight: 650;
}

.nav-active {
    color: #e10600;
}

.selector-card {
    background: #ffffff;
    border: 1px solid #dfe3e8;
    border-radius: 16px;
    padding: 14px 18px 6px;
    box-shadow: 0 5px 20px rgba(17,24,39,.06);
    margin-bottom: 22px;
}

.selector-label {
    color: #111827;
    font-size: 14px;
    font-weight: 800;
}

.hero {
    position: relative;
    padding: 8px 0 12px;
    overflow: hidden;
}

.hero::after {
    content: "F1";
    position: absolute;
    right: 20px;
    top: -48px;
    font-size: 180px;
    font-weight: 950;
    font-style: italic;
    color: rgba(17,24,39,.025);
    pointer-events: none;
}

.round-label {
    color: #e10600;
    font-size: 16px;
    font-weight: 900;
    text-transform: uppercase;
}

.hero-title {
    color: #111827;
    font-size: 42px;
    line-height: 1.05;
    font-weight: 900;
    margin: 6px 0 12px;
}

.hero-meta {
    color: #374151;
    font-size: 15px;
    font-weight: 600;
}

.notice {
    background: #fff5f5;
    border: 1px solid #fecaca;
    border-left: 4px solid #e10600;
    border-radius: 12px;
    color: #7f1d1d;
    padding: 13px 16px;
    font-size: 13px;
    font-weight: 600;
    margin: 18px 0;
}

.metric-card {
    background: #ffffff;
    border: 1px solid #cfd5dc;
    border-left: 5px solid #e10600;
    border-radius: 14px;
    padding: 17px 20px;
    min-height: 98px;
    box-shadow: 0 5px 16px rgba(17,24,39,.08);
    position: relative;
    overflow: hidden;
}

.metric-card::after {
    content: "";
    position: absolute;
    right: -22px;
    bottom: -35px;
    width: 100px;
    height: 100px;
    border-radius: 50%;
    background: rgba(225,6,0,.035);
}

.metric-label {
    color: #6b7280;
    font-size: 13px;
    font-weight: 650;
}

.metric-value {
    color: #111827;
    font-size: 28px;
    font-weight: 850;
    margin-top: 7px;
}

.stTabs [data-baseweb="tab-list"] {
    gap: 4px;
    border-bottom: 1px solid #dfe3e8;
}

.stTabs [data-baseweb="tab"] {
    color: #4b5563;
    font-weight: 750;
    padding: 12px 18px;
}

.stTabs [aria-selected="true"] {
    color: #e10600 !important;
}

.stTabs [data-baseweb="tab-highlight"] {
    background: #e10600 !important;
}

.section-card {
    background: #ffffff;
    border: 1px solid #cfd5dc;
    border-radius: 16px;
    padding: 22px;
    box-shadow: 0 6px 20px rgba(17,24,39,.065);
    margin-top: 16px;
}

.section-title {
    color: #111827;
    font-size: 25px;
    font-weight: 850;
}

.section-subtitle {
    color: #6b7280;
    font-size: 13px;
    margin-top: 4px;
}

[data-testid="stDataFrame"] {
    border: 1px solid #d6dbe1;
    border-radius: 12px;
    overflow: hidden;
    margin-top: 14px;
    box-shadow: 0 3px 12px rgba(17,24,39,.04);
}

.driver-card {
    background: #ffffff;
    border: 1px solid #cbd1d8;
    border-top: 5px solid #e10600;
    border-radius: 16px;
    padding: 24px 26px;
    box-shadow: 0 7px 22px rgba(17,24,39,.09);
    min-height: 285px;
}

.driver-section {
    color: #111827;
    font-size: 21px;
    font-weight: 850;
    margin-bottom: 16px;
}

.driver-position {
    color: #111827;
    font-size: 42px;
    font-weight: 950;
    margin-bottom: 12px;
    letter-spacing: -1px;
}

.driver-stat {
    color: #374151;
    font-size: 14px;
    padding: 7px 10px;
    margin: 2px 0;
    border-radius: 7px;
    background: #f5f6f8;
}

.driver-stat b {
    color: #111827;
}

div[data-baseweb="select"] > div {
    border-radius: 10px !important;
    border: 1px solid #cfd5dc !important;
    background: #ffffff !important;
}

div[data-baseweb="select"] span {
    color: #111827 !important;
}

.stAlert {
    border-radius: 12px;
}

.footer {
    color: #9ca3af;
    font-size: 12px;
    text-align: center;
    padding-top: 20px;
}

.driver-heading {
    display: flex;
    align-items: center;
    gap: 14px;
    background: #ffffff;
    border: 1px solid #cfd5dc;
    border-radius: 14px;
    padding: 17px 20px;
    margin: 18px 0 16px;
    box-shadow: 0 5px 18px rgba(17,24,39,.07);
}
.driver-heading-accent {
    width: 5px;
    height: 46px;
    background: #e10600;
    border-radius: 4px;
}
.driver-heading-name {
    color: #111827;
    font-size: 27px;
    font-weight: 900;
}
.driver-heading-sub {
    color: #6b7280;
    font-size: 13px;
    margin-top: 3px;
}
.detail-grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 22px;
    margin-top: 18px;
}
.detail-card {
    background: #ffffff;
    border: 1px solid #c7cdd4;
    border-top: 5px solid #e10600;
    border-radius: 16px;
    padding: 22px;
    box-shadow: 0 8px 24px rgba(17,24,39,.10);
}
.detail-card-top {
    display: flex;
    align-items: center;
    gap: 10px;
    padding-bottom: 14px;
    margin-bottom: 12px;
    border-bottom: 1px solid #e5e7eb;
}
.detail-icon { font-size: 23px; }
.detail-title {
    color: #111827;
    font-size: 21px;
    font-weight: 850;
}
.position-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    background: #f1f3f5;
    border: 1px solid #e2e5e8;
    border-radius: 10px;
    padding: 13px 15px;
    margin-bottom: 10px;
}
.position-label {
    color: #6b7280;
    font-size: 13px;
    font-weight: 650;
}
.position-value {
    color: #e10600;
    font-size: 30px;
    font-weight: 950;
}
.stat-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    color: #374151;
    background: #f8f9fa;
    border: 1px solid #e8ebee;
    border-radius: 8px;
    padding: 10px 12px;
    margin: 7px 0;
    font-size: 13px;
}
.stat-row strong {
    color: #111827;
    font-weight: 800;
}
@media (max-width: 800px) {
    .detail-grid { grid-template-columns: 1fr; }
}

</style>
""", unsafe_allow_html=True)


# -----------------------------
# API helpers
# -----------------------------
@st.cache_data(ttl=60)
def get_json(endpoint):
    response = requests.get(API + endpoint, timeout=60)
    response.raise_for_status()
    return response.json()


def prediction_list(payload):
    if isinstance(payload, dict):
        return payload.get("predictions", [])
    return []


def format_position(value):
    try:
        return f"P{int(round(float(value)))}"
    except Exception:
        return "-"


def pct(value):
    try:
        return f"{float(value):.1f}%"
    except Exception:
        return "0.0%"


def expected(value):
    try:
        return f"{float(value):.2f}"
    except Exception:
        return "-"


def add_predicted_position(predictions):
    rows = [dict(x) for x in predictions]

    if not rows:
        return pd.DataFrame()

    if not all("predicted_position" in row for row in rows):
        rows.sort(
            key=lambda x: float(
                x.get("expected_position", 999)
            )
        )
        for i, row in enumerate(rows, start=1):
            row["predicted_position"] = i

    return pd.DataFrame(rows)


# -----------------------------
# Check FastAPI
# -----------------------------
try:
    schedule_data = get_json("/api/v1/races/upcoming")
    upcoming_races = schedule_data.get("races", [])
except Exception:
    st.error("FastAPI servisi çalışmıyor.")
    st.code(
        "cd C:\\Users\\berfi\\f1-prediction-backend\n"
        "uvicorn main:app --reload"
    )
    st.stop()

if not upcoming_races:
    st.warning("Gelecek yarış bulunamadı.")
    st.stop()


# -----------------------------
# Race selector
# -----------------------------
race_options = {
    f"R{r['round']} — {r['race_name']} — {r['circuit']} ({r['date']})":
        int(r["round"])
    for r in upcoming_races
}

selected_label = st.selectbox(
    "🏎️ Tahmin yapılacak yarışı seç",
    list(race_options.keys()),
    index=0,
)

selected_round = race_options[selected_label]
selected_race = next(
    r for r in upcoming_races
    if int(r["round"]) == selected_round
)


# -----------------------------
# Generate selected prediction
# -----------------------------
with st.spinner(
    f"R{selected_round} için qualifying ve race tahminleri hazırlanıyor..."
):
    try:
        data = get_json(
            f"/api/v1/predictions/{selected_round}"
        )
    except Exception as e:
        st.error("Bu yarış için tahmin oluşturulamadı.")
        st.exception(e)
        st.stop()


race = data.get("race", {})
qual = data.get("qualifying", {})

race_preds = prediction_list(race)
qual_preds = prediction_list(qual)

circuit = selected_race.get(
    "circuit",
    data.get("circuit", "Unknown")
)
race_name = selected_race.get(
    "race_name",
    data.get("race", "Grand Prix")
)
race_date = selected_race.get("date", "-")

# -----------------------------
# Header
# -----------------------------
st.title("🏎️ F1 Prediction System")
st.subheader(
    f"2026 {race_name} — {circuit}"
)

st.info(
    f"R{selected_round} pre-qualifying modundadır. Yarış tahmini, "
    "qualifying modelinin tahmin ettiği grid pozisyonunu kullanır ve "
    "grid cezası olmadığı varsayılır. Olasılıklar model tabanlı "
    "olasılık tahminleridir."
)

# -----------------------------
# Summary metrics
# -----------------------------
m1, m2, m3, m4 = st.columns(4)

with m1:
    st.metric("Season", "2026")

with m2:
    st.metric("Round", f"R{selected_round}")

with m3:
    st.metric("Race Date", race_date)

with m4:
    st.metric("Drivers", len(race_preds))


# -----------------------------
# Tabs
# -----------------------------
tab1, tab2, tab3 = st.tabs(
    ["🏁 Qualifying", "🏆 Race", "👤 Driver Detail"]
)


# =========================================================
# QUALIFYING
# =========================================================
with tab1:
    st.header("Qualifying Prediction")
    st.markdown(
        '<div class="section-note">'
        "Seçilen yarış için qualifying sıralaması ve model tabanlı "
        "olasılık tahminleri."
        "</div>",
        unsafe_allow_html=True,
    )

    qdf = add_predicted_position(qual_preds)

    if not qdf.empty:
        qdf = qdf.sort_values(
            "predicted_position"
        ).reset_index(drop=True)

        display = pd.DataFrame({
            "Predicted P":
                qdf["predicted_position"].map(format_position),
            "Expected P":
                qdf["expected_position"].map(expected),
            "Pole %":
                qdf["pole_probability"].map(pct),
            "Top 3 %":
                qdf["top3_probability"].map(pct),
            "Top 5 %":
                qdf["top5_probability"].map(pct),
            "Top 10 %":
                qdf["top10_probability"].map(pct),
            "Code":
                qdf["driverCode"],
            "Driver":
                qdf["driverName"],
            "Constructor":
                qdf["constructorId"],
        })

        st.dataframe(
            display,
            use_container_width=True,
            hide_index=True,
            height=760,
        )
    else:
        st.warning("Qualifying tahmini bulunamadı.")


# =========================================================
# RACE
# =========================================================
with tab2:
    st.header("Race Prediction")
    st.markdown(
        '<div class="section-note">'
        "Yarış tahmini, seçilen yarışın predicted qualifying/grid "
        "pozisyonu kullanılarak oluşturulmuştur."
        "</div>",
        unsafe_allow_html=True,
    )

    rdf = add_predicted_position(race_preds)

    if not rdf.empty:
        rdf = rdf.sort_values(
            "predicted_position"
        ).reset_index(drop=True)

        display = pd.DataFrame({
            "Predicted P":
                rdf["predicted_position"].map(format_position),
            "Expected P":
                rdf["expected_position"].map(expected),
            "Win %":
                rdf["win_probability"].map(pct),
            "Podium %":
                rdf["podium_probability"].map(pct),
            "Top 5 %":
                rdf["top5_probability"].map(pct),
            "Top 10 %":
                rdf["top10_probability"].map(pct),
            "Code":
                rdf["driverCode"],
            "Driver":
                rdf["driverName"],
            "Constructor":
                rdf["constructorId"],
        })

        st.dataframe(
            display,
            use_container_width=True,
            hide_index=True,
            height=760,
        )
    else:
        st.warning("Race tahmini bulunamadı.")


# =========================================================
def position(value):
    return format_position(value)


# DRIVER DETAIL
# =========================================================
with tab3:
    combined = {}

    for item in qual_preds:
        if item.get("driverName"):
            combined[item["driverName"]] = item

    for item in race_preds:
        if item.get("driverName"):
            combined[item["driverName"]] = item

    if not combined:
        st.warning("Sürücü tahmini bulunamadı.")
    else:
        selected_driver = st.selectbox(
            "Sürücü seç",
            sorted(combined.keys()),
            key=f"driver_{selected_round}",
        )

        q = next((p for p in qual_preds if p.get("driverName") == selected_driver), None)
        r = next((p for p in race_preds if p.get("driverName") == selected_driver), None)

        if q and "predicted_position" not in q:
            ordered_q = sorted(qual_preds, key=lambda x: float(x.get("expected_position", 999)))
            q = dict(q)
            q["predicted_position"] = next(
                (i for i, item in enumerate(ordered_q, 1)
                 if item.get("driverName") == selected_driver), None
            )

        if r and "predicted_position" not in r:
            ordered_r = sorted(race_preds, key=lambda x: float(x.get("expected_position", 999)))
            r = dict(r)
            r["predicted_position"] = next(
                (i for i, item in enumerate(ordered_r, 1)
                 if item.get("driverName") == selected_driver), None
            )

        def val(obj, key, formatter, default="-"):
            return formatter(obj.get(key)) if obj else default

        st.markdown(
            f"""
            <div class="driver-heading">
                <div class="driver-heading-accent"></div>
                <div>
                    <div class="driver-heading-name">{selected_driver}</div>
                    <div class="driver-heading-sub">R{selected_round} • {race_name} • {circuit}</div>
                </div>
            </div>

            <div class="detail-grid">
                <div class="detail-card">
                    <div class="detail-card-top">
                        <span class="detail-icon">🏁</span>
                        <span class="detail-title">Qualifying</span>
                    </div>
                    <div class="position-row">
                        <span class="position-label">Predicted position</span>
                        <span class="position-value">{val(q, "predicted_position", position)}</span>
                    </div>
                    <div class="stat-row"><span>Expected position</span><strong>{val(q, "expected_position", expected)}</strong></div>
                    <div class="stat-row"><span>Pole probability</span><strong>{val(q, "pole_probability", pct)}</strong></div>
                    <div class="stat-row"><span>Top 3 probability</span><strong>{val(q, "top3_probability", pct)}</strong></div>
                    <div class="stat-row"><span>Top 5 probability</span><strong>{val(q, "top5_probability", pct)}</strong></div>
                    <div class="stat-row"><span>Top 10 probability</span><strong>{val(q, "top10_probability", pct)}</strong></div>
                </div>
                <div class="detail-card">
                    <div class="detail-card-top">
                        <span class="detail-icon">🏆</span>
                        <span class="detail-title">Race</span>
                    </div>
                    <div class="position-row">
                        <span class="position-label">Predicted position</span>
                        <span class="position-value">{val(r, "predicted_position", position)}</span>
                    </div>
                    <div class="stat-row"><span>Expected position</span><strong>{val(r, "expected_position", expected)}</strong></div>
                    <div class="stat-row"><span>Win probability</span><strong>{val(r, "win_probability", pct)}</strong></div>
                    <div class="stat-row"><span>Podium probability</span><strong>{val(r, "podium_probability", pct)}</strong></div>
                    <div class="stat-row"><span>Top 5 probability</span><strong>{val(r, "top5_probability", pct)}</strong></div>
                    <div class="stat-row"><span>Top 10 probability</span><strong>{val(r, "top10_probability", pct)}</strong></div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


# -----------------------------
# Footer
# -----------------------------
st.divider()
st.caption(
    "F1 Prediction System • Random Forest V5 • 2018+ historical data • "
    "SQL Server + Python + FastAPI + Streamlit"
)
