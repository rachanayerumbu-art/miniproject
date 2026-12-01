
import json
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st


# ============================================================
# PATHS AND CONFIGURATION
# ============================================================

FRONTEND_DIR = Path(__file__).resolve().parent
PROJECT_DIR = FRONTEND_DIR

LIVE_FILE = FRONTEND_DIR / "live_training_state.json"
SECURITY_FILE = PROJECT_DIR / "security_round_log.csv"
ATTACK_FILE = PROJECT_DIR / "attack_simulation_log.csv"
ENERGY_FILE = PROJECT_DIR / "energy_federated_rounds.csv"

st.set_page_config(
    page_title="AegisFL | IoT Security Center",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# THEME
# ============================================================

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    :root {
        --bg: #07111f;
        --panel: #0d1b2d;
        --panel2: #10243b;
        --blue: #28a9ff;
        --cyan: #37dcff;
        --green: #35e0a1;
        --red: #ff5576;
        --muted: #8da6c1;
        --white: #edf6ff;
    }

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    .stApp {
        background:
            radial-gradient(circle at 15% 5%, rgba(18,105,190,.18), transparent 28%),
            radial-gradient(circle at 90% 15%, rgba(0,210,255,.09), transparent 25%),
            linear-gradient(135deg, #050c17, #09182a 55%, #07111f);
        color: var(--white);
    }

    [data-testid="stHeader"] {
        background: rgba(5,12,23,.85);
    }

    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #09182a, #07111f);
        border-right: 1px solid rgba(52,157,255,.20);
    }

    [data-testid="stSidebar"] * {
        color: #dcecff;
    }

    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 3rem;
        max-width: 1600px;
    }

    h1, h2, h3 {
        color: #edf7ff !important;
        letter-spacing: -.4px;
    }

    p, label, span {
        color: #c0d2e5;
    }

    .hero {
        position: relative;
        overflow: hidden;
        padding: 28px 30px;
        border-radius: 20px;
        border: 1px solid rgba(46,166,255,.35);
        background: linear-gradient(115deg, rgba(14,46,79,.97), rgba(8,24,43,.97));
        box-shadow: 0 0 35px rgba(0,145,255,.10);
        margin-bottom: 20px;
    }

    .hero:after {
        content: "";
        position: absolute;
        width: 300px;
        height: 300px;
        right: -100px;
        top: -160px;
        border-radius: 50%;
        border: 1px solid rgba(55,220,255,.25);
        box-shadow: 0 0 0 25px rgba(55,220,255,.025),
                    0 0 0 55px rgba(55,220,255,.025);
    }

    .hero-title {
        font-size: 30px;
        font-weight: 800;
        color: #f3faff;
        margin: 0;
    }

    .hero-subtitle {
        color: #9bbbd9;
        font-size: 13px;
        margin-top: 8px;
    }

    .eyebrow {
        color: #37dcff;
        font-size: 10px;
        letter-spacing: 2.5px;
        font-weight: 800;
        margin-bottom: 8px;
    }

    .metric-card {
        background: linear-gradient(145deg, #10243b, #0a192a);
        border: 1px solid rgba(65,157,235,.23);
        border-radius: 15px;
        padding: 17px 18px;
        min-height: 112px;
        box-shadow: 0 8px 25px rgba(0,0,0,.15);
    }

    .metric-label {
        color: #91abc5;
        font-size: 11px;
        text-transform: uppercase;
        letter-spacing: 1px;
    }

    .metric-value {
        color: #f2f9ff;
        font-size: 27px;
        font-weight: 800;
        margin-top: 9px;
    }

    .metric-note {
        color: #6f91b2;
        font-size: 10px;
        margin-top: 3px;
    }

    .section-label {
        color: #e8f5ff;
        font-size: 17px;
        font-weight: 700;
        margin: 12px 0;
    }

    .panel {
        background: rgba(13,29,48,.92);
        border: 1px solid rgba(58,151,226,.20);
        border-radius: 16px;
        padding: 18px;
        margin-bottom: 14px;
    }

    .panel-heading {
        color: #e8f5ff;
        font-size: 14px;
        font-weight: 700;
        margin-bottom: 12px;
    }

    .muted {
        color: #89a6c2;
        font-size: 11px;
    }

    .status-pill {
        display: inline-block;
        padding: 5px 10px;
        border-radius: 30px;
        font-size: 10px;
        font-weight: 800;
        letter-spacing: .7px;
    }

    .status-live {
        color: #4ce6b0;
        background: rgba(53,224,161,.12);
        border: 1px solid rgba(53,224,161,.35);
    }

    .status-wait {
        color: #ffd37a;
        background: rgba(255,190,70,.10);
        border: 1px solid rgba(255,190,70,.30);
    }

    .status-danger {
        color: #ff7790;
        background: rgba(255,85,118,.12);
        border: 1px solid rgba(255,85,118,.35);
    }

    .stButton > button {
        background: linear-gradient(90deg, #087ac8, #16a8e9);
        color: white !important;
        border: 1px solid rgba(88,197,255,.4);
        border-radius: 10px;
        font-weight: 700;
    }

    .stButton > button:hover {
        border-color: #54d7ff;
        box-shadow: 0 0 15px rgba(25,166,255,.3);
    }

    [data-testid="stDataFrame"] {
        border: 1px solid rgba(65,157,235,.20);
        border-radius: 12px;
        overflow: hidden;
    }

    div[data-testid="stMetric"] {
        background: #10243b;
        border: 1px solid rgba(65,157,235,.20);
        padding: 12px;
        border-radius: 12px;
    }

    hr {
        border-color: rgba(72,145,200,.20);
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# DATA LOADING
# ============================================================

def read_json_file():

    if not LIVE_FILE.exists():
        return {}

    try:
        with LIVE_FILE.open("r", encoding="utf-8") as file:
            result = json.load(file)

        return result if isinstance(result, dict) else {}

    except (OSError, json.JSONDecodeError):
        return {}


def read_csv_file(path):

    if not path.exists():
        return pd.DataFrame()

    try:
        return pd.read_csv(path)

    except (
        OSError,
        pd.errors.EmptyDataError,
        pd.errors.ParserError,
    ):
        return pd.DataFrame()


def first_existing_column(df, names):

    for name in names:
        if name in df.columns:
            return name

    return None


def number(value, default=0.0):

    try:
        if pd.isna(value):
            return default

        return float(value)

    except (TypeError, ValueError):
        return default


def percent(value):

    if value is None or pd.isna(value):
        return "N/A"

    return f"{number(value) * 100:.2f}%"


def normalise_status(value):

    return str(value).strip().lower()


def load_all_data():

    live = read_json_file()

    security = read_csv_file(SECURITY_FILE)
    attacks = read_csv_file(ATTACK_FILE)
    energy = read_csv_file(ENERGY_FILE)

    live_security = pd.DataFrame(
        live.get("client_updates", [])
    )

    live_attacks = pd.DataFrame(
        live.get("attack_events", [])
    )

    live_energy = pd.DataFrame(
        live.get("energy_history", [])
    )

    live_metrics = pd.DataFrame(
        live.get("round_metrics", [])
    )

    live_participation = pd.DataFrame(
        live.get("participation_rows", [])
    )

    if live_participation.empty:
        live_participation = energy.copy()

    if not live_security.empty:
        security = live_security

    if not live_attacks.empty:
        attacks = live_attacks

    if not live_energy.empty:
        energy = live_energy

    return {
        "live": live,
        "security": security,
        "attacks": attacks,
        "energy": energy,
        "metrics": live_metrics,
        "participation": live_participation,
    }


# ============================================================
# NORMALISE BACKEND COLUMN NAMES
# ============================================================

def normalise_security(df):

    if df.empty:
        return df

    df = df.copy()

    rename = {
        "Round": "round",
        "Client": "client",
        "Update_Norm": "norm",
        "Threshold": "threshold",
        "Status": "status",
    }

    df.rename(columns=rename, inplace=True)

    return df


def normalise_attacks(df):

    if df.empty:
        return df

    df = df.copy()

    rename = {
        "Attack_Type": "attack_type",
        "Round": "round",
        "Client": "client",
        "Is_Malicious": "is_malicious",
        "Update_Norm": "norm",
        "Security_Status": "status",
    }

    df.rename(columns=rename, inplace=True)

    return df


def normalise_energy(df):

    if df.empty:
        return df

    df = df.copy()

    rename = {
        "Round": "round",
        "Client": "client",
        "Participated": "participated",
        "Energy_Before": "energy_before",
        "Energy_Used": "energy_used",
        "Energy_Remaining": "energy_remaining",
    }

    df.rename(columns=rename, inplace=True)

    return df


def normalise_metrics(df):

    if df.empty:
        return df

    df = df.copy()

    rename = {
        "Round": "round",
        "Accuracy": "accuracy",
        "Precision": "precision",
        "Recall": "recall",
        "F1_Score": "f1",
        "False_Positive_Rate": "fpr",
        "Participating_Clients": "participating_clients",
        "Energy_Used": "energy_used",
    }

    df.rename(columns=rename, inplace=True)

    return df


# ============================================================
# REUSABLE UI COMPONENTS
# ============================================================

def metric_card(label, value, note="", accent="#28a9ff"):

    st.markdown(
        f"""
        <div class="metric-card" style="border-top:2px solid {accent};">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
            <div class="metric-note">{note}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def section_title(title, subtitle=None):

    st.markdown(
        f'<div class="section-label">{title}</div>',
        unsafe_allow_html=True,
    )

    if subtitle:
        st.caption(subtitle)


def show_empty(message):

    st.info(message)


# ============================================================
# CALCULATE SECURITY METRICS
# ============================================================

def calculate_security_summary(security, attacks):

    accepted = 0
    rejected = 0
    malicious_total = 0
    malicious_blocked = 0
    honest_total = 0
    honest_rejected = 0

    if not security.empty and "status" in security.columns:

        statuses = (
            security["status"]
            .astype(str)
            .str.lower()
        )

        accepted = int(statuses.eq("accepted").sum())
        rejected = int(statuses.eq("rejected").sum())

    if not attacks.empty:

        malicious_col = first_existing_column(
            attacks,
            ["is_malicious", "Is_Malicious"],
        )

        status_col = first_existing_column(
            attacks,
            ["status", "Security_Status"],
        )

        if malicious_col and status_col:

            malicious_values = (
                attacks[malicious_col]
                .astype(str)
                .str.lower()
                .isin(["true", "1", "yes"])
            )

            status_values = (
                attacks[status_col]
                .astype(str)
                .str.lower()
            )

            malicious_total = int(malicious_values.sum())

            malicious_blocked = int(
                (
                    malicious_values
                    & status_values.eq("rejected")
                ).sum()
            )

            honest_mask = ~malicious_values

            honest_total = int(honest_mask.sum())

            honest_rejected = int(
                (
                    honest_mask
                    & status_values.eq("rejected")
                ).sum()
            )

    blocking_rate = (
        malicious_blocked / malicious_total
        if malicious_total > 0
        else None
    )

    false_rejection_rate = (
        honest_rejected / honest_total
        if honest_total > 0
        else None
    )

    return {
        "accepted": accepted,
        "rejected": rejected,
        "malicious_total": malicious_total,
        "malicious_blocked": malicious_blocked,
        "blocking_rate": blocking_rate,
        "honest_total": honest_total,
        "honest_rejected": honest_rejected,
        "false_rejection_rate": false_rejection_rate,
    }

# ============================================================
# NETWORK VISUALIZATION
# ============================================================

def render_network(security):

    client_names = [
        "Smart Home",
        "Campus",
        "Industrial",
        "Healthcare",
        "Smart City",
    ]

    client_ids = [
        "client1",
        "client2",
        "client3",
        "client4",
        "client5",
    ]

    status_map = {}

    if not security.empty and "client" in security.columns:

        for client in client_ids:

            records = security[
                security["client"].astype(str).str.lower() == client
            ]

            if not records.empty:

                if "round" in records.columns:
                    records = records.sort_values("round")

                status_map[client] = normalise_status(
                    records.iloc[-1].get("status", "unknown")
                )

    html = """
    <div style="
        background:#081626;
        border:1px solid rgba(51,158,255,.25);
        border-radius:18px;
        padding:20px;
        color:#dcefff;
        font-family:Arial,sans-serif;
    ">

        <div style="text-align:center;margin-bottom:18px;">
            <div style="
                display:inline-block;
                padding:15px 24px;
                border-radius:14px;
                background:#123e60;
                border:1px solid #37dcff;
                color:#37dcff;
                font-weight:bold;
            ">
                CENTRAL FEDERATED SERVER
            </div>
        </div>

        <div style="
            display:grid;
            grid-template-columns:repeat(2,minmax(0,1fr));
            gap:12px;
        ">
    """

    for client, name in zip(client_ids, client_names):

        status = status_map.get(client, "unknown")

        if status == "accepted":
            color = "#35e0a1"
            label = "ACCEPTED"

        elif status == "rejected":
            color = "#ff5576"
            label = "REJECTED"

        else:
            color = "#8da6c1"
            label = "NO RECENT DATA"

        html += f"""
        <div style="
            border:1px solid {color};
            background:#10243b;
            border-radius:12px;
            padding:16px;
            text-align:center;
        ">
            <div style="font-size:22px;color:{color};">●</div>

            <div style="
                font-weight:bold;
                color:#edf6ff;
                margin:8px 0;
            ">
                {name}
            </div>

            <div style="
                font-size:10px;
                color:{color};
                font-weight:bold;
            ">
                {label}
            </div>
        </div>
        """

    html += """
        </div>

        <div style="
            margin-top:16px;
            font-size:11px;
            text-align:center;
            color:#89a6c2;
        ">
            Client status based on recorded security logs
        </div>
    </div>
    """

    st.html(html)


# ============================================================
# FEDERATED WORKFLOW
# ============================================================

def render_workflow():

    stages = [
        ("01", "IOT CLIENTS", "Local training on distributed data"),
        ("02", "UPDATE TRANSFER", "Client model updates sent to server"),
        ("03", "SECURITY VALIDATION", "Norm, cosine similarity and deviation checks"),
        ("04", "FEDAVG AGGREGATION", "Trusted updates combined by client data size"),
        ("05", "GLOBAL MODEL", "Updated global model for the next round"),
    ]

    html = ""

    for index, (number_text, title, description) in enumerate(stages):

        html += f"""
        <div style="
            display:flex;
            align-items:center;
            gap:14px;
            padding:13px;
            margin:7px 0;
            border:1px solid rgba(47,157,232,.24);
            border-radius:12px;
            background:linear-gradient(90deg,#102944,#0b1b2e);
        ">
            <div style="
                width:36px;
                height:36px;
                display:flex;
                align-items:center;
                justify-content:center;
                border-radius:10px;
                background:#123e61;
                color:#55d6ff;
                font-weight:800;
            ">
                {number_text}
            </div>

            <div style="flex:1">
                <div style="
                    color:#eaf7ff;
                    font-size:12px;
                    font-weight:800;
                ">
                    {title}
                </div>

                <div style="
                    color:#89a9c7;
                    font-size:10px;
                    margin-top:4px;
                ">
                    {description}
                </div>
            </div>

            <div style="color:#36c8ff;font-size:18px;">●</div>
        </div>
        """

        if index < len(stages) - 1:

            html += """
            <div style="
                margin-left:27px;
                color:#2da9e8;
                font-size:17px;
            ">
                ↓
            </div>
            """

    st.html(html)


# ============================================================
# BUILD FINAL REPORT
# ============================================================

def build_report(
    live,
    security,
    attacks,
    energy,
    metrics,
    summary,
):

    report = {
        "Generated_At": datetime.now().isoformat(timespec="seconds"),
        "Training_Status": live.get("status", "Unknown"),
        "Current_Round": live.get("current_round", "Unknown"),
        "Total_Rounds": live.get("total_rounds", "Unknown"),
        "Accepted_Updates": summary["accepted"],
        "Rejected_Updates": summary["rejected"],
        "Malicious_Updates": summary["malicious_total"],
        "Malicious_Updates_Blocked": summary["malicious_blocked"],
        "Blocking_Rate": summary["blocking_rate"],
        "Honest_Updates": summary["honest_total"],
        "Honest_Updates_Rejected": summary["honest_rejected"],
        "False_Rejection_Rate": summary["false_rejection_rate"],
    }

    final_metrics = live.get("final_metrics", {})

    if isinstance(final_metrics, dict):

        for key, value in final_metrics.items():
            report[f"Final_{key}"] = value

    elif not metrics.empty:

        last = metrics.iloc[-1]

        for key in ["accuracy", "precision", "recall", "f1", "fpr"]:

            if key in metrics.columns:
                report[f"Final_{key}"] = number(last[key])

    if not energy.empty:

        energy_col = first_existing_column(
            energy,
            ["energy_used", "Energy_Used", "total_energy"],
        )

        if energy_col:

            report["Total_Simulated_Energy"] = number(
                pd.to_numeric(
                    energy[energy_col],
                    errors="coerce",
                ).sum()
            )

    return pd.DataFrame(
        [
            {"Metric": key, "Value": value}
            for key, value in report.items()
        ]
    )


# ============================================================
# LOAD AND NORMALISE ALL SOURCES
# ============================================================

data = load_all_data()

live = data["live"]

security = normalise_security(data["security"])
participation = data["participation"].copy()
attacks = normalise_attacks(data["attacks"])
energy = normalise_energy(data["energy"])
metrics = normalise_metrics(data["metrics"])

summary = calculate_security_summary(
    security,
    attacks,
)


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    st.markdown(
        """
        <div style="padding:8px 0 20px 0;">
            <div style="font-size:27px;font-weight:800;color:#f0f8ff;">
                ◈ AEGIS<span style="color:#35cfff;">FL</span>
            </div>

            <div style="font-size:10px;letter-spacing:2px;color:#82a8ca;">
                FEDERATED IOT DEFENCE
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("---")

    page = st.radio(
        "NAVIGATION",
        [
            "Security Overview",
            "Network & Data Flow",
            "Attack Monitoring",
            "Federated Clients",
            "Energy Monitoring",
            "Performance & Report",
        ],
    )

    st.markdown("---")

    st.markdown("**EXPERIMENT CONFIGURATION**")

    st.caption("Clients: 5")
    st.caption("Communication rounds: 5")
    st.caption("Local epochs: 3")
    st.caption("Model: SGDClassifier")
    st.caption("Aggregation: FedAvg")

    st.markdown("---")

    st.caption("AEGISFL • IoT Intrusion Detection")
    st.caption("Security-aware federated learning")


# ============================================================
# HEADER
# ============================================================

status = str(live.get("status", "Waiting for training data"))

current_round = live.get("current_round", 0)
total_rounds = live.get("total_rounds", 5)

is_running = status.lower() in [
    "running",
    "in progress",
    "training",
]

pill_class = "status-live" if is_running else "status-wait"

st.markdown(
    f"""
    <div class="hero">
        <div class="eyebrow">AI-POWERED IOT THREAT INTELLIGENCE</div>

        <div class="hero-title">
            Federated Security Operations Center
        </div>

        <div class="hero-subtitle">
            Distributed intrusion detection • Malicious update
            validation • Secure model aggregation
        </div>

        <div style="margin-top:18px;">
            <span class="status-pill {pill_class}">
                ● {status.upper()}
            </span>

            <span style="
                color:#9ab9d6;
                font-size:11px;
                margin-left:12px;
            ">
                ROUND {current_round} / {total_rounds}
            </span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# SECURITY OVERVIEW
# ============================================================

def page_overview():

    section_title(
        "LIVE SECURITY OVERVIEW",
        "Current experiment status and security decisions",
    )

    total_updates = summary["accepted"] + summary["rejected"]

    blocking = (
        percent(summary["blocking_rate"])
        if summary["blocking_rate"] is not None
        else "N/A"
    )

    false_rejection = (
        percent(summary["false_rejection_rate"])
        if summary["false_rejection_rate"] is not None
        else "N/A"
    )

    columns = st.columns(4)

    cards = [
        (
            "CLIENT UPDATES",
            str(total_updates),
            "Recorded security decisions",
            "#28a9ff",
        ),
        (
            "ACCEPTED UPDATES",
            str(summary["accepted"]),
            "Trusted updates",
            "#35e0a1",
        ),
        (
            "REJECTED UPDATES",
            str(summary["rejected"]),
            "Rejected by security validation",
            "#ff5576",
        ),
        (
            "ATTACK BLOCKING RATE",
            blocking,
            "Based on labelled malicious updates",
            "#37dcff",
        ),
    ]

    for col, card in zip(columns, cards):

        with col:
            metric_card(*card)

    st.markdown("")

    left, right = st.columns([1.65, 1])

    with left:

        section_title("FEDERATED NETWORK ACTIVITY")
        render_network(security)

    with right:

        section_title("SECURITY WORKFLOW")
        render_workflow()

    st.markdown("")

    section_title("SECURITY EVENT SUMMARY")

    if not security.empty:

        display = security.copy()

        st.dataframe(
            display.tail(15),
            use_container_width=True,
            hide_index=True,
        )

    else:

        show_empty(
            "No security log found yet. Run your experiment "
            "with --security-aware to generate security_round_log.csv."
        )

    st.markdown("")

    c1, c2 = st.columns(2)

    with c1:

        metric_card(
            "FALSE REJECTION RATE",
            false_rejection,
            "Honest updates rejected / total honest updates",
            "#ffb45e",
        )

    with c2:

        metric_card(
            "TOTAL ATTACK ATTEMPTS",
            str(summary["malicious_total"]),
            "Based on labelled malicious updates in attack log",
            "#ff5576",
        )

# ============================================================
# NETWORK AND DATA FLOW PAGE
# ============================================================

def page_network():

    section_title(
        "NETWORK & DATA TRANSFER",
        "Visual representation of federated model-update communication",
    )

    render_network(security)

    st.markdown("")

    left, right = st.columns(2)

    with left:

        section_title("DATA FLOW")
        render_workflow()

    with right:

        section_title("TRANSFER DETAILS")

        st.markdown(
            """
            <div class="panel">
                <div class="panel-heading">Client → Server</div>
                <div class="muted">
                    Local model updates are submitted by participating
                    clients to the central aggregation process.
                </div>

                <br>

                <div class="panel-heading">Security Validation</div>
                <div class="muted">
                    The update detector checks update norms,
                    cosine similarity and deviation.
                </div>

                <br>

                <div class="panel-heading">Server → Clients</div>
                <div class="muted">
                    The aggregated global model is used as the
                    starting model for the next communication round.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    section_title("CLIENT TRANSFER HISTORY")

    if not security.empty:

        cols = [
            c for c in
            ["round", "client", "norm", "threshold", "status"]
            if c in security.columns
        ]

        if cols:

            display = security[cols].copy()

            if "round" in display.columns:

                display["round"] = pd.to_numeric(
                    display["round"],
                    errors="coerce",
                )

                display = display.sort_values(
                    "round",
                    ascending=False,
                )

            st.dataframe(
                display,
                use_container_width=True,
                hide_index=True,
            )

        else:

            st.dataframe(
                security,
                use_container_width=True,
                hide_index=True,
            )

    else:

        show_empty("No transfer decision records are available.")


# ============================================================
# ATTACK MONITORING PAGE
# ============================================================

def page_attacks():

    section_title(
        "THREAT DETECTION CENTRE",
        "Monitor simulated malicious updates and security decisions",
    )

    if attacks.empty:

        st.warning(
            "Attack log not found. Run a security-aware attack "
            "experiment to populate this section."
        )

    else:

        attack_type_col = first_existing_column(
            attacks,
            ["attack_type", "Attack_Type"],
        )

        if attack_type_col:

            counts = (
                attacks[attack_type_col]
                .astype(str)
                .value_counts()
                .rename_axis("Attack Type")
                .reset_index(name="Updates")
            )

            left, right = st.columns([1, 1])

            with left:

                section_title("ATTACK TYPE DISTRIBUTION")

                st.bar_chart(
                    counts.set_index("Attack Type")
                )

            with right:

                section_title("BLOCKING PERFORMANCE")

                metric_card(
                    "MALICIOUS UPDATES BLOCKED",
                    str(summary["malicious_blocked"]),
                    f"Out of {summary['malicious_total']} labelled malicious updates",
                    "#35e0a1",
                )

                st.markdown("")

                metric_card(
                    "BLOCKING RATE",
                    percent(summary["blocking_rate"]),
                    "Rejected malicious updates / malicious updates",
                    "#37dcff",
                )

        st.markdown("")

        section_title("ATTACK EVENT LOG")

        st.dataframe(
            attacks,
            use_container_width=True,
            hide_index=True,
        )

    st.markdown("")

    section_title("DETECTION INTERPRETATION")

    st.markdown(
        """
        <div class="panel">
            <div class="panel-heading">Scale attack</div>
            <div class="muted">
                A malicious client submits an update with an
                unusually large magnitude. The norm-based detector
                can flag extreme updates.
            </div>

            <hr>

            <div class="panel-heading">Sign-flip attack</div>
            <div class="muted">
                A malicious client reverses the direction of its
                model update. Directional and deviation checks
                are used to identify suspicious updates.
            </div>

            <hr>

            <div class="panel-heading">False rejection monitoring</div>
            <div class="muted">
                Honest clients rejected by the detector are counted
                separately. A high blocking rate alone does not
                establish good security if honest updates are also
                rejected.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ============================================================
# FEDERATED CLIENT MONITORING PAGE
# ============================================================

def page_clients():

    section_title(
        "FEDERATED CLIENT MONITOR",
        "Client participation and latest available update decisions",
    )

    clients = [f"client{i}" for i in range(1, 6)]

    rows = []

    for client in clients:

        client_security = pd.DataFrame()

        if not security.empty and "client" in security.columns:

            client_security = security[
                security["client"].astype(str).str.lower() == client
            ]

        latest_status = "No security record"
        latest_norm = None
        latest_round = None

        if not client_security.empty:

            if "round" in client_security.columns:

                client_security = client_security.sort_values("round")

            last = client_security.iloc[-1]

            latest_status = str(last.get("status", "Unknown"))
            latest_norm = last.get("norm")
            latest_round = last.get("round")

        participation_status = "Unknown"

        if not energy.empty and "client" in energy.columns:

            client_energy = energy[
                energy["client"].astype(str).str.lower() == client
            ]

            if (
                not client_energy.empty
                and "participated" in client_energy.columns
            ):

                participation_status = (
                    "Participating"
                    if client_energy["participated"]
                    .astype(str)
                    .str.lower()
                    .isin(["true", "1", "yes"])
                    .iloc[-1]
                    else "Not selected"
                )

        rows.append({
            "Client": client,
            "Latest Status": latest_status,
            "Latest Update Norm": latest_norm,
            "Latest Round": latest_round,
            "Energy Participation": participation_status,
        })

    client_df = pd.DataFrame(rows)

    st.dataframe(
        client_df,
        use_container_width=True,
        hide_index=True,
    )

    st.markdown("")

    section_title("UPDATE NORM COMPARISON")

    if (
        not security.empty
        and {"client", "norm"}.issubset(security.columns)
    ):

        norm_df = security.copy()

        norm_df["norm"] = pd.to_numeric(
            norm_df["norm"],
            errors="coerce",
        )

        if "round" in norm_df.columns:

            norm_df["Client / Round"] = (
                norm_df["client"].astype(str)
                + " / R"
                + norm_df["round"].astype(str)
            )

            st.bar_chart(
                norm_df.set_index("Client / Round")["norm"]
            )

        else:

            st.bar_chart(
                norm_df.set_index("client")["norm"]
            )

    else:

        show_empty(
            "Update norm history will appear when security logs exist."
        )


# ============================================================
# ENERGY MONITORING PAGE
# ============================================================

def page_energy():

    section_title(
        "ENERGY INTELLIGENCE",
        "Simulated client energy use and participation",
    )

    if energy.empty:

        st.warning(
            "No energy log found. Run your experiment with "
            "--energy-aware to generate energy_federated_rounds.csv."
        )

        return

    energy_used_col = first_existing_column(
        energy,
        ["energy_used", "Energy_Used"],
    )

    remaining_col = first_existing_column(
        energy,
        ["energy_remaining", "Energy_Remaining"],
    )

    round_col = first_existing_column(
        energy,
        ["round", "Round"],
    )

    client_col = first_existing_column(
        energy,
        ["client", "Client"],
    )

    if energy_used_col:

        energy[energy_used_col] = pd.to_numeric(
            energy[energy_used_col],
            errors="coerce",
        ).fillna(0)

        total_energy = energy[energy_used_col].sum()

        metric_card(
            "TOTAL SIMULATED ENERGY USED",
            f"{total_energy:.4f}",
            "Sum of energy usage recorded in the experiment",
            "#37dcff",
        )

    st.markdown("")

    if round_col and energy_used_col:

        by_round = (
            energy.groupby(round_col)[energy_used_col]
            .sum()
            .reset_index()
        )

        by_round.columns = ["Round", "Energy Used"]

        section_title("ENERGY CONSUMPTION PER ROUND")

        st.line_chart(
            by_round.set_index("Round")
        )

    if client_col and energy_used_col:

        by_client = (
            energy.groupby(client_col)[energy_used_col]
            .sum()
            .reset_index()
        )

        by_client.columns = ["Client", "Energy Used"]

        section_title("ENERGY CONSUMPTION PER CLIENT")

        st.bar_chart(
            by_client.set_index("Client")
        )

    if remaining_col:

        section_title("REMAINING CLIENT ENERGY")

        remaining = energy.copy()

        if round_col:
            remaining = remaining.sort_values(round_col)

        if client_col:

            latest = remaining.groupby(
                client_col,
                as_index=False,
            ).tail(1)

            st.bar_chart(
                latest.set_index(client_col)[remaining_col]
            )

    section_title("ENERGY LOG")

    st.dataframe(
        energy,
        use_container_width=True,
        hide_index=True,
    )


# ============================================================
# PERFORMANCE AND FINAL REPORT
# ============================================================

def page_report():

    section_title(
        "MODEL PERFORMANCE & FINAL REPORT",
        "Experiment evaluation and downloadable evidence",
    )

    final_metrics = live.get("final_metrics", {})

    if isinstance(final_metrics, dict) and final_metrics:

        metric_aliases = {
            "accuracy": ["Accuracy", "accuracy"],
            "precision": ["Precision", "precision"],
            "recall": ["Recall", "recall"],
            "f1": ["F1_Score", "f1", "F1"],
            "fpr": ["False_Positive_Rate", "fpr"],
        }

        cols = st.columns(5)

        for col, (label, aliases) in zip(
            cols,
            metric_aliases.items(),
        ):

            value = None

            for alias in aliases:

                if alias in final_metrics:
                    value = final_metrics[alias]
                    break

            with col:

                metric_card(
                    label.upper(),
                    percent(value) if value is not None else "N/A",
                    "Final independent test result",
                )

    elif not metrics.empty:

        last = metrics.iloc[-1]

        metric_cols = [
            ("ACCURACY", "accuracy"),
            ("PRECISION", "precision"),
            ("RECALL", "recall"),
            ("F1 SCORE", "f1"),
        ]

        cols = st.columns(4)

        for col, (label, key) in zip(cols, metric_cols):

            with col:

                value = last.get(key)

                metric_card(
                    label,
                    percent(value),
                    "Latest available round",
                )

    else:

        show_empty(
            "Round-by-round performance metrics are not currently "
            "saved by the existing backend. They will appear after "
            "the live metrics integration is added."
        )

    st.markdown("")

    section_title("PERFORMANCE HISTORY")

    if not metrics.empty:

        plot_columns = [
            key
            for key in ["accuracy", "precision", "recall", "f1"]
            if key in metrics.columns
        ]

        if plot_columns and "round" in metrics.columns:

            chart = metrics.copy()

            for column in plot_columns:

                chart[column] = pd.to_numeric(
                    chart[column],
                    errors="coerce",
                )

            st.line_chart(
                chart.set_index("round")[plot_columns]
            )

        else:

            st.caption(
                "Metrics are available, but the round or chart columns "
                "required for the performance graph are missing."
            )

    else:

        st.caption(
            "The current backend does not save round-by-round metrics "
            "to CSV. Metrics will appear when the live metrics "
            "integration is added."
        )

    st.markdown("")

    section_title("CONFUSION MATRIX")

    confusion = live.get("confusion_matrix")

    if (
        isinstance(confusion, list)
        and len(confusion) == 2
        and all(
            isinstance(row, list) and len(row) == 2
            for row in confusion
        )
    ):

        cm = pd.DataFrame(
            confusion,
            index=["Actual Normal", "Actual DDoS"],
            columns=["Predicted Normal", "Predicted DDoS"],
        )

        st.dataframe(
            cm,
            use_container_width=True,
        )

    else:

        st.caption(
            "Confusion matrix will appear when the backend publishes "
            "its final evaluation values."
        )

    st.markdown("")

    section_title("DOWNLOAD EXPERIMENT REPORT")

    report = build_report(
        live,
        security,
        attacks,
        energy,
        metrics,
        summary,
    )

    csv_bytes = report.to_csv(index=False).encode("utf-8")

    st.download_button(
        label="⬇ Download Final Experiment Report (CSV)",
        data=csv_bytes,
        file_name="federated_security_final_report.csv",
        mime="text/csv",
        use_container_width=True,
    )

    col1, col2, col3 = st.columns(3)

    with col1:

        if not security.empty:

            st.download_button(
                "Download Security Log",
                security.to_csv(index=False).encode("utf-8"),
                "security_round_log.csv",
                "text/csv",
                use_container_width=True,
            )

    with col2:

        if not attacks.empty:

            st.download_button(
                "Download Attack Log",
                attacks.to_csv(index=False).encode("utf-8"),
                "attack_simulation_log.csv",
                "text/csv",
                use_container_width=True,
            )

    with col3:

        if not energy.empty:

            st.download_button(
                "Download Energy Log",
                energy.to_csv(index=False).encode("utf-8"),
                "energy_federated_rounds.csv",
                "text/csv",
                use_container_width=True,
            )

    st.markdown("")

    section_title("REPORT PREVIEW")

    report_display = report.copy()

    # Avoid mixed data types in the report Value column.
    report_display["Value"] = report_display["Value"].apply(str)

    st.dataframe(
        report_display,
        use_container_width=True,
        hide_index=True,
    )


# ============================================================
# PAGE ROUTER
# ============================================================

def render_page():

    if page == "Security Overview":
        page_overview()

    elif page == "Network & Data Flow":
        page_network()

    elif page == "Attack Monitoring":
        page_attacks()

    elif page == "Federated Clients":
        page_clients()

    elif page == "Energy Monitoring":
        page_energy()

    elif page == "Performance & Report":
        page_report()


# ============================================================
# LIVE REFRESH
# ============================================================

if hasattr(st, "fragment"):

    @st.fragment(run_every="2s")
    def live_page():
        render_page()

    live_page()

else:

    st.warning(
        "Automatic refresh needs a recent Streamlit version. "
        "Upgrade using: python -m pip install --upgrade streamlit"
    )

    if st.button("Refresh Dashboard"):
        st.rerun()

    render_page()


# ============================================================
# FOOTER
# ============================================================

st.markdown("---")

st.markdown(
    """
    <div style="
        text-align:center;
        color:#6889a8;
        font-size:10px;
        letter-spacing:1px;
        padding:8px;
    ">
        AEGISFL • FEDERATED IOT INTRUSION DETECTION
        <br>
        SECURE UPDATES · TRUSTED AGGREGATION · ENERGY AWARENESS
    </div>
    """,
    unsafe_allow_html=True,
)
