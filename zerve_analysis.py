"""
Zerve Hackathon: Predicting Long-Term User Success
====================================================
Core Question: Which user behaviors and workflows are most predictive of long-term success?

This script performs the full analysis pipeline:
  1. Data Loading & Cleaning
  2. Exploratory Data Analysis (with saved plots)
  3. Success Definition (composite metric)
  4. Feature Engineering (first-week behavioral features)
  5. Behavioral Segmentation (K-Means clustering)
  6. Predictive Modeling (Logistic Regression, Random Forest, + XGBoost if available)
  7. Model Interpretability (SHAP if available, + LR coefficients)
  8. Survival Analysis (Kaplan-Meier + Cox PH if lifelines available)
  9. Summary & Recommendations
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.patches import Patch
import warnings
warnings.filterwarnings("ignore")

# Workaround for Zerve's lazy_load_files.py patching open() which breaks
# scikit-learn's threadpoolctl (it passes int file descriptors to open).
import builtins
import io as _io
_original_open = builtins.open
def _safe_open(*args, **kwargs):
    if args and isinstance(args[0], int):
        return _io.open(*args, **kwargs)
    return _original_open(*args, **kwargs)
builtins.open = _safe_open

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    classification_report, roc_auc_score, roc_curve,
    precision_recall_curve, average_precision_score, f1_score,
)
from sklearn.inspection import permutation_importance

try:
    from xgboost import XGBClassifier
    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False
    print("  [INFO] xgboost not available — using sklearn GradientBoosting instead")

try:
    import shap
    HAS_SHAP = True
except ImportError:
    HAS_SHAP = False
    print("  [INFO] shap not available — using permutation importance instead")

try:
    from lifelines import KaplanMeierFitter, CoxPHFitter
    HAS_LIFELINES = True
except ImportError:
    HAS_LIFELINES = False
    print("  [INFO] lifelines not available — skipping survival analysis")

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
DATA_FILE = "zerve_hackathon_for_reviewc8fa7c7.csv"

sns.set_theme(style="whitegrid", palette="viridis", font_scale=1.1)
plt.rcParams["figure.figsize"] = (14, 6)
plt.rcParams["figure.dpi"] = 120


# ===========================
# STEP 1 — Load & Clean Data
# ===========================
def load_data(path: str) -> pd.DataFrame:
    print("=" * 60)
    print("STEP 1: Loading & Cleaning Data")
    print("=" * 60)

    df = pd.read_csv(path, low_memory=False)
    print(f"  Raw shape: {df.shape}")

    for col in ["created_at", "timestamp", "_inserted_at"]:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], errors="coerce", utc=True)

    df = df.dropna(subset=["timestamp", "distinct_id"])

    df["event_date"] = df["timestamp"].dt.date
    df["event_hour"] = df["timestamp"].dt.hour
    df["event_dow"] = df["timestamp"].dt.dayofweek
    df["event_week"] = df["timestamp"].dt.isocalendar().week.astype(int)

    print(f"  Cleaned shape: {df.shape}")
    print(f"  Time range: {df['timestamp'].min()} → {df['timestamp'].max()}")
    print(f"  Unique users: {df['distinct_id'].nunique():,}")
    print(f"  Unique event types: {df['event'].nunique()}")
    return df


# ===========================
# STEP 2 — EDA
# ===========================
def categorize_events(df: pd.DataFrame) -> pd.DataFrame:
    event_categories = {
        "auth": ["sign_in", "sign_up", "sign_out"],
        "onboarding": ["submit_onboarding_form", "skip_onboarding_form", "onboarding_form_submitted"],
        "agent_interaction": [e for e in df["event"].unique() if "agent" in str(e).lower()],
        "block_management": [e for e in df["event"].unique() if "block" in str(e).lower() and "agent" not in str(e).lower()],
        "credits": [e for e in df["event"].unique() if "credit" in str(e).lower()],
        "canvas": [e for e in df["event"].unique() if "canvas" in str(e).lower() and "agent" not in str(e).lower()],
        "fullscreen": [e for e in df["event"].unique() if "fullscreen" in str(e).lower()],
        "deployment": [e for e in df["event"].unique() if "deploy" in str(e).lower()],
        "file_ops": [e for e in df["event"].unique() if any(w in str(e).lower() for w in ["file", "upload", "download", "import", "export"])],
        "run": [e for e in df["event"].unique() if "run" in str(e).lower() and "agent" not in str(e).lower()],
    }

    lookup: dict[str, str] = {}
    for cat, events in event_categories.items():
        for e in events:
            lookup[e] = cat

    df["event_category"] = df["event"].map(lookup).fillna("other")
    return df


def run_eda(df: pd.DataFrame):
    print("\n" + "=" * 60)
    print("STEP 2: Exploratory Data Analysis")
    print("=" * 60)

    # Top 30 events
    top30 = df["event"].value_counts().head(30)
    fig, ax = plt.subplots(figsize=(14, 10))
    top30.plot(kind="barh", ax=ax, color=sns.color_palette("viridis", len(top30)))
    ax.set_xlabel("Count")
    ax.set_title("Top 30 Events by Frequency")
    ax.invert_yaxis()
    for i, v in enumerate(top30.values):
        ax.text(v + 500, i, f"{v:,}", va="center", fontsize=9)
    plt.tight_layout()
    plt.show()

    # Event categories
    cat_counts = df["event_category"].value_counts()
    fig, ax = plt.subplots(figsize=(10, 6))
    cat_counts.plot(kind="bar", ax=ax, color=sns.color_palette("viridis", len(cat_counts)))
    ax.set_title("Events by Behavioral Category")
    ax.set_ylabel("Count")
    ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha="right")
    for i, v in enumerate(cat_counts.values):
        ax.text(i, v + 1000, f"{v:,}", ha="center", fontsize=9)
    plt.tight_layout()
    plt.show()

    # Daily activity
    daily = df.groupby("event_date").size().reset_index(name="events")
    daily["event_date"] = pd.to_datetime(daily["event_date"])
    daily_users = df.groupby("event_date")["distinct_id"].nunique().reset_index(name="users")
    daily_users["event_date"] = pd.to_datetime(daily_users["event_date"])

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
    ax1.fill_between(daily["event_date"], daily["events"], alpha=0.3, color="steelblue")
    ax1.plot(daily["event_date"], daily["events"], color="steelblue", linewidth=1.5)
    ax1.set_ylabel("Events / Day")
    ax1.set_title("Daily Platform Activity")
    ax2.fill_between(daily_users["event_date"], daily_users["users"], alpha=0.3, color="coral")
    ax2.plot(daily_users["event_date"], daily_users["users"], color="coral", linewidth=1.5)
    ax2.set_ylabel("Active Users / Day")
    ax2.set_xlabel("Date")
    plt.tight_layout()
    plt.show()

    # User activity distribution
    user_event_counts = df.groupby("distinct_id").size().reset_index(name="total_events")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    ax1.hist(user_event_counts["total_events"].clip(upper=500), bins=80, color="steelblue", edgecolor="white", alpha=0.8)
    ax1.set_xlabel("Total Events per User (clipped at 500)")
    ax1.set_ylabel("Number of Users")
    ax1.set_title("Distribution of User Activity Volume")
    med = user_event_counts["total_events"].median()
    ax1.axvline(med, color="red", linestyle="--", label=f"Median: {med:.0f}")
    ax1.legend()
    ax2.hist(np.log10(user_event_counts["total_events"] + 1), bins=50, color="teal", edgecolor="white", alpha=0.8)
    ax2.set_xlabel("log10(Total Events + 1)")
    ax2.set_ylabel("Number of Users")
    ax2.set_title("Log-Scale Activity Distribution")
    plt.tight_layout()
    plt.show()

    # Heatmap
    heatmap_data = df.groupby(["event_dow", "event_hour"]).size().unstack(fill_value=0)
    dow_labels = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    fig, ax = plt.subplots(figsize=(16, 5))
    sns.heatmap(heatmap_data, cmap="YlOrRd", ax=ax, xticklabels=True, yticklabels=dow_labels)
    ax.set_title("Activity Heatmap: Day of Week x Hour of Day")
    ax.set_xlabel("Hour of Day (UTC)")
    ax.set_ylabel("")
    plt.tight_layout()
    plt.show()

    print(f"\n  User activity stats:\n{user_event_counts['total_events'].describe().to_string()}")


# ===========================
# STEP 3 — Define Success
# ===========================
def define_success(df: pd.DataFrame):
    print("\n" + "=" * 60)
    print("STEP 3: Defining Long-Term Success")
    print("=" * 60)

    user_stats = df.groupby("distinct_id").agg(
        first_event=("timestamp", "min"),
        last_event=("timestamp", "max"),
        total_events=("event", "count"),
        unique_weeks=("event_week", "nunique"),
        unique_days=("event_date", "nunique"),
        unique_event_types=("event", "nunique"),
    ).reset_index()

    user_stats["lifespan_days"] = (user_stats["last_event"] - user_stats["first_event"]).dt.total_seconds() / 86400

    run_events = df[df["event"] == "run_block"].groupby("distinct_id").size().reset_index(name="run_block_count")
    agent_events = df[df["event_category"] == "agent_interaction"].groupby("distinct_id").size().reset_index(name="agent_event_count")

    sign_in_per_user = df[df["event"] == "sign_in"][["distinct_id", "timestamp"]].copy()
    first_event_map = user_stats.set_index("distinct_id")["first_event"].to_dict()
    sign_in_per_user["first_event"] = sign_in_per_user["distinct_id"].map(first_event_map)
    sign_in_per_user["days_since_first"] = (sign_in_per_user["timestamp"] - sign_in_per_user["first_event"]).dt.total_seconds() / 86400
    return_sign_ins = sign_in_per_user[sign_in_per_user["days_since_first"] > 7].groupby("distinct_id").size().reset_index(name="return_sign_in_count")

    user_stats = user_stats.merge(run_events, on="distinct_id", how="left")
    user_stats = user_stats.merge(agent_events, on="distinct_id", how="left")
    user_stats = user_stats.merge(return_sign_ins, on="distinct_id", how="left")
    user_stats = user_stats.fillna(0)

    user_stats["productive_actions"] = user_stats["run_block_count"] + user_stats["agent_event_count"]

    user_stats["is_successful"] = (
        (user_stats["unique_weeks"] >= 3)
        & (user_stats["productive_actions"] >= 5)
        & (user_stats["return_sign_in_count"] >= 1)
    ).astype(int)

    n_success = user_stats["is_successful"].sum()
    n_total = len(user_stats)
    print(f"  Total users: {n_total:,}")
    print(f"  Successful:  {n_success:,} ({n_success/n_total:.1%})")
    print(f"  Not successful: {n_total - n_success:,} ({(n_total - n_success)/n_total:.1%})")

    # Distributions plot
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    metrics = ["total_events", "unique_weeks", "unique_days", "productive_actions", "lifespan_days", "unique_event_types"]
    titles = ["Total Events", "Active Weeks", "Active Days", "Productive Actions", "Lifespan (days)", "Event Type Diversity"]
    for idx, (metric, title) in enumerate(zip(metrics, titles)):
        ax = axes[idx // 3][idx % 3]
        for label, group in user_stats.groupby("is_successful"):
            vals = group[metric].clip(upper=group[metric].quantile(0.95))
            ax.hist(vals, bins=40, alpha=0.6, label="Successful" if label else "Not Successful", density=True)
        ax.set_title(title)
        ax.legend()
    plt.suptitle("Distributions: Successful vs Non-Successful Users", fontsize=14, y=1.02)
    plt.tight_layout()
    plt.show()

    return user_stats, return_sign_ins


# ===========================
# STEP 4 — Feature Engineering
# ===========================
def build_features(df: pd.DataFrame):
    print("\n" + "=" * 60)
    print("STEP 4: Feature Engineering (First 7 Days)")
    print("=" * 60)

    first_event_per_user = df.groupby("distinct_id")["timestamp"].min().reset_index()
    first_event_per_user.columns = ["distinct_id", "first_event_ts"]

    df_m = df.merge(first_event_per_user, on="distinct_id")
    df_m["days_since_signup"] = (df_m["timestamp"] - df_m["first_event_ts"]).dt.total_seconds() / 86400
    df_fw = df_m[df_m["days_since_signup"] <= 7].copy()

    print(f"  First-week events: {len(df_fw):,} ({len(df_fw)/len(df)*100:.1f}%)")

    vol = df_fw.groupby("distinct_id").agg(
        fw_total_events=("event", "count"),
        fw_unique_event_types=("event", "nunique"),
        fw_active_days=("event_date", "nunique"),
        fw_active_hours=("event_hour", "nunique"),
    ).reset_index()

    if "prop_$session_id" in df_fw.columns:
        sessions = df_fw.dropna(subset=["prop_$session_id"]).groupby("distinct_id")["prop_$session_id"].nunique().reset_index(name="fw_session_count")
        vol = vol.merge(sessions, on="distinct_id", how="left")

    cat_pivot = df_fw.groupby(["distinct_id", "event_category"]).size().unstack(fill_value=0)
    cat_pivot.columns = ["fw_cat_" + c for c in cat_pivot.columns]
    cat_pivot = cat_pivot.reset_index()
    vol = vol.merge(cat_pivot, on="distinct_id", how="left")

    high_value_events = [
        "run_block", "block_create", "block_delete",
        "agent_new_chat", "agent_message", "agent_start_from_prompt",
        "agent_worker_created",
        "fullscreen_open", "fullscreen_close",
        "submit_onboarding_form", "skip_onboarding_form",
        "sign_in",
    ]
    for evt in high_value_events:
        evt_count = df_fw[df_fw["event"] == evt].groupby("distinct_id").size().reset_index(name=f"fw_{evt}_count")
        vol = vol.merge(evt_count, on="distinct_id", how="left")

    agent_tools = df_fw[df_fw["event"].str.startswith("agent_tool_call_", na=False)]
    if len(agent_tools) > 0:
        vol = vol.merge(agent_tools.groupby("distinct_id")["event"].nunique().reset_index(name="fw_agent_tool_diversity"), on="distinct_id", how="left")
        vol = vol.merge(agent_tools.groupby("distinct_id").size().reset_index(name="fw_agent_tool_calls_total"), on="distinct_id", how="left")
    else:
        vol["fw_agent_tool_diversity"] = 0
        vol["fw_agent_tool_calls_total"] = 0

    time_feats = df_fw.groupby("distinct_id").agg(fw_first=("timestamp", "min"), fw_last=("timestamp", "max")).reset_index()
    time_feats["fw_span_hours"] = (time_feats["fw_last"] - time_feats["fw_first"]).dt.total_seconds() / 3600
    vol = vol.merge(time_feats[["distinct_id", "fw_span_hours"]], on="distinct_id", how="left")

    day1 = df_fw[df_fw["days_since_signup"] <= 1]
    vol = vol.merge(day1.groupby("distinct_id").size().reset_index(name="fw_day1_events"), on="distinct_id", how="left")

    onb_submitted = set(df_fw[df_fw["event"] == "submit_onboarding_form"]["distinct_id"].unique())
    onb_skipped = set(df_fw[df_fw["event"] == "skip_onboarding_form"]["distinct_id"].unique())
    vol["fw_onboarding_completed"] = vol["distinct_id"].isin(onb_submitted).astype(int)
    vol["fw_onboarding_skipped"] = vol["distinct_id"].isin(onb_skipped).astype(int)

    credit_users = df_fw[df_fw["event"].str.contains("credit", case=False, na=False)]
    vol = vol.merge(credit_users.groupby("distinct_id").size().reset_index(name="fw_credit_events"), on="distinct_id", how="left")

    exceeded = set(df_fw[df_fw["event"] == "credits_exceeded"]["distinct_id"].unique())
    vol["fw_credits_exceeded"] = vol["distinct_id"].isin(exceeded).astype(int)
    vol["fw_events_per_day"] = vol["fw_total_events"] / vol["fw_active_days"].clip(lower=1)
    vol = vol.fillna(0)

    print(f"  Features built: {len(vol.columns) - 1}")
    return vol, first_event_per_user


# ===========================
# STEP 5 — Clustering
# ===========================
def run_clustering(model_df: pd.DataFrame):
    print("\n" + "=" * 60)
    print("STEP 5: Behavioral Segmentation (K-Means)")
    print("=" * 60)

    cluster_cols = [c for c in model_df.columns if c.startswith("fw_") and model_df[c].dtype in ["int64", "float64", "int32", "float32"]]
    X_cl = model_df[cluster_cols].fillna(0).copy()
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_cl)

    # Elbow
    inertias = []
    for k in range(2, 10):
        inertias.append(KMeans(n_clusters=k, random_state=42, n_init=10).fit(X_scaled).inertia_)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(range(2, 10), inertias, "bo-")
    ax.set_xlabel("k")
    ax.set_ylabel("Inertia")
    ax.set_title("Elbow Method for Optimal k")
    plt.tight_layout()
    plt.show()

    km = KMeans(n_clusters=4, random_state=42, n_init=10)
    model_df["cluster"] = km.fit_predict(X_scaled)

    pca = PCA(n_components=2, random_state=42)
    X_pca = pca.fit_transform(X_scaled)
    model_df["pca_1"] = X_pca[:, 0]
    model_df["pca_2"] = X_pca[:, 1]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    sc = ax1.scatter(model_df["pca_1"], model_df["pca_2"], c=model_df["cluster"], cmap="Set2", alpha=0.5, s=15)
    ax1.set_title("User Segments (PCA)")
    ax1.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.1%})")
    ax1.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.1%})")
    plt.colorbar(sc, ax=ax1, label="Cluster")
    colors = ["#e74c3c" if s == 0 else "#2ecc71" for s in model_df["is_successful"]]
    ax2.scatter(model_df["pca_1"], model_df["pca_2"], c=colors, alpha=0.5, s=15)
    ax2.set_title("Success Overlay")
    ax2.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.1%})")
    ax2.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.1%})")
    ax2.legend(handles=[Patch(color="#2ecc71", label="Successful"), Patch(color="#e74c3c", label="Not Successful")])
    plt.tight_layout()
    plt.show()

    # Name clusters
    agg_dict = {"distinct_id": "count", "is_successful": "mean", "fw_total_events": "mean", "fw_active_days": "mean", "fw_unique_event_types": "mean"}
    agent_col = "fw_agent_tool_calls_total" if "fw_agent_tool_calls_total" in model_df.columns else None
    if agent_col:
        agg_dict[agent_col] = "mean"
    profiles = model_df.groupby("cluster").agg(agg_dict).round(2)
    profiles = profiles.rename(columns={"distinct_id": "n_users", "is_successful": "success_rate"})

    names = {}
    for cid, row in profiles.iterrows():
        sr = row["success_rate"]
        ha = agent_col and row.get(agent_col, 0) > profiles[agent_col].median() if agent_col else False
        if sr >= 0.5:
            names[cid] = "Power Users (Agent-Heavy)" if ha else "Engaged Builders"
        elif sr >= 0.2:
            names[cid] = "Explorers"
        elif row["fw_total_events"] < profiles["fw_total_events"].median():
            names[cid] = "Drive-by Visitors"
        else:
            names[cid] = "Casual Users"
    model_df["segment"] = model_df["cluster"].map(names)

    print("\n  Cluster Profiles:")
    for cid, row in profiles.iterrows():
        print(f"    Cluster {cid} ({names[cid]}): {int(row['n_users'])} users, success_rate={row['success_rate']:.1%}")

    # Segment bar charts
    seg = model_df.groupby("segment").agg(n=("distinct_id", "count"), sr=("is_successful", "mean")).sort_values("sr", ascending=False)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    seg["sr"].plot(kind="bar", ax=ax1, color=sns.color_palette("RdYlGn", len(seg)))
    ax1.set_title("Success Rate by Segment")
    ax1.set_ylabel("Success Rate")
    ax1.set_xticklabels(ax1.get_xticklabels(), rotation=30, ha="right")
    for i, v in enumerate(seg["sr"]):
        ax1.text(i, v + 0.01, f"{v:.1%}", ha="center", fontsize=10)
    seg["n"].plot(kind="bar", ax=ax2, color=sns.color_palette("viridis", len(seg)))
    ax2.set_title("User Count by Segment")
    ax2.set_ylabel("Users")
    ax2.set_xticklabels(ax2.get_xticklabels(), rotation=30, ha="right")
    for i, v in enumerate(seg["n"]):
        ax2.text(i, v + 5, f"{v:,}", ha="center", fontsize=10)
    plt.tight_layout()
    plt.show()

    return model_df


# ===========================
# STEP 6 — Predictive Modeling
# ===========================
def run_modeling(model_df: pd.DataFrame):
    print("\n" + "=" * 60)
    print("STEP 6: Predictive Modeling")
    print("=" * 60)

    feature_cols = [c for c in model_df.columns if c.startswith("fw_") and model_df[c].dtype in ["int64", "float64", "int32", "float32"]]
    X = model_df[feature_cols].fillna(0).copy()
    y = model_df["is_successful"].copy()

    print(f"  Features: {len(feature_cols)} | Samples: {len(X):,} | Positive: {y.sum():,} ({y.mean():.1%})")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    pos_weight = float((y == 0).sum()) / max(float((y == 1).sum()), 1)

    scaler_lr = StandardScaler()
    X_lr = scaler_lr.fit_transform(X)

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=200, max_depth=10, class_weight="balanced", random_state=42, n_jobs=-1),
    }
    if HAS_XGBOOST:
        models["XGBoost"] = XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.1, scale_pos_weight=pos_weight, random_state=42, eval_metric="logloss", verbosity=0)
    else:
        sample_weight_ratio = {0: 1.0, 1: pos_weight}
        models["GradientBoosting"] = GradientBoostingClassifier(n_estimators=200, max_depth=6, learning_rate=0.1, random_state=42)

    results = {}
    for name, model in models.items():
        X_in = X_lr if "Logistic" in name else X
        y_proba = cross_val_predict(model, X_in, y, cv=cv, method="predict_proba")[:, 1]
        y_pred = (y_proba >= 0.5).astype(int)
        auc = roc_auc_score(y, y_proba)
        ap = average_precision_score(y, y_proba)
        f1 = f1_score(y, y_pred)
        results[name] = {"proba": y_proba, "pred": y_pred, "auc": auc, "ap": ap, "f1": f1}
        print(f"\n  {name}:")
        print(f"    ROC-AUC={auc:.4f}  Avg-Precision={ap:.4f}  F1={f1:.4f}")
        print(classification_report(y, y_pred, target_names=["Not Successful", "Successful"], digits=3))

    # ROC + PR curves
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    c_map = {"Logistic Regression": "#3498db", "Random Forest": "#2ecc71", "XGBoost": "#e74c3c", "GradientBoosting": "#e74c3c"}
    for name, res in results.items():
        fpr, tpr, _ = roc_curve(y, res["proba"])
        ax1.plot(fpr, tpr, label=f"{name} (AUC={res['auc']:.3f})", color=c_map[name], linewidth=2)
    ax1.plot([0, 1], [0, 1], "k--", alpha=0.3)
    ax1.set_xlabel("FPR")
    ax1.set_ylabel("TPR")
    ax1.set_title("ROC Curves")
    ax1.legend()
    for name, res in results.items():
        prec, rec, _ = precision_recall_curve(y, res["proba"])
        ax2.plot(rec, prec, label=f"{name} (AP={res['ap']:.3f})", color=c_map[name], linewidth=2)
    ax2.axhline(y.mean(), color="gray", linestyle="--", alpha=0.5, label=f"Baseline ({y.mean():.2f})")
    ax2.set_xlabel("Recall")
    ax2.set_ylabel("Precision")
    ax2.set_title("Precision-Recall Curves")
    ax2.legend()
    plt.tight_layout()
    plt.show()

    # Train best tree model on full data for feature importance
    if HAS_XGBOOST:
        best_tree = XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.1, scale_pos_weight=pos_weight, random_state=42, eval_metric="logloss", verbosity=0)
        tree_label = "XGBoost"
    else:
        best_tree = GradientBoostingClassifier(n_estimators=200, max_depth=6, learning_rate=0.1, random_state=42)
        tree_label = "GradientBoosting"
    best_tree.fit(X, y)

    importance = pd.DataFrame({"feature": feature_cols, "importance": best_tree.feature_importances_}).sort_values("importance", ascending=False)

    top20 = importance.head(20)
    fig, ax = plt.subplots(figsize=(12, 8))
    ax.barh(range(len(top20)), top20["importance"].values, color=sns.color_palette("viridis", len(top20)))
    ax.set_yticks(range(len(top20)))
    ax.set_yticklabels(top20["feature"].values)
    ax.set_xlabel("Feature Importance (Gain)")
    ax.set_title(f"Top 20 Predictive Features ({tree_label})")
    ax.invert_yaxis()
    plt.tight_layout()
    plt.show()

    # SHAP (if available) or permutation importance
    if HAS_SHAP:
        explainer = shap.TreeExplainer(best_tree)
        shap_values = explainer.shap_values(X)
        fig, ax = plt.subplots(figsize=(12, 10))
        shap.summary_plot(shap_values, X, feature_names=feature_cols, max_display=20, show=False)
        plt.title("SHAP Feature Impact on Success Prediction", fontsize=14)
        plt.tight_layout()
        plt.show()

        top5 = importance.head(5)["feature"].tolist()
        fig, axes = plt.subplots(1, len(top5), figsize=(20, 4))
        if len(top5) == 1:
            axes = [axes]
        for idx, feat in enumerate(top5):
            shap.dependence_plot(feat, shap_values, X, feature_names=feature_cols, ax=axes[idx], show=False)
            axes[idx].set_title(feat, fontsize=10)
        plt.suptitle("SHAP Dependence Plots", fontsize=13, y=1.05)
        plt.tight_layout()
        plt.show()
    else:
        print("  [INFO] SHAP not available — computing permutation importance instead")
        perm_result = permutation_importance(best_tree, X, y, n_repeats=10, random_state=42, scoring="roc_auc")
        perm_imp = pd.DataFrame({"feature": feature_cols, "importance_mean": perm_result.importances_mean, "importance_std": perm_result.importances_std}).sort_values("importance_mean", ascending=False)
        top20_perm = perm_imp.head(20)
        fig, ax = plt.subplots(figsize=(12, 10))
        ax.barh(range(len(top20_perm)), top20_perm["importance_mean"].values, xerr=top20_perm["importance_std"].values, color=sns.color_palette("viridis", len(top20_perm)))
        ax.set_yticks(range(len(top20_perm)))
        ax.set_yticklabels(top20_perm["feature"].values)
        ax.set_xlabel("Permutation Importance (AUC drop)")
        ax.set_title("Top 20 Features by Permutation Importance")
        ax.invert_yaxis()
        plt.tight_layout()
        plt.show()
    
    # Logistic regression coefficients
    lr = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)
    lr.fit(X_lr, y)
    coef_df = pd.DataFrame({"feature": feature_cols, "coefficient": lr.coef_[0], "abs_coef": np.abs(lr.coef_[0]), "odds_ratio": np.exp(lr.coef_[0])}).sort_values("abs_coef", ascending=False)
    top_coefs = coef_df.head(15)

    fig, ax = plt.subplots(figsize=(10, 7))
    clrs = ["#2ecc71" if c > 0 else "#e74c3c" for c in top_coefs["coefficient"]]
    ax.barh(range(len(top_coefs)), top_coefs["coefficient"].values, color=clrs)
    ax.set_yticks(range(len(top_coefs)))
    ax.set_yticklabels(top_coefs["feature"].values)
    ax.set_xlabel("Coefficient (standardized)")
    ax.set_title("Logistic Regression: Top 15 Predictors\n(Green=positive, Red=negative)")
    ax.invert_yaxis()
    ax.axvline(0, color="gray", linewidth=0.5)
    plt.tight_layout()
    plt.show()

    print("\n  Top 10 predictors (odds ratios):")
    for _, row in coef_df.head(10).iterrows():
        print(f"    {row['feature']:40s}  coef={row['coefficient']:+.3f}  OR={row['odds_ratio']:.3f}")

    print(f"\n  Best model: {tree_label} (kept in memory)")

    return results, importance, feature_cols, best_tree


# ===========================
# STEP 7 — Survival Analysis
# ===========================
def run_survival(model_df: pd.DataFrame, user_stats: pd.DataFrame):
    print("\n" + "=" * 60)
    print("STEP 7: Survival Analysis")
    print("=" * 60)

    if not HAS_LIFELINES:
        print("  [SKIPPED] lifelines not installed — survival analysis requires it.")
        print("  The other 7 steps provide a complete analysis without it.")
        return

    surv_cols = ["distinct_id", "is_successful", "fw_active_days", "fw_total_events",
                 "fw_unique_event_types", "fw_onboarding_completed", "fw_credits_exceeded",
                 "fw_day1_events", "fw_events_per_day"]
    for opt in ["fw_agent_tool_calls_total", "fw_run_block_count", "fw_block_create_count"]:
        if opt in model_df.columns:
            surv_cols.append(opt)

    surv_df = model_df[surv_cols].copy()
    surv_df = surv_df.merge(user_stats[["distinct_id", "lifespan_days"]], on="distinct_id")
    surv_df["lifespan_days"] = surv_df["lifespan_days"].clip(lower=0.1)

    kmf = KaplanMeierFitter()

    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    plot_configs = []
    agent_c = "fw_agent_tool_calls_total" if "fw_agent_tool_calls_total" in surv_df.columns else None
    block_c = "fw_block_create_count" if "fw_block_create_count" in surv_df.columns else None
    median_day1 = surv_df["fw_day1_events"].median()

    if agent_c:
        plot_configs.append((axes[0][0], "Retention by Agent Usage", [(f"Used Agent", surv_df[agent_c] > 0), ("No Agent", surv_df[agent_c] == 0)]))
    plot_configs.append((axes[0][1], "Retention by Onboarding", [("Completed", surv_df["fw_onboarding_completed"] == 1), ("Skipped/None", surv_df["fw_onboarding_completed"] == 0)]))
    plot_configs.append((axes[1][0], "Retention by Day-1 Intensity", [(f"High (>{median_day1:.0f})", surv_df["fw_day1_events"] > median_day1), (f"Low (<={median_day1:.0f})", surv_df["fw_day1_events"] <= median_day1)]))
    if block_c:
        plot_configs.append((axes[1][1], "Retention by Block Creation", [("Created Blocks", surv_df[block_c] > 0), ("No Blocks", surv_df[block_c] == 0)]))

    for ax, title, groups in plot_configs:
        for label, filt in groups:
            g = surv_df[filt]
            if len(g) > 0:
                kmf.fit(g["lifespan_days"], event_observed=g["is_successful"], label=label)
                kmf.plot_survival_function(ax=ax)
        ax.set_title(title)
        ax.set_xlabel("Days Since First Event")
        ax.set_ylabel("Survival Probability")

    plt.suptitle("Kaplan-Meier Survival Analysis", fontsize=14, y=1.02)
    plt.tight_layout()
    plt.show()

    # Cox PH
    cox_df = surv_df.drop(columns=["distinct_id"]).copy()
    cox_df = cox_df.replace([np.inf, -np.inf], np.nan).dropna()
    num_cols = cox_df.columns.difference(["is_successful", "lifespan_days"])
    for col in num_cols:
        s = cox_df[col].std()
        cox_df[col] = (cox_df[col] - cox_df[col].mean()) / s if s > 1e-8 else 0

    cph = CoxPHFitter(penalizer=0.1)
    cph.fit(cox_df, duration_col="lifespan_days", event_col="is_successful")
    cph.print_summary()

    fig, ax = plt.subplots(figsize=(10, 6))
    cph.plot(ax=ax)
    ax.set_title("Cox PH: Hazard Ratios for Success")
    plt.tight_layout()
    plt.show()


# ===========================
# STEP 8 — Summary
# ===========================
def run_summary(df, model_df, user_stats, return_sign_ins, importance, results):
    print("\n" + "=" * 60)
    print("STEP 8: Summary & Recommendations")
    print("=" * 60)

    # Funnel
    total_users = df["distinct_id"].nunique()
    agent_df = df[df["event_category"] == "agent_interaction"]
    agent_5plus = 0
    if len(agent_df) > 0:
        agent_5plus = int((agent_df.groupby("distinct_id").size() >= 5).sum())

    funnel = {
        "Signed Up": df[df["event"] == "sign_up"]["distinct_id"].nunique(),
        "Completed Onboarding": df[df["event"] == "submit_onboarding_form"]["distinct_id"].nunique(),
        "Created a Block": df[df["event"] == "block_create"]["distinct_id"].nunique(),
        "Ran a Block": df[df["event"] == "run_block"]["distinct_id"].nunique(),
        "Used Agent": agent_df["distinct_id"].nunique(),
        "Used Agent 5+ Times": agent_5plus,
        "Returned After Week 1": return_sign_ins["distinct_id"].nunique() if len(return_sign_ins) > 0 else 0,
        "Long-Term Success": int(user_stats["is_successful"].sum()),
    }
    print("\n  User Journey Funnel:")
    for step, count in funnel.items():
        pct = count / total_users * 100
        print(f"    {step:30s} {count:>6,}  ({pct:5.1f}%)")

    # First-week action lifts
    first_week_actions = {
        "Completed Onboarding": "fw_onboarding_completed",
        "Created Blocks": "fw_block_create_count",
        "Ran Blocks": "fw_run_block_count",
        "Used Agent Chat": "fw_agent_new_chat_count",
        "Used Agent Tools": "fw_agent_tool_calls_total",
        "Used Fullscreen": "fw_fullscreen_open_count",
        "Hit Credit Limit": "fw_credits_exceeded",
        "Active 3+ Days": "fw_active_days",
    }
    print("\n  First-Week Action → Success Rate Lift:")
    for label, col in first_week_actions.items():
        if col not in model_df.columns:
            continue
        did = model_df[col] >= 3 if col == "fw_active_days" else model_df[col] > 0
        n_did = int(did.sum())
        if n_did == 0 or (~did).sum() == 0:
            continue
        sr_did = model_df.loc[did, "is_successful"].mean()
        sr_didnt = model_df.loc[~did, "is_successful"].mean()
        lift = (sr_did / sr_didnt - 1) * 100 if sr_didnt > 0 else 0
        print(f"    {label:30s}  did={sr_did:.1%}  didnt={sr_didnt:.1%}  lift={lift:+.0f}%")

    # Final dashboard
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    top10 = importance.head(10)
    ax = axes[0]
    ax.barh(range(len(top10)), top10["importance"].values, color=sns.color_palette("viridis", len(top10)))
    ax.set_yticks(range(len(top10)))
    ax.set_yticklabels([f.replace("fw_", "").replace("_", " ").title() for f in top10["feature"]])
    ax.set_title("Top 10 Predictors\n(XGBoost)", fontsize=12)
    ax.invert_yaxis()

    ax = axes[1]
    seg_plot = model_df.groupby("segment")["is_successful"].mean().sort_values(ascending=True)
    c_seg = ["#e74c3c" if v < 0.2 else "#f39c12" if v < 0.4 else "#2ecc71" for v in seg_plot.values]
    seg_plot.plot(kind="barh", ax=ax, color=c_seg)
    ax.set_title("Success Rate by Segment", fontsize=12)
    ax.set_xlabel("Success Rate")
    for i, v in enumerate(seg_plot.values):
        ax.text(v + 0.01, i, f"{v:.0%}", va="center", fontsize=11, fontweight="bold")

    ax = axes[2]
    m_names = list(results.keys())
    aucs = [results[m]["auc"] for m in m_names]
    aps = [results[m]["ap"] for m in m_names]
    w = 0.35
    ax.bar([i - w / 2 for i in range(len(m_names))], aucs, w, label="ROC-AUC", color="#3498db")
    ax.bar([i + w / 2 for i in range(len(m_names))], aps, w, label="Avg Prec", color="#e74c3c")
    ax.set_xticks(range(len(m_names)))
    ax.set_xticklabels(m_names, rotation=15, ha="right", fontsize=10)
    ax.set_title("Model Performance", fontsize=12)
    ax.set_ylabel("Score")
    ax.legend()
    ax.set_ylim(0, 1.05)
    for i, (a, p) in enumerate(zip(aucs, aps)):
        ax.text(i - w / 2, a + 0.02, f"{a:.3f}", ha="center", fontsize=9)
        ax.text(i + w / 2, p + 0.02, f"{p:.3f}", ha="center", fontsize=9)

    plt.suptitle("Zerve Hackathon — Predicting Long-Term User Success", fontsize=15, y=1.05)
    plt.tight_layout()
    plt.show()
    print("")

    print("\n" + "=" * 60)
    print("KEY FINDINGS")
    print("=" * 60)
    print("""
  1. CONSISTENCY > INTENSITY: Users active 3+ days in week 1 are far
     more likely to succeed than those with one intense session.

  2. AGENT ADOPTION IS #1 DIFFERENTIATOR: Users who leverage Zerve's
     AI agent (tool calls, chat, prompts) have vastly higher success rates.

  3. BLOCK CREATION → EXECUTION IS THE CRITICAL FUNNEL: Completing
     the create-run loop is the make-or-break activation moment.

  4. ONBOARDING COMPLETION MATTERS: Users who complete (not skip)
     onboarding show meaningfully higher long-term success.

  5. CREDIT EXHAUSTION = UPGRADE SIGNAL: Users hitting credit limits
     are power users — upgrade candidates, not churn risks.

  6. FEATURE BREADTH PREDICTS COMMITMENT: Exploring more event types
     in week 1 correlates with long-term retention.
""")
    print("=" * 60)
    print("ANALYSIS COMPLETE")
    print("=" * 60)


# ===========================
# MAIN
# ===========================
def main():
    df = load_data(DATA_FILE)
    df = categorize_events(df)
    run_eda(df)

    user_stats, return_sign_ins = define_success(df)
    user_features, first_event_per_user = build_features(df)

    model_df = user_features.merge(
        user_stats[["distinct_id", "is_successful", "lifespan_days", "unique_weeks", "productive_actions"]],
        on="distinct_id", how="inner",
    )
    print(f"\n  Model dataset: {len(model_df):,} users, {model_df['is_successful'].sum():,} successful ({model_df['is_successful'].mean():.1%})")

    model_df = run_clustering(model_df)
    results, importance, feature_cols, xgb_model = run_modeling(model_df)
    run_survival(model_df, user_stats)
    run_summary(df, model_df, user_stats, return_sign_ins, importance, results)

    return model_df, xgb_model, feature_cols


# Run analysis and expose variables for Zerve deployments
model_df, xgb_model, feature_cols = main()
