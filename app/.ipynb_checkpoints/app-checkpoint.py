import streamlit as st
import pandas as pd
import sqlite3
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import TimeSeriesSplit, cross_val_score

# -----------------------------
# 0) Config Streamlit
# -----------------------------
st.set_page_config(page_title="Qualité de l'air Paris", layout="wide")

# -----------------------------
# 1) Connexion SQLite
# -----------------------------
DB_PATH = Path("../data/paris_air.db").resolve()

@st.cache_data
def load_data():
    conn = sqlite3.connect(DB_PATH)
    atmo = pd.read_sql("SELECT * FROM atmo", conn)
    cite = pd.read_sql("SELECT * FROM citeair", conn)
    conc = pd.read_sql("SELECT * FROM concentrations", conn)
    conn.close()
    for df in (atmo, cite, conc):
        df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]
        if "annee" in df.columns:
            df["annee"] = pd.to_numeric(df["annee"], errors="coerce")
    return atmo, cite, conc

atmo, cite, conc = load_data()

# -----------------------------
# 2) Layout Streamlit
# -----------------------------
st.title("🌍 Qualité de l’air à Paris — Hackathon App")
menu = st.sidebar.radio("Navigation", ["Exploration", "Prédiction", "📂 Données brutes"])

# -----------------------------
# 3) Exploration (EDA)
# -----------------------------
if menu == "Exploration":
    st.header("📊 Exploration des données")

    def plot_quality(df, title):
        df2 = df.melt(id_vars="annee", var_name="classe", value_name="jours")
        df2 = df2.groupby(["annee", "classe"])["jours"].sum().reset_index()
        total = df2.groupby("annee")["jours"].transform("sum")
        df2["pct"] = df2["jours"] / total * 100
        pivot = df2.pivot(index="annee", columns="classe", values="pct").fillna(0)

        fig, ax = plt.subplots(figsize=(9,5))
        pivot.plot(kind="bar", stacked=True, ax=ax,
                   colormap="RdYlGn_r", edgecolor="black")
        ax.set_title(title)
        ax.set_ylabel("% de jours")
        ax.set_xlabel("Année")
        st.pyplot(fig)

    st.subheader("Indices annuels de qualité de l'air")
    plot_quality(atmo, "Qualité de l'air ATMO (≥ 2021)")
    plot_quality(cite, "Qualité de l'air CITEAIR (≤ 2020)")

    st.subheader("Concentrations moyennes annuelles")
    poll_cols = [c for c in conc.columns if any(p in c for p in ["no2", "pm10", "pm2_5", "o3"])]
    poll_cols = [c for c in poll_cols if "variation" not in c]
    conc_year = conc.groupby("annee")[poll_cols].mean().sort_index()

    fig, ax = plt.subplots(figsize=(9,5))
    conc_year.plot(marker="o", ax=ax)
    ax.set_title("Concentrations moyennes annuelles (µg/m³)")
    ax.set_ylabel("µg/m³")
    ax.set_xlabel("Année")
    ax.grid(True, linestyle="--", alpha=0.5)
    st.pyplot(fig)

# -----------------------------
# 4) Prédiction (AR + tendance) multi-années
# -----------------------------
if menu == "Prédiction":
    st.header("🤖 Prédiction NO₂ multi-années (auto-régressif + tendance)")

    # Série historique NO2 fond urbain (une valeur par année)
    target_col = "no2_fond_urbain_moyenne_annuelle_airparif"
    series = (
        conc.groupby("annee")[target_col]
            .mean()
            .sort_index()
            .dropna()
    )

    st.write("Années disponibles :", list(series.index))

    # Construire le dataset AR(1) + tendance : NO2_t ~ f(NO2_{t-1}, année_t)
    df_ar = pd.DataFrame({
        "annee": series.index,
        "no2": series.values,
    })
    df_ar["no2_prev"] = df_ar["no2"].shift(1)
    df_ar = df_ar.dropna().reset_index(drop=True)

    X = df_ar[["no2_prev", "annee"]]
    y = df_ar["no2"]

    # Comparaison de modèles
    models = {
        "LinearRegression": LinearRegression(),
        "Ridge": Ridge(alpha=1.0),
        "RandomForest": RandomForestRegressor(n_estimators=300, random_state=42)
    }
    results = {}
    n_splits = max(2, min(3, len(df_ar)-1))  # sécurisation petites séries
    tscv = TimeSeriesSplit(n_splits=n_splits)
    for name, model in models.items():
        scores = cross_val_score(model, X, y, cv=tscv, scoring="neg_mean_absolute_error")
        results[name] = (-scores.mean(), scores.std())

    st.subheader("Comparaison des modèles (AR(1) + tendance)")
    res_df = pd.DataFrame(results, index=["MAE", "Std"]).T
    st.dataframe(res_df)

    best_model = min(results, key=lambda k: results[k][0])
    st.write(f"✅ Meilleur modèle choisi: **{best_model}**")
    final = models[best_model].fit(X, y)

    # Saisie utilisateur : année cible
    last_year = int(series.index.max())
    default_target = last_year + 5
    year_input = st.number_input("Année cible", min_value=last_year+1, value=default_target)

    # Projection multi-step : on réinjecte la prédiction comme lag pour l’année suivante
    projections = []
    prev_no2 = float(series.iloc[-1])  # NO2 du dernier historique
    for year in range(last_year + 1, year_input + 1):
        Xrow = pd.DataFrame({"no2_prev": [prev_no2], "annee": [year]})
        pred = float(final.predict(Xrow)[0])
        projections.append((year, pred))
        prev_no2 = pred  # <-- réutilisation de la prédiction précédente (AR)

    # Mémoire des prédictions
    if "predictions" not in st.session_state:
        st.session_state["predictions"] = []

    col1, col2 = st.columns(2)
    if col1.button("📌 Enregistrer cette projection"):
        st.session_state["predictions"].extend(projections)
        st.success(f"Projection enregistrée ({last_year+1} → {year_input}).")
    if col2.button("♻️ Reset l’historique"):
        st.session_state["predictions"] = []
        st.info("Historique vidé.")

    # Graphique : historique + dernières projections enregistrées
    st.subheader("Évolution NO₂ (réel + projections)")
    fig, ax = plt.subplots(figsize=(9,5))
    # Historique réel
    pd.DataFrame({"annee": series.index, "no2": series.values}).plot(
        x="annee", y="no2", marker="o", ax=ax, label="Réel"
    )
    # Projections mémorisées (si présentes)
    if st.session_state["predictions"]:
        pred_df = pd.DataFrame(st.session_state["predictions"], columns=["annee", "prediction"])
        pred_df = pred_df.drop_duplicates(subset=["annee"], keep="last").sort_values("annee")
        pred_df.plot(x="annee", y="prediction", marker="x", linestyle="--", color="red", ax=ax, label="Projections")
        st.write("### 📋 Historique des projections")
        st.dataframe(pred_df)

    ax.set_title("NO₂ fond urbain — Paris (µg/m³)")
    ax.set_ylabel("µg/m³")
    ax.grid(True, linestyle="--", alpha=0.5)
    st.pyplot(fig)

# -----------------------------
# 5) Données brutes (SQLite)
# -----------------------------
if menu == "📂 Données brutes":
    st.header("📂 Visualisation des données SQLite")
    conn = sqlite3.connect(DB_PATH)
    tables = pd.read_sql("SELECT name FROM sqlite_master WHERE type='table'", conn)["name"].tolist()
    conn.close()

    table_choice = st.selectbox("Choisissez une table", tables)
    if table_choice:
        conn = sqlite3.connect(DB_PATH)
        df_table = pd.read_sql(f"SELECT * FROM {table_choice} LIMIT 500", conn)
        conn.close()

        st.write(f"### Table: {table_choice} ({len(df_table)} premières lignes)")
        st.dataframe(df_table)

        csv = df_table.to_csv(index=False).encode("utf-8")
        st.download_button("⬇️ Télécharger en CSV", data=csv, file_name=f"{table_choice}.csv", mime="text/csv")
