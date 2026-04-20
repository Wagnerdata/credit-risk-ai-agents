"""
Credit Risk AI System — Training Script
Generates synthetic SME financial data, trains Random Forest,
saves model artifact and validation CSVs, prints real metrics.
"""
import os
import pickle
import warnings

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report, f1_score, precision_score,
    recall_score, roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
np.random.seed(42)

# ── CONFIG ────────────────────────────────────────────────────────────────────
N_EMPRESAS = 600
ANOS       = [2022, 2023, 2024]
EPS        = 1e-6

FEATURE_COLS = [
    "ratio_liquidez",
    "ratio_apalancamiento",
    "margen_ebitda",
    "cobertura_intereses",
    "roa",
    "ratio_deuda_ebitda",
    "log_ingresos",
    "crecimiento_ingresos",
]

ruta_base = os.path.dirname(os.path.abspath(__file__))
os.makedirs(os.path.join(ruta_base, "datos"),      exist_ok=True)
os.makedirs(os.path.join(ruta_base, "artefactos"), exist_ok=True)

# ── 1. SYNTHETIC DATA GENERATION ─────────────────────────────────────────────
print("=" * 56)
print("  CREDIT RISK AI SYSTEM — Training Pipeline")
print("=" * 56)
print(f"\n[1/4] Generating synthetic data for {N_EMPRESAS} SMEs...")

records_fin = []

for emp_id in range(1, N_EMPRESAS + 1):
    # Latent risk factor per company (persistent)
    risk = np.random.normal(0, 1)
    if np.random.random() < 0.09:   # ~9% structurally distressed
        risk += 2.5

    rev_base = np.exp(np.random.normal(14.0, 1.5))   # log-normal revenue

    for i, ano in enumerate(ANOS):
        growth        = np.random.normal(0.05 - 0.04 * risk, 0.12)
        rev           = rev_base * (1 + growth) ** i
        ebitda_margin = np.clip(np.random.normal(0.12 - 0.05 * risk, 0.08), -0.30, 0.50)
        ebitda        = rev * ebitda_margin
        assets        = rev * np.random.uniform(0.8, 2.0)
        leverage      = np.clip(np.random.normal(2.5 + 0.8 * risk, 0.7), 0.2, 15.0)
        equity        = assets / (1 + leverage)
        liabilities   = assets - equity
        debt          = liabilities * 0.60

        records_fin.append({
            "id_empresa":       emp_id,
            "ano":              ano,
            "ingresos":         round(rev, 2),
            "ebitda":           round(ebitda, 2),
            "activos_totales":  round(assets, 2),
            "pasivos_totales":  round(liabilities, 2),
            "patrimonio":       round(equity, 2),
            "caja":             round(assets  * np.random.uniform(0.05, 0.18), 2),
            "cuentas_cobrar":   round(rev     * np.random.uniform(0.10, 0.22), 2),
            "inventario":       round(rev     * np.random.uniform(0.05, 0.18), 2),
            "cuentas_pagar":    round(rev     * np.random.uniform(0.05, 0.14), 2),
            "gastos_intereses": round(max(0, debt * np.random.uniform(0.05, 0.12)), 2),
        })

df_fin = pd.DataFrame(records_fin)

# ── 2. FEATURE ENGINEERING ────────────────────────────────────────────────────
print("[2/4] Engineering financial features...")

df = df_fin.sort_values(["id_empresa", "ano"]).copy()

df["ratio_liquidez"]      = (df["caja"] + df["cuentas_cobrar"] + df["inventario"]) / (df["cuentas_pagar"] + EPS)
df["ratio_apalancamiento"]= df["pasivos_totales"] / (df["patrimonio"] + EPS)
df["margen_ebitda"]       = df["ebitda"]  / (df["ingresos"] + EPS)
df["cobertura_intereses"] = df["ebitda"]  / (df["gastos_intereses"] + EPS)
df["roa"]                 = df["ebitda"]  / (df["activos_totales"] + EPS)
df["ratio_deuda_ebitda"]  = (df["pasivos_totales"] * 0.6) / (df["ebitda"].abs() + EPS)
df["log_ingresos"]        = np.log1p(df["ingresos"].clip(lower=0))
df["crecimiento_ingresos"]= df.groupby("id_empresa")["ingresos"].pct_change().fillna(0)

# Use 2024 snapshot (most recent) as model input
df_2024 = df[df["ano"] == 2024].set_index("id_empresa").copy()

# ── 3. SYNTHETIC DEFAULT LABELS ───────────────────────────────────────────────
# P(default) driven by financial risk factors + noise
logit = (
    -4.2
    - 0.9 * df_2024["ratio_liquidez"].clip(-5, 10)
    + 0.7 * df_2024["ratio_apalancamiento"].clip(0, 15)
    - 5.0 * df_2024["margen_ebitda"].clip(-1, 1)
    - 0.3 * df_2024["cobertura_intereses"].clip(-5, 20)
    - 4.0 * df_2024["roa"].clip(-1, 1)
    + 0.2 * df_2024["ratio_deuda_ebitda"].clip(0, 20)
    - 2.0 * df_2024["crecimiento_ingresos"].clip(-1, 1)
    + np.random.normal(0, 0.6, len(df_2024))
)
prob_true = 1 / (1 + np.exp(-logit))
y_all     = (np.random.random(len(df_2024)) < prob_true).astype(int)
df_2024["default"] = y_all

dr = y_all.mean()
print(f"         Default rate  : {dr:.1%}  ({y_all.sum()} / {len(y_all)} companies)")

# ── 4. TRAIN / TEST SPLIT ─────────────────────────────────────────────────────
X = df_2024[FEATURE_COLS]
y = df_2024["default"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.30, random_state=42, stratify=y
)
print(f"         Train samples : {len(X_train)}  |  Test samples : {len(X_test)}")

# ── 5. SCALE + TRAIN ─────────────────────────────────────────────────────────
print("[3/4] Training Random Forest (n_estimators=300, class_weight=balanced)...")

scaler  = StandardScaler()
X_tr_sc = scaler.fit_transform(X_train)
X_te_sc = scaler.transform(X_test)

model = RandomForestClassifier(
    n_estimators  = 300,
    max_depth     = 8,
    min_samples_leaf = 8,
    class_weight  = "balanced",
    random_state  = 42,
    n_jobs        = -1,
)
model.fit(X_tr_sc, y_train)

# ── 6. EVALUATE ───────────────────────────────────────────────────────────────
y_prob = model.predict_proba(X_te_sc)[:, 1]
y_pred = (y_prob >= 0.50).astype(int)

auc   = roc_auc_score(y_test, y_prob)
gini  = 2 * auc - 1
prec  = precision_score(y_test, y_pred, zero_division=0)
rec   = recall_score(y_test, y_pred, zero_division=0)
f1    = f1_score(y_test, y_pred, zero_division=0)
ks, _ = ks_2samp(y_prob[y_test == 1], y_prob[y_test == 0])

print("\n" + "=" * 56)
print("  MODEL PERFORMANCE METRICS  (hold-out test set, 30%)")
print("=" * 56)
print(f"  AUC-ROC        : {auc:.4f}")
print(f"  Gini Coeff.    : {gini:.4f}")
print(f"  KS Statistic   : {ks:.4f}")
print(f"  Precision      : {prec:.4f}")
print(f"  Recall         : {rec:.4f}")
print(f"  F1-Score       : {f1:.4f}")
print("=" * 56)
print()
print(classification_report(y_test, y_pred, target_names=["No Default", "Default"]))

# Feature importance
fi = pd.Series(model.feature_importances_, index=FEATURE_COLS).sort_values(ascending=False)
print("Feature Importances:")
for feat, imp in fi.items():
    bar = "█" * int(imp * 50)
    print(f"  {feat:<26} {imp:.4f}  {bar}")

# ── 7. SAVE ARTIFACTS ─────────────────────────────────────────────────────────
print("\n[4/4] Saving artifacts and data CSVs...")

artifact = {
    "modelo":                 model,
    "escalador":              scaler,
    "columnas_caracteristicas": FEATURE_COLS,
}
pkl_path = os.path.join(ruta_base, "artefactos", "modelo_pd.pkl")
with open(pkl_path, "wb") as f:
    pickle.dump(artifact, f)
print(f"  Saved: {pkl_path}")

# pd_validacion.csv — id_empresa + feature columns (used by API for inference)
pd_val = df_2024[FEATURE_COLS].reset_index()   # id_empresa comes from index
pd_val.to_csv(os.path.join(ruta_base, "datos", "pd_validacion.csv"), index=False)
print(f"  Saved: datos/pd_validacion.csv  ({len(pd_val)} rows)")

# estados_financieros_validacion.csv — raw financials for agent analysis
df_fin.to_csv(
    os.path.join(ruta_base, "datos", "estados_financieros_validacion.csv"), index=False
)
print(f"  Saved: datos/estados_financieros_validacion.csv  ({len(df_fin)} rows)")

print("\nDone. System ready to run.")
print("  → uvicorn api_pd:app --port 8001")
print("  → streamlit run app_streamlit.py --server.port 8502")
