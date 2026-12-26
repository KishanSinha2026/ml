# ProvAI AutoML — Intelligent Enterprise AutoML Platform

Phase 1 delivers the complete, interactive **React + TypeScript + Vite + Tailwind CSS** enterprise frontend for **ProvAI AutoML**, designed around the 9-stage AutoML workflow grouped into 5 core workspaces:

1. **Data Setup (Steps 1–3):**
   - **Data Connector** (REST): 9 engine-specific connectors (PostgreSQL, Databricks, Snowflake, MySQL, MariaDB, SQL Server, Oracle, BigQuery, Redshift), read-only enforcement, health status, and test/save actions.
   - **Schema & Table Selection** (REST): 3-column cascading explorer (`Schema → Tables → Columns`), PII & primary-key badges, scrollable dataset preview, Join Builder (`INNER`, `LEFT`, `RIGHT`, `FULL`) with 1:N cardinality warnings, custom read-only SQL, and versioned snapshots.
   - **Model Configuration** (MCP): Basic details & Organise card, sticky Preview & MCP recommendation panel, Supervised/Unsupervised category cards (all 6 ML categories), dynamic target/time/user-item fields, and `Skip / X / Y` column role toggles with PII masking.
2. **Data Intelligence (Step 4):** One unified screen with 4 internal tabs (`EDA & Data Profile`, `Correlation Analysis`, `Data Preprocessing`, `Feature Engineering`), Auto/Hybrid/Manual modes, and a persistent right AI recommendation panel.
   - EDA summary metrics, transparent Data Quality Score formula, histograms, missingness chart, column profiling table, and click-to-inspect Profile Drawer.
   - Correlation heatmap computed live from the deterministic 600-row synthetic `sales.customers` table (auto-switching Pearson/Spearman/Kendall vs Cramér's V vs Point-biserial/η), scatter preview, target association toggle (`Live Computed` vs `Demo Reference`), VIF multicollinearity table, and data leakage review.
   - Preprocessing matrix with live before/after preview (missing cells, outliers, encoded expansion, rows touched) and CV-fold leakage guardrails.
   - Feature engineering presets, selection matrix, derived feature creator, and PCA explained variance preview.
3. **Training Studio (Steps 5–6):** Quick / Guided / Advanced modes, algorithm catalog cards for all 6 ML categories, interactive Train/Val/Test locked-holdout visual bar, Optuna tuning controls, CPU compute profiles, and live simulated SSE training runner with logs drawer.
4. **Model Intelligence (Step 7):** Interactive leaderboard featuring the clearly labelled demonstration dataset (`Gradient Boosting 0.125`, `Decision Tree 0.113`, `Ridge Regression 0.109`, `Random Forest 0.105`, `Mean Baseline -0.037`), dynamic 6-tab inspection workspace (`Performance`, `Model Health`, `Explainability`, `Diagnostics / Bias–Variance`, `Improvement Plan`, `Run Details`), Champion selection priority engine, and locked final holdout test evaluation gate.
5. **Model Lifecycle (Steps 8–9):** Experiment comparison (MLflow), Model Registry with aliases (`Candidate`, `Champion`, `Production`) & enterprise approval checkpoints, REST/Batch deployments with test-endpoint drawer, and Evidently-style drift monitoring (PSI vs threshold, alerts, controlled retraining).

## Quick Start (Frontend)

```bash
cd frontend
npm install
npm run dev
```

Build for production:

```bash
cd frontend
npm run build
```

## Demonstration Data Disclosure

- EDA distributions, missing counts, outlier counts, correlation heatmaps, VIF scores, and preprocessing previews are computed deterministically in-browser from a seeded 600-row synthetic `sales.customers` dataset (`frontend/src/services/mockDataset.ts`).
- Initial leaderboard metrics, model health bars, and target association reference mode reflect the explicitly supplied demonstration figures and are labelled **Demo · Synthetic Data**.
- Triggering retraining creates a new experiment snapshot without overwriting prior runs (simulated in Phase 1).

## Planned Full Repository Architecture (Phases 2–9)

- `frontend/` — React + TypeScript + Vite + Tailwind CSS *(Implemented — Phase 1)*
- `backend/` — FastAPI, PostgreSQL, SQLAlchemy, Alembic, read-only connectors, RBAC & audit logging *(Phase 2–3)*
- `mcp_server/` — Official MCP Python SDK server, typed tools, Streamable HTTP transport *(Phase 4)*
- `ml_engine/` — Deterministic Scikit-learn, XGBoost, LightGBM, CatBoost, Optuna, SHAP, Statsmodels *(Phase 5–7)*
- `workers/` — Celery CPU workers & SSE progress publishing *(Phase 6)*
- `monitoring/` — Evidently AI drift & performance tracking *(Phase 8)*
- `infrastructure/` — Docker Compose, MinIO, MLflow, Redis, PostgreSQL *(Phase 2–8)*
