from __future__ import annotations

import numpy as np
import pandas as pd


def generate_sales_customers_df(
    count: int = 600,
    seed: int = 20261225,
    noise_std: float = 5.5,
    missing_rate: float = 0.025,
    outlier_rate: float = 0.018,
    shuffle_rows: bool = False,
) -> pd.DataFrame:
    """Deterministic seeded dataset generator for the ProvAI demo database table sales.customers."""
    rng = np.random.default_rng(seed)
    regions = np.array(["North", "South", "East", "West"])
    contracts = np.array(["Month-to-Month", "One Year", "Two Year"])

    rows = []
    for i in range(count):
        base_tenure = 6.0 + (i / count) * 48.0 + rng.normal(0.0, noise_std)
        tenure_months = int(np.clip(round(base_tenure), 1, 72))

        if tenure_months > 40:
            contract_type = contracts[2 if rng.random() < 0.65 else 1]
        elif tenure_months > 22:
            contract_type = contracts[1 if rng.random() < 0.5 else 0]
        else:
            contract_type = contracts[0 if rng.random() < 0.72 else 1]

        region = str(regions[rng.integers(0, len(regions))])
        age = int(np.clip(round(rng.normal(41.0, 11.5)), 19, 79))

        churn_prob = 1.0 / (1.0 + np.exp((tenure_months - 22.0) * 0.11))
        churned = "Yes" if rng.random() < churn_prob else "No"

        base_charge = 92.0 if contract_type == "Two Year" else 76.0 if contract_type == "One Year" else 64.0
        monthly_charges: float | None = round(max(18.0, float(base_charge + rng.normal(0.0, 19.0))), 2)
        if rng.random() < outlier_rate:
            monthly_charges = round(float(165.0 + rng.random() * 55.0), 2)
        if rng.random() < missing_rate:
            monthly_charges = None

        support_tickets: int | None = max(
            0,
            int(round(2.1 + (1.1 if churned == "Yes" else 0.0) + abs(rng.normal(0.0, 1.8)))),
        )
        if rng.random() < missing_rate * 0.6:
            support_tickets = None

        rows.append(
            {
                "customer_id": f"CUST-{10000 + i:05d}",
                "age": age,
                "region": region,
                "contract_type": contract_type,
                "monthly_charges": monthly_charges,
                "support_tickets": support_tickets,
                "churned": churned,
                "tenure_months": tenure_months,
            }
        )

    df = pd.DataFrame(rows)
    if shuffle_rows:
        df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)

    # Inject 3 duplicate rows so duplicate detection & removal works end-to-end
    if len(df) > 520:
        df.iloc[120] = df.iloc[12]
        df.iloc[345] = df.iloc[44]
        df.iloc[511] = df.iloc[88]

    return df
