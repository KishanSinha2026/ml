import type { DatasetRow } from '../types/automl';

function createSeededRandom(seed: number) {
  let s = seed >>> 0;
  return () => {
    s = (s * 1664525 + 1013904223) >>> 0;
    return s / 4294967296;
  };
}

function normalRandom(rand: () => number, mean = 0, std = 1): number {
  const u1 = Math.max(1e-7, rand());
  const u2 = rand();
  const z0 = Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
  return z0 * std + mean;
}

export interface SalesCustomersColumnMeta {
  name: string;
  label: string;
  dataType: 'INT' | 'FLOAT' | 'VARCHAR' | 'BOOLEAN';
  kind: 'numeric' | 'categorical';
  isPrimaryKey?: boolean;
  isPii?: boolean;
  description: string;
}

export const SALES_CUSTOMERS_SCHEMA: SalesCustomersColumnMeta[] = [
  {
    name: 'customer_id',
    label: 'customer_id',
    dataType: 'VARCHAR',
    kind: 'categorical',
    isPrimaryKey: true,
    description: 'Unique customer surrogate key (sequential order encodes onboarding wave)',
  },
  {
    name: 'age',
    label: 'age',
    dataType: 'INT',
    kind: 'numeric',
    description: 'Customer age in years at observation date',
  },
  {
    name: 'region',
    label: 'region',
    dataType: 'VARCHAR',
    kind: 'categorical',
    description: 'Sales operating region (North, South, East, West)',
  },
  {
    name: 'contract_type',
    label: 'contract_type',
    dataType: 'VARCHAR',
    kind: 'categorical',
    description: 'Subscription agreement length',
  },
  {
    name: 'monthly_charges',
    label: 'monthly_charges',
    dataType: 'FLOAT',
    kind: 'numeric',
    description: 'Average monthly recurring billing amount in USD',
  },
  {
    name: 'support_tickets',
    label: 'support_tickets',
    dataType: 'INT',
    kind: 'numeric',
    description: 'Total customer support tickets logged in trailing 12 months',
  },
  {
    name: 'churned',
    label: 'churned',
    dataType: 'VARCHAR',
    kind: 'categorical',
    description: 'Customer churn status (Yes / No) — post-outcome review recommended',
  },
  {
    name: 'tenure_months',
    label: 'tenure_months',
    dataType: 'INT',
    kind: 'numeric',
    description: 'Active subscription tenure measured in months (target)',
  },
];

export interface DatasetGenerationOptions {
  count?: number;
  seed?: number;
  /** Standard deviation of additive Gaussian noise on tenure_months (higher = more randomness / weaker signal) */
  noiseStd?: number;
  /** Probability [0..0.3] of missing billing/ticket entries */
  missingRate?: number;
  /** Probability [0..0.15] of high billing outliers */
  outlierRate?: number;
  /** Randomly permute row order to break sequential customer_id ordering leakage */
  shuffleRows?: boolean;
}

// Deterministic (seeded) synthetic PostgreSQL sales.customers dataset with configurable randomness
export function generateSalesCustomersRows(options: number | DatasetGenerationOptions = 600): DatasetRow[] {
  const opts: Required<DatasetGenerationOptions> =
    typeof options === 'number'
      ? { count: options, seed: 20261225, noiseStd: 5.5, missingRate: 0.025, outlierRate: 0.018, shuffleRows: false }
      : {
          count: options.count ?? 600,
          seed: options.seed ?? 20261225,
          noiseStd: options.noiseStd ?? 5.5,
          missingRate: options.missingRate ?? 0.025,
          outlierRate: options.outlierRate ?? 0.018,
          shuffleRows: options.shuffleRows ?? false,
        };

  const rand = createSeededRandom(opts.seed);
  const regions = ['North', 'South', 'East', 'West'];
  const contracts = ['Month-to-Month', 'One Year', 'Two Year'];
  const rows: DatasetRow[] = [];

  for (let i = 0; i < opts.count; i++) {
    // Deliberately make tenure noisy (tunable via noiseStd) so users can explore weak vs strong signal
    // and tie customer_id sequence tightly to tenure_months unless shuffleRows is enabled!
    const baseTenure = 6 + (i / opts.count) * 48 + normalRandom(rand, 0, opts.noiseStd);
    const tenure_months = Math.max(1, Math.min(72, Math.round(baseTenure)));

    const contractIdx =
      tenure_months > 40 ? (rand() < 0.65 ? 2 : 1) : tenure_months > 22 ? (rand() < 0.5 ? 1 : 0) : rand() < 0.72 ? 0 : 1;
    const contract_type = contracts[contractIdx];

    const region = regions[Math.floor(rand() * regions.length)];
    const age = Math.max(19, Math.min(79, Math.round(normalRandom(rand, 41, 11.5))));

    // Churn moderately correlated inversely with tenure (matches ~0.42 target association feel)
    const churnProb = 1 / (1 + Math.exp((tenure_months - 22) * 0.11));
    const churned = rand() < churnProb ? 'Yes' : 'No';

    // Monthly charges moderately correlated with contract + rare high outliers + configurable missing rate
    const baseCharge =
      contract_type === 'Two Year' ? 92 : contract_type === 'One Year' ? 76 : 64;
    let monthly_charges: number | null =
      Math.round(Math.max(18, baseCharge + normalRandom(rand, 0, 19)) * 100) / 100;
    if (rand() < opts.outlierRate) {
      monthly_charges = Math.round((165 + rand() * 55) * 100) / 100; // outlier
    }
    if (rand() < opts.missingRate) {
      monthly_charges = null;
    }

    // Support tickets with modest skew & proportional missing rate
    let support_tickets: number | null = Math.max(
      0,
      Math.round(2.1 + (churned === 'Yes' ? 1.1 : 0) + Math.abs(normalRandom(rand, 0, 1.8)))
    );
    if (rand() < opts.missingRate * 0.6) {
      support_tickets = null;
    }

    // Also include a small deterministic ID-order leakage signal
    const customer_id = `CUST-${String(10000 + i).padStart(5, '0')}`;

    rows.push({
      customer_id,
      age,
      region,
      contract_type,
      monthly_charges,
      support_tickets,
      churned,
      tenure_months,
    });
  }

  // Optional Fisher-Yates shuffle to randomize row ordering and break sequential ID correlation
  if (opts.shuffleRows) {
    for (let i = rows.length - 1; i > 0; i--) {
      const j = Math.floor(rand() * (i + 1));
      [rows[i], rows[j]] = [rows[j], rows[i]];
    }
  }

  // Inject 3 exact duplicate rows so duplicate detection & removal can be verified live
  if (rows.length > 520) {
    rows[120] = { ...rows[12] };
    rows[345] = { ...rows[44] };
    rows[511] = { ...rows[88] };
  }

  return rows;
}

export const DEMO_DATASET_ROWS: DatasetRow[] = generateSalesCustomersRows(600);

// Extra derived helper rows for optional join preview (orders_summary)
export const DEMO_ORDERS_SUMMARY_SAMPLE = [
  { customer_id: 'CUST-10000', total_orders: 14, avg_order_value: 84.2, last_order_days: 6 },
  { customer_id: 'CUST-10001', total_orders: 7, avg_order_value: 62.5, last_order_days: 19 },
  { customer_id: 'CUST-10002', total_orders: 22, avg_order_value: 108.9, last_order_days: 2 },
  { customer_id: 'CUST-10003', total_orders: 3, avg_order_value: 44.0, last_order_days: 41 },
  { customer_id: 'CUST-10004', total_orders: 19, avg_order_value: 95.3, last_order_days: 9 },
];

// Clearly labelled demonstration target association series from prompt
export const DEMO_PROMPT_TARGET_ASSOCIATIONS = [
  { feature: 'customer_id', score: 1.0, method: 'Ordinal rank proxy (leakage risk)', risk: 'High' as const },
  { feature: 'churned', score: 0.42, method: 'Point-biserial', risk: 'Medium' as const },
  { feature: 'contract_type', score: 0.07, method: 'Correlation ratio (η)', risk: 'Low' as const },
  { feature: 'region', score: 0.06, method: 'Correlation ratio (η)', risk: 'Low' as const },
  { feature: 'support_tickets', score: 0.05, method: 'Pearson r', risk: 'Low' as const },
  { feature: 'monthly_charges', score: 0.04, method: 'Pearson r', risk: 'Low' as const },
  { feature: 'age', score: 0.03, method: 'Pearson r', risk: 'Low' as const },
];
