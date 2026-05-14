-- =====================================================================
-- ETL: Raw warranty + telemetry tables -> modelling-ready features.
--
-- Target engine: DuckDB (also runs on Postgres with minor function tweaks).
-- Inputs:
--   read_csv_auto('data/raw/vehicles.csv')   -> vehicles
--   read_csv_auto('data/raw/telemetry.csv')  -> telemetry
--   read_csv_auto('data/raw/failures.csv')   -> failures
--
-- Outputs written to data/processed/:
--   vehicle_telemetry_summary.parquet
--   component_risk_scores.parquet
--   fleet_kpis.parquet
-- =====================================================================

CREATE OR REPLACE TABLE vehicles   AS SELECT * FROM read_csv_auto('data/raw/vehicles.csv');
CREATE OR REPLACE TABLE telemetry  AS SELECT * FROM read_csv_auto('data/raw/telemetry.csv');
CREATE OR REPLACE TABLE failures   AS SELECT * FROM read_csv_auto('data/raw/failures.csv');


-- ---------------------------------------------------------------------
-- Per-vehicle telemetry summary over the most recent 30 days.
-- Window functions avoid double-scanning the panel.
-- ---------------------------------------------------------------------
CREATE OR REPLACE TABLE vehicle_telemetry_summary AS
WITH ranked AS (
    SELECT
        t.*,
        ROW_NUMBER() OVER (PARTITION BY vin ORDER BY day_index DESC) AS rn
    FROM telemetry t
),
recent AS (
    SELECT * FROM ranked WHERE rn <= 30
)
SELECT
    v.vin,
    v.model,
    v.region,
    v.fuel_type,
    v.drivetrain,
    AVG(r.mileage_km)        AS mileage_km_mean,
    MAX(r.mileage_km)        AS mileage_km_last,
    AVG(r.coolant_temp_c)    AS coolant_temp_mean,
    QUANTILE_CONT(r.coolant_temp_c, 0.95) AS coolant_temp_p95,
    AVG(r.vibration_g)       AS vibration_mean,
    STDDEV_POP(r.vibration_g) AS vibration_std,
    AVG(r.engine_load)       AS engine_load_mean,
    AVG(r.oil_pressure_kpa)  AS oil_pressure_mean,
    AVG(r.battery_voltage)   AS battery_voltage_mean,
    AVG(r.rpm_avg)           AS rpm_mean,
    AVG(r.throttle_pos)      AS throttle_mean,
    SUM(r.brake_events)      AS brake_events_30d
FROM vehicles v
LEFT JOIN recent r USING (vin)
GROUP BY v.vin, v.model, v.region, v.fuel_type, v.drivetrain;


-- ---------------------------------------------------------------------
-- Component risk scores: cohort-level empirical hazard.
-- Used by the dashboard for "components most likely to fail" panels.
-- ---------------------------------------------------------------------
CREATE OR REPLACE TABLE component_risk_scores AS
SELECT
    component,
    region,
    fuel_type,
    COUNT(*)                                 AS exposure_units,
    SUM(event_observed)                      AS failures_observed,
    SUM(event_observed) * 1.0 / COUNT(*)     AS empirical_failure_rate,
    AVG(duration_days)                       AS mean_observed_duration_days,
    QUANTILE_CONT(duration_days, 0.5)        AS median_duration_days
FROM failures
GROUP BY component, region, fuel_type
ORDER BY empirical_failure_rate DESC;


-- ---------------------------------------------------------------------
-- Fleet KPIs: cost exposure roll-up. Costs joined from a constant CTE so
-- the SQL stays self-contained (in production this comes from a finance
-- dimension table).
-- ---------------------------------------------------------------------
CREATE OR REPLACE TABLE fleet_kpis AS
WITH component_cost(component, unit_cost_usd) AS (
    VALUES ('engine',       7800.0),
           ('transmission', 5400.0),
           ('battery',       320.0),
           ('brakes',        690.0),
           ('suspension',   1450.0),
           ('electrical',    980.0),
           ('cooling',      1100.0),
           ('fuel_system',  1650.0)
)
SELECT
    f.component,
    cc.unit_cost_usd,
    COUNT(*)                                              AS at_risk_population,
    SUM(f.event_observed)                                 AS observed_failures,
    SUM(f.event_observed) * cc.unit_cost_usd              AS reactive_cost_usd,
    SUM(f.event_observed) * cc.unit_cost_usd * 0.55       AS proactive_cost_usd_estimate,
    SUM(f.event_observed) * cc.unit_cost_usd * 0.45       AS forecast_savings_usd
FROM failures f
JOIN component_cost cc USING (component)
GROUP BY f.component, cc.unit_cost_usd
ORDER BY forecast_savings_usd DESC;


-- Persist for downstream BI tools (Power BI, Tableau).
COPY vehicle_telemetry_summary TO 'data/processed/vehicle_telemetry_summary.parquet' (FORMAT PARQUET);
COPY component_risk_scores     TO 'data/processed/component_risk_scores.parquet'     (FORMAT PARQUET);
COPY fleet_kpis                TO 'data/processed/fleet_kpis.parquet'                (FORMAT PARQUET);
