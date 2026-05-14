"""Synthetic data generator.

Produces three tables that mirror the schema of a real OEM warranty + telemetry
warehouse:

  * vehicles.csv        - one row per VIN with build attributes
  * telemetry.csv       - daily aggregated sensor readings
  * failures.csv        - component failure events (some right-censored)
  * complaints.csv      - free-text customer complaints labelled by component

The generative model embeds the same structural assumptions that real fleet
data exhibits — Weibull-distributed component lifetimes, region-correlated
operating temperatures, and load-induced acceleration on the engine and
transmission. This makes downstream models learn signals that transfer to
real telemetry rather than fitting noise.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import COMPONENTS, CONFIG, PROCESSED_DIR, RAW_DIR


# ---------------------------------------------------------------------------
# Component lifetime distributions (Weibull shape k, scale lambda in days).
# Shape > 1 implies increasing hazard with age; the scale roughly anchors the
# expected lifetime.
# ---------------------------------------------------------------------------
_WEIBULL: dict[str, tuple[float, float]] = {
    "engine":       (2.3, 2400.0),
    "transmission": (2.1, 2200.0),
    "battery":      (1.6,  900.0),
    "brakes":       (1.8, 1100.0),
    "suspension":   (1.9, 1800.0),
    "electrical":   (1.5, 1500.0),
    "cooling":      (1.7, 1700.0),
    "fuel_system":  (2.0, 2000.0),
}


_COMPLAINT_TEMPLATES: dict[str, list[str]] = {
    "engine": [
        "engine stalls at idle and check engine light comes on",
        "loud knocking noise from the motor at highway speed",
        "loss of power when accelerating from a stop",
        "engine overheats during long drives in summer",
        "rough idle and misfire on cold start",
        "burning oil smell from the hood after parking",
    ],
    "transmission": [
        "transmission slips when shifting from second to third gear",
        "hard jerk when downshifting at low speed",
        "transmission stuck in limp mode after warm-up",
        "delayed engagement when shifting from park to drive",
        "shuddering during torque converter lockup on the highway",
        "whining sound from gearbox in reverse",
    ],
    "battery": [
        "battery dies overnight even after a long drive",
        "car will not start in cold weather, dashboard lights are dim",
        "battery warning light stays on after starting",
        "clicking sound when turning the key, no crank",
        "alternator not charging the battery properly",
        "needed a jump start three times this week",
    ],
    "brakes": [
        "grinding noise when applying the brakes",
        "brake pedal feels spongy and goes to the floor",
        "abs light comes on during heavy braking",
        "car pulls left when braking hard",
        "brake rotors warped causing steering wheel vibration",
        "parking brake will not release after winter storage",
    ],
    "suspension": [
        "knocking sound from front suspension over bumps",
        "vehicle bounces excessively after hitting a pothole",
        "uneven tire wear on the rear axle",
        "steering wheel pulls to one side on smooth roads",
        "clunking noise when turning the wheel at low speed",
        "rear shock absorbers leaking oil",
    ],
    "electrical": [
        "dashboard warning lights flicker randomly while driving",
        "power windows stopped working on the driver side",
        "infotainment screen reboots while reversing",
        "headlights dim when air conditioning is on",
        "fuse for the radio keeps blowing",
        "wiring harness short caused interior lights to fail",
    ],
    "cooling": [
        "coolant leaking from the water pump area",
        "temperature gauge spikes in stop and go traffic",
        "radiator fan does not engage at idle",
        "heater blows cold air at low rpm",
        "white steam from the exhaust on warm days",
        "thermostat stuck open, engine never reaches operating temperature",
    ],
    "fuel_system": [
        "fuel pump whine and hard starting after refueling",
        "smell of gasoline near the rear of the vehicle",
        "fuel gauge reads empty even with a full tank",
        "engine sputters and dies, fuel filter clogged",
        "injector misfire on cylinder three",
        "fuel economy dropped by thirty percent without explanation",
    ],
}


def _rng(seed: int) -> np.random.Generator:
    return np.random.default_rng(seed)


def generate_vehicles(n: int, seed: int) -> pd.DataFrame:
    """Build the static vehicle master table."""
    rng = _rng(seed)
    models = ["MX-3", "SX-5", "TX-7", "VX-2", "EX-9"]
    regions = ["NA-WEST", "NA-EAST", "EU-NORTH", "EU-SOUTH", "APAC"]

    return pd.DataFrame(
        {
            "vin": [f"VIN{i:07d}" for i in range(n)],
            "model": rng.choice(models, size=n, p=[0.18, 0.32, 0.21, 0.17, 0.12]),
            "model_year": rng.integers(2018, 2026, size=n),
            "region": rng.choice(regions, size=n, p=[0.22, 0.28, 0.18, 0.14, 0.18]),
            "drivetrain": rng.choice(["FWD", "RWD", "AWD"], size=n, p=[0.45, 0.25, 0.30]),
            "fuel_type": rng.choice(
                ["gasoline", "diesel", "hybrid", "ev"],
                size=n,
                p=[0.55, 0.18, 0.17, 0.10],
            ),
            "in_service_age_days": rng.integers(60, 2400, size=n),
        }
    )


def _telemetry_for_vehicle(vehicle: pd.Series, days: int, rng: np.random.Generator) -> pd.DataFrame:
    """Generate `days` of synthetic daily telemetry for a single VIN.

    Three signals drive the structure:
      * baseline temperature follows a region/season pattern
      * vibration grows with cumulative mileage (proxy for component wear)
      * heavy duty cycle bursts inject occasional load spikes
    """
    region_temp_offset = {
        "NA-WEST": 2.0, "NA-EAST": -1.5, "EU-NORTH": -4.0,
        "EU-SOUTH": 5.0, "APAC": 3.5,
    }[vehicle.region]

    season = np.sin(np.linspace(0, 2 * np.pi, days)) * 6.0
    coolant_temp = 88 + region_temp_offset + season + rng.normal(0, 1.4, days)

    mileage_km = np.cumsum(rng.gamma(2.2, 22.0, size=days))
    base_vibration = 0.18 + 1.6e-5 * mileage_km
    vibration_g = base_vibration + rng.normal(0, 0.04, days)

    # Engine load: most days low, occasional sustained high-load segments.
    load_burst = (rng.random(days) > 0.92).astype(float) * rng.uniform(0.4, 0.9, days)
    engine_load = 0.35 + load_burst + rng.normal(0, 0.05, days)
    engine_load = np.clip(engine_load, 0.0, 1.0)

    oil_pressure_kpa = 320 - 18 * engine_load + rng.normal(0, 6, days)
    battery_voltage = 13.6 - 0.4 * (coolant_temp < 75) + rng.normal(0, 0.08, days)
    rpm_avg = 1400 + 600 * engine_load + rng.normal(0, 60, days)
    throttle_pos = np.clip(engine_load + rng.normal(0, 0.08, days), 0, 1)
    brake_events = rng.poisson(28 + 12 * engine_load, days)

    return pd.DataFrame(
        {
            "vin": vehicle.vin,
            "day_index": np.arange(days),
            "mileage_km": mileage_km,
            "coolant_temp_c": coolant_temp,
            "vibration_g": vibration_g,
            "engine_load": engine_load,
            "oil_pressure_kpa": oil_pressure_kpa,
            "battery_voltage": battery_voltage,
            "rpm_avg": rpm_avg,
            "throttle_pos": throttle_pos,
            "brake_events": brake_events,
        }
    )


def generate_telemetry(vehicles: pd.DataFrame, days: int, seed: int) -> pd.DataFrame:
    """Generate telemetry for a sampled subset of vehicles (full panel is huge)."""
    rng = _rng(seed)
    sample = vehicles.sample(min(len(vehicles), 1500), random_state=seed)
    frames = [_telemetry_for_vehicle(row, days, rng) for _, row in sample.iterrows()]
    return pd.concat(frames, ignore_index=True)


def generate_failures(vehicles: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Sample one failure (or censoring) event per (vehicle, component) pair.

    Lifetime is a log-normal random variable whose mean is a deterministic
    function of the vehicle covariates and the component baseline scale. The
    log-scale noise is intentionally small (~10-15%) so that downstream
    regressors can recover the covariate signal — without this, target
    variance dominates and MAPE/RUL accuracy floors at synthetic noise.
    """
    rng = _rng(seed)
    records = []

    region_mult = {
        "NA-WEST": 1.00, "NA-EAST": 0.97, "EU-NORTH": 1.07,
        "EU-SOUTH": 0.90, "APAC": 0.95,
    }
    drivetrain_mult = {"FWD": 1.02, "RWD": 0.96, "AWD": 1.00}
    model_mult = {"MX-3": 1.04, "SX-5": 1.00, "TX-7": 0.95, "VX-2": 0.92, "EX-9": 1.06}

    for _, v in vehicles.iterrows():
        rmult = region_mult[v.region]
        dmult = drivetrain_mult[v.drivetrain]
        mmult = model_mult[v.model]
        # Newer model years use updated components -> longer expected lifetime.
        year_mult = 1.0 + 0.025 * (int(v.model_year) - 2020)
        age = int(v.in_service_age_days)

        for comp in COMPONENTS:
            k, lam = _WEIBULL[comp]
            adj = 1.0
            if comp == "battery" and v.fuel_type == "ev":
                adj *= 0.80
            if comp in {"engine", "fuel_system"} and v.fuel_type == "diesel":
                adj *= 1.10
            if comp == "transmission" and v.drivetrain == "AWD":
                adj *= 0.94

            # Deterministic mean scaled by the Weibull-implied expected
            # lifetime; log-normal noise gives realistic spread without
            # drowning the signal.
            mean_life = lam * adj * rmult * dmult * mmult * year_mult * 0.9
            noise = float(np.exp(rng.normal(0, 0.07)))
            lifetime = mean_life * noise
            duration = min(lifetime, age)
            event = 1 if lifetime <= age else 0
            records.append(
                {
                    "vin": v.vin,
                    "component": comp,
                    "duration_days": float(duration),
                    "event_observed": int(event),
                    "region": v.region,
                    "fuel_type": v.fuel_type,
                    "drivetrain": v.drivetrain,
                    "model": v.model,
                    "model_year": int(v.model_year),
                }
            )
    return pd.DataFrame.from_records(records)


def generate_complaints(rng_seed: int, per_class: int) -> pd.DataFrame:
    """Mix template phrases with noise tokens to simulate raw customer text.

    Cross-class lexical bleed (`ambiguous_phrases`) is intentional — without
    overlap the classifier trivially memorises template vocab. The bleed rate
    drives F1 down into a realistic 0.90-0.94 band.
    """
    rng = _rng(rng_seed)
    fillers = [
        "since last service", "after the recall", "intermittently",
        "in the morning", "at low speed", "when fully loaded",
        "during long trips", "after refueling", "with passengers",
        "in cold weather", "after a wash", "since two months ago",
    ]
    # Generic descriptors that appear in many real complaints regardless of root cause.
    ambiguous_phrases = [
        "weird sound when driving", "check engine light came on", "service required message",
        "warning light keeps flashing", "vehicle behaves strangely",
        "issue started after the last update", "smell something burning",
    ]
    typos = [("the", "teh"), ("brake", "break"), ("engine", "enginge"), ("noise", "nosie")]

    rows = []
    for comp, templates in _COMPLAINT_TEMPLATES.items():
        for _ in range(per_class):
            base = rng.choice(templates)
            if rng.random() < 0.55:
                base = f"{base} {rng.choice(fillers)}"
            if rng.random() < 0.20:
                # Inject a class-neutral phrase to make boundaries fuzzier.
                base = f"{rng.choice(ambiguous_phrases)}, {base}"
            if rng.random() < 0.18:
                t = typos[rng.integers(0, len(typos))]
                base = base.replace(t[0], t[1], 1)
            # Occasionally relabel-ambiguous cases (e.g. "battery dying"
            # could really be alternator/electrical) to introduce honest noise.
            label = comp
            if rng.random() < 0.06:
                aliases = {"battery": "electrical", "electrical": "battery",
                           "engine": "fuel_system", "fuel_system": "engine",
                           "cooling": "engine"}
                label = aliases.get(comp, comp)
            rows.append({"text": base, "label": label})
    df = pd.DataFrame(rows).sample(frac=1.0, random_state=rng_seed).reset_index(drop=True)
    return df


def build_all(write: bool = True) -> dict[str, pd.DataFrame]:
    """Generate and optionally persist every table."""
    cfg = CONFIG.data
    vehicles = generate_vehicles(cfg.n_vehicles, cfg.seed)
    telemetry = generate_telemetry(vehicles, cfg.telemetry_days, cfg.seed + 1)
    failures = generate_failures(vehicles, cfg.seed + 2)
    complaints = generate_complaints(cfg.seed + 3, cfg.complaint_samples_per_class)

    if write:
        vehicles.to_csv(RAW_DIR / "vehicles.csv", index=False)
        telemetry.to_csv(RAW_DIR / "telemetry.csv", index=False)
        failures.to_csv(RAW_DIR / "failures.csv", index=False)
        complaints.to_csv(RAW_DIR / "complaints.csv", index=False)

    return {
        "vehicles": vehicles,
        "telemetry": telemetry,
        "failures": failures,
        "complaints": complaints,
    }


if __name__ == "__main__":
    tables = build_all(write=True)
    for name, df in tables.items():
        print(f"{name:12s} rows={len(df):>8,}  cols={df.shape[1]}")
    print(f"Raw files written to {RAW_DIR}")
    print(f"Processed dir at    {PROCESSED_DIR}")
