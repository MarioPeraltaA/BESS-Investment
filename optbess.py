"""Optimal dispatch of BESS.

**Assumptions:** punta (``head``) and valle (``shoulder``) have
**separate monthly demand charges**, each based on the
maximum across both of its daily windows. Noche (``knees``) has
no demand charge. Timestamps label the **start** of each 15-minute interval.

Set ``PROFILE_START`` to the actual start of your data.
For a partial-month study, enter any already-recorded
peaks in ``HISTORICAL_PEAKS``.
The same script accepts one day or several months of
consecutive data. **A one-day profile does not represent
a complete monthly bill**; the monthly peaks reported
then reflect only that day plus any supplied historical peaks.

"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplot2tikz
import pulp


# ==================
# Tariff preparation
# ==================

def prepare_ice_tariff_inputs(
        timestamps, energy_tariffs
):
    """Tariff T-CB.

    Classify 15-minute interval-start timestamps into:
        head     = punta
        shoulder = valle
        knees    = noche

    Naive timestamps are assumed to be Costa Rica local time.
    Aware timestamps are converted to America/Costa_Rica.

    Assumes the same schedule applies every day.

    """
    timestamps = pd.DatetimeIndex(timestamps)

    if timestamps.empty or timestamps.hasnans:
        raise ValueError("timestamps must be nonempty and contain no NaT.")

    if timestamps.tz is not None:
        timestamps = timestamps.tz_convert("America/Costa_Rica")

    if not timestamps.is_unique or not timestamps.is_monotonic_increasing:
        raise ValueError(
            "timestamps must be strictly increasing and unique."
        )

    if len(timestamps) > 1:
        spacing = timestamps[1:] - timestamps[:-1]
        if not np.all(spacing == pd.Timedelta(minutes=15)):
            raise ValueError("Expected consecutive 15-minute intervals.")

    if (
        np.any(timestamps.minute.to_numpy() % 15 != 0)
        or np.any(timestamps.second.to_numpy() != 0)
        or np.any(timestamps.microsecond.to_numpy() != 0)
        or np.any(timestamps.nanosecond.to_numpy() != 0)
    ):
        raise ValueError(
            "Timestamps must align with quarter-hour boundaries."
        )

    minute = (
        timestamps.hour.to_numpy() * 60
        + timestamps.minute.to_numpy()
    )

    # Interval-start interpretation of the tariff's time periods.
    head = (
        ((minute >= 10 * 60) & (minute < 12 * 60 + 30))
        | ((minute >= 17 * 60 + 30) & (minute < 20 * 60))
    )

    shoulder = (
        ((minute >= 6 * 60) & (minute < 10 * 60))
        | ((minute >= 12 * 60 + 30) & (minute < 17 * 60 + 30))
    )

    knees = ~(head | shoulder)

    window_masks = {
        "head": head,
        "shoulder": shoulder,
        "knees": knees,
    }

    interval_windows = np.select(
        [head, shoulder],
        ["head", "shoulder"],
        default="knees",
    )

    required = {"window", "rate_per_mwh"}
    if not required.issubset(energy_tariffs.columns):
        raise ValueError(
            "energy_tariffs requires window and rate_per_mwh columns."
        )

    if energy_tariffs["window"].duplicated().any():
        raise ValueError("Energy tariff window names must be unique.")

    rates = energy_tariffs.set_index("window")["rate_per_mwh"]
    rates = pd.to_numeric(rates, errors="raise")

    if set(rates.index) != set(window_masks):
        raise ValueError(
            "Energy tariffs must define head, shoulder, and knees."
        )

    if not np.all(np.isfinite(rates.to_numpy(dtype=float))):
        raise ValueError("Energy tariff rates must be finite.")

    prices = (
        pd.Series(interval_windows)
        .map(rates)
        .to_numpy(dtype=float)
    )

    return timestamps, prices, window_masks, interval_windows


def make_demand_tariff_table(
    timestamps,
    window_masks,
    rates_per_mw,
    historical_peaks=None,
):
    """Build one tariff row per represented (calendar month, window).

    historical_peaks:
        Dictionary keyed by (month, window), for example:
        {("2026-01", "head"): 42.0}

    Missing historical peaks default to zero.

    """
    timestamps = pd.DatetimeIndex(timestamps)

    if timestamps.tz is not None:
        timestamps = timestamps.tz_convert("America/Costa_Rica")

    month_labels = timestamps.strftime("%Y-%m").to_numpy()
    historical_peaks = historical_peaks or {}

    rows = []

    for month in pd.unique(month_labels):
        for window, mask in window_masks.items():
            if window not in rates_per_mw:
                raise ValueError(f"Missing demand rate for {window!r}.")

            eligible = (
                (month_labels == month)
                & np.asarray(mask, dtype=bool)
            )

            if np.any(eligible):
                rows.append({
                    "month": month,
                    "window": window,
                    "rate_per_mw": rates_per_mw[window],
                    "historical_peak_mw": historical_peaks.get(
                        (month, window), 0.0
                    ),
                })

    return pd.DataFrame(rows, columns=[
        "month",
        "window",
        "rate_per_mw",
        "historical_peak_mw",
    ])


# ============
# Optimization
# ============


def input_validation(
        demand_mw: np.ndarray,
        prices_per_mwh: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    demand = np.asarray(demand_mw, dtype=float)
    prices = np.asarray(prices_per_mwh, dtype=float)

    if demand.ndim != 1 or demand.size == 0:
        raise ValueError("demand_mw must be a nonempty 1-D array.")

    if prices.ndim != 1 or prices.shape != demand.shape:
        raise ValueError("prices_per_mwh must match demand_mw.")

    if not np.all(np.isfinite(demand)):
        raise ValueError("Demand contains non-finite values.")

    if not np.all(np.isfinite(prices)):
        raise ValueError("Energy prices contain non-finite values.")

    if np.any(demand < 0):
        raise ValueError("Demand must be nonnegative in this no-export model.")

    return demand, prices


def time_index_validation(
        timestamps: np.ndarray, n: int
) -> pd.DatetimeIndex:
    time_index = pd.DatetimeIndex(timestamps)

    if time_index.tz is not None:
        time_index = time_index.tz_convert("America/Costa_Rica")

    if len(time_index) != n or time_index.hasnans:
        raise ValueError(
            "Provide one valid timestamp per demand interval."
        )

    if not time_index.is_unique or not time_index.is_monotonic_increasing:
        raise ValueError(
            "timestamps must be strictly increasing and unique."
        )

    if n > 1:
        spacing = time_index[1:] - time_index[:-1]
        if not np.all(spacing == pd.Timedelta(minutes=15)):
            raise ValueError(
                "Expected consecutive 15-minute intervals."
            )

    return time_index


def parameters_validation(
        parameters: dict[str, float],
        initial_soc: float,
        peak_limit_mw: float | None,
        peak_reduction: float | None,
        horizon_slice: np.ndarray[float]  # A month
) -> float:
    energy_capacity_mwh = parameters["energy_capacity_mwh"]
    charge_power_max_mw = parameters["charge_power_max_mw"]
    discharge_power_max_mw = parameters["discharge_power_max_mw"]
    eta_charge = parameters["eta_charge"]
    eta_discharge = parameters["eta_discharge"]
    soc_min = parameters["soc_min"]
    soc_max = parameters["soc_max"]
    verification_tolerance = parameters["verification_tolerance"]

    for name, value in parameters.items():
        if not np.isscalar(value) or not np.isfinite(value):
            raise ValueError(f"{name} must be a finite scalar.")

    if energy_capacity_mwh <= 0:
        raise ValueError("energy_capacity_mwh must be positive.")

    if charge_power_max_mw < 0 or discharge_power_max_mw < 0:
        raise ValueError("Power ratings must be nonnegative.")

    if not 0 < eta_charge <= 1 or not 0 < eta_discharge <= 1:
        raise ValueError("Efficiencies must be in (0, 1].")

    if not 0 <= soc_min <= soc_max <= 1:
        raise ValueError("Require 0 <= soc_min <= soc_max <= 1.")

    if verification_tolerance <= 0:
        raise ValueError("verification_tolerance must be positive.")

    if initial_soc is not None:
        if (
            not np.isscalar(initial_soc)
            or not np.isfinite(initial_soc)
            or not soc_min <= initial_soc <= soc_max
        ):
            raise ValueError("initial_soc must lie within [soc_min, soc_max].")

    # ------------
    # Cap checking
    # ------------
    if peak_limit_mw is not None and peak_reduction is not None:
        raise ValueError("Specify peak_limit_mw or peak_reduction, not both.")

    if peak_reduction is not None:
        if (
            not np.isscalar(peak_reduction)
            or not np.isfinite(peak_reduction)
            or not 0 <= peak_reduction <= 1
        ):
            raise ValueError("peak_reduction must be in [0, 1].")

        peak_limit_mw = (1 - peak_reduction) * float(horizon_slice.max())

    if peak_limit_mw is not None:
        if (
            not np.isscalar(peak_limit_mw)
            or not np.isfinite(peak_limit_mw)
            or peak_limit_mw < 0
        ):
            raise ValueError("peak_limit_mw must be finite and nonnegative.")

        peak_limit_mw = float(peak_limit_mw)

    return peak_limit_mw


def billing_groups(
        time_index: pd.DatetimeIndex,
        n: int,
        demand_tariffs: pd.DataFrame,
        demand_window_masks: dict[str, np.ndarray[bool]]
) -> tuple[
    dict[tuple[str, str], float],
    dict[tuple[str, str], float],
    list[tuple[str, str]],
    dict[tuple[str, str], np.ndarray[int]]
]:
    month_labels = time_index.strftime("%Y-%m").to_numpy()
    window_masks = {}
    for window, mask in demand_window_masks.items():
        if not isinstance(window, str) or not window:
            raise ValueError("Window names must be nonempty strings.")

        mask = np.asarray(mask)

        if mask.shape != (n,) or mask.dtype != np.dtype(bool):
            raise ValueError(
                f"Mask for {window!r} must be a Boolean array of length {n}."
            )

        window_masks[window] = mask

    tariffs = demand_tariffs.copy()
    required = {"month", "window", "rate_per_mw"}

    if not required.issubset(tariffs.columns):
        raise ValueError(
            "demand_tariffs requires month, window, and rate_per_mw."
        )

    if "historical_peak_mw" not in tariffs.columns:
        tariffs["historical_peak_mw"] = 0.0

    if tariffs[["month", "window"]].isna().any().any():
        raise ValueError("Tariff month/window identifiers cannot be missing.")

    tariffs["month"] = tariffs["month"].astype(str)
    tariffs["window"] = tariffs["window"].astype(str)

    if tariffs.duplicated(["month", "window"]).any():
        raise ValueError("Each (month, window) tariff row must be unique.")

    for column in ["rate_per_mw", "historical_peak_mw"]:
        tariffs[column] = pd.to_numeric(tariffs[column], errors="raise")
        values = tariffs[column].to_numpy(dtype=float)

        if not np.all(np.isfinite(values)) or np.any(values < 0):
            raise ValueError(
                f"{column} must contain finite nonnegative values."
            )

    group_indices: dict[tuple[str, str], np.ndarray[int]] = {}

    for month in pd.unique(month_labels):
        for window, mask in window_masks.items():
            indices = np.flatnonzero((month_labels == month) & mask)

            if indices.size:
                group_indices[(month, window)] = indices

    tariffs = tariffs.set_index(["month", "window"])

    expected = set(group_indices)
    provided = set(tariffs.index)

    if expected != provided:
        raise ValueError(
            "Demand tariff groups do not match the modeled windows. "
            f"Missing: {expected - provided}; "
            f"Unexpected: {provided - expected}"
        )

    groups: list[tuple[str, str]] = list(group_indices)

    rates = {
        group: float(tariffs.loc[group, "rate_per_mw"])
        for group in groups
    }

    historical = {
        group: float(tariffs.loc[group, "historical_peak_mw"])
        for group in groups
    }

    return rates, historical, groups, group_indices


def optimize_bess(
    demand_mw,
    prices_per_mwh,
    *,
    timestamps,
    demand_tariffs,
    demand_window_masks,
    energy_capacity_mwh,
    charge_power_max_mw,
    discharge_power_max_mw,
    eta_charge,
    eta_discharge,
    soc_min,
    soc_max,
    initial_soc=None,
    peak_limit_mw=None,
    peak_reduction=None,
    objective="bill",
    solver=None,
    solver_msg=False,
    verification_tolerance=1e-5,
):
    """Optimize continuous BESS operation across the entire input horizon.

    Objectives:
        energy: minimize energy charges only.
        bill:   minimize energy + incremental monthly demand charges.
        peak:   minimize the overall grid peak across the horizon.

    Billing:
        One demand peak per (calendar month, billed window).

    SOC:
        Continuous across days and months.
        Final energy equals initial energy over the entire horizon.
        If initial_soc=None, the initial energy is optimized.

    """
    dt = 0.25

    # ----------------
    # Input validation
    # ----------------
    demand, prices = input_validation(demand_mw, prices_per_mwh)

    n = demand.size
    time_index = time_index_validation(timestamps, n=n)

    parameters = {
        "energy_capacity_mwh": energy_capacity_mwh,
        "charge_power_max_mw": charge_power_max_mw,
        "discharge_power_max_mw": discharge_power_max_mw,
        "eta_charge": eta_charge,
        "eta_discharge": eta_discharge,
        "soc_min": soc_min,
        "soc_max": soc_max,
        "verification_tolerance": verification_tolerance,
    }
    peak_limit_mw = parameters_validation(
        parameters,
        initial_soc,
        peak_limit_mw,
        peak_reduction,
        horizon_slice=demand.copy()   # Whole horizon is passed but beware
    )

    if objective not in {"energy", "bill", "peak"}:
        raise ValueError(
            "objective must be 'energy', 'bill', or 'peak'."
        )

    # --------------
    # Billing groups
    # --------------
    rates, historical, groups, group_indices = billing_groups(
        time_index,
        n,
        demand_tariffs,
        demand_window_masks
    )

    # ------------------
    # Optimization model
    # ------------------
    intervals = range(n)
    boundaries = range(n + 1)
    energy_min = soc_min * energy_capacity_mwh
    energy_max = soc_max * energy_capacity_mwh

    model = pulp.LpProblem("Multi_Month_BESS_Dispatch", pulp.LpMinimize)

    p_charge = pulp.LpVariable.dicts(
        "charge_mw",
        intervals,
        lowBound=0,
        upBound=charge_power_max_mw,
    )

    p_discharge = pulp.LpVariable.dicts(
        "discharge_mw",
        intervals,
        lowBound=0,
        upBound=discharge_power_max_mw,
    )

    p_grid = pulp.LpVariable.dicts(
        "grid_mw",
        intervals,
        lowBound=0,
        upBound=peak_limit_mw,
    )

    energy = pulp.LpVariable.dicts(
        "energy_mwh",
        boundaries,
        lowBound=energy_min,
        upBound=energy_max,
    )

    charge_mode = pulp.LpVariable.dicts(
        "charge_mode",
        intervals,
        cat=pulp.LpBinary,
    )

    billing_peaks = {
        group: pulp.LpVariable(
            f"billing_peak_{i}_mw",
            lowBound=historical[group],
        )
        for i, group in enumerate(groups)
    }

    energy_cost = pulp.lpSum(
        float(prices[t]) * p_grid[t] * dt
        for t in intervals
    )

    incremental_demand_cost = pulp.lpSum(
        rates[group] * (billing_peaks[group] - historical[group])
        for group in groups
    )

    horizon_peak = None

    if objective == "energy":
        model += energy_cost, "Energy_cost"

    elif objective == "bill":
        model += (
            energy_cost + incremental_demand_cost,
            "Energy_plus_incremental_demand_cost",
        )

    else:
        horizon_peak = pulp.LpVariable("horizon_peak_mw", lowBound=0)
        model += horizon_peak, "Minimum_horizon_grid_peak"

        for t in intervals:
            model += (
                horizon_peak >= p_grid[t],
                f"Horizon_peak_envelope_{t}",
            )

    for t in intervals:
        model += (
            p_grid[t] == float(demand[t]) + p_charge[t] - p_discharge[t],
            f"Grid_balance_{t}",
        )

        model += (
            p_charge[t] <= charge_power_max_mw * charge_mode[t],
            f"Charge_mode_{t}",
        )

        model += (
            p_discharge[t]
            <= discharge_power_max_mw * (1 - charge_mode[t]),
            f"Discharge_mode_{t}",
        )

        model += (
            energy[t + 1]
            == energy[t]
            + eta_charge * p_charge[t] * dt
            - p_discharge[t] * dt / eta_discharge,
            f"Energy_balance_{t}",
        )

    for i, group in enumerate(groups):
        for t in group_indices[group]:
            model += (
                billing_peaks[group] >= p_grid[int(t)],
                f"Billing_peak_envelope_{i}_{t}",
            )

    # Applied once over the entire horizon, not once per day/month.
    model += energy[n] == energy[0], "Cyclic_energy"

    if initial_soc is not None:
        model += (
            energy[0] == initial_soc * energy_capacity_mwh,
            "Specified_initial_energy",
        )

    # -----
    # Solve
    # -----
    if solver is None:
        solver = pulp.PULP_CBC_CMD(msg=solver_msg, gapRel=0.0)

    status_code = model.solve(solver)
    status = pulp.LpStatus[status_code]
    solution_status = getattr(model, "sol_status", None)

    if (
        status != "Optimal"
        or solution_status != pulp.LpSolutionOptimal
    ):
        raise RuntimeError(
            f"No proven optimal solution. Solver status: {status}; "
            f"solution status: {solution_status}. "
            "Check the grid cap, BESS ratings, initial SOC, "
            "and cyclic recharge requirement."
        )

    def extract(variables, indices):
        return np.array(
            [pulp.value(variables[i]) for i in indices],
            dtype=float,
        )

    charge = extract(p_charge, intervals)
    discharge = extract(p_discharge, intervals)
    grid = extract(p_grid, intervals)
    stored_energy = extract(energy, boundaries)

    # When both power ratings are zero, mode variables may be unused.
    mode = np.array([
        0.0 if pulp.value(charge_mode[t]) is None
        else pulp.value(charge_mode[t])
        for t in intervals
    ], dtype=float)

    if not all(
        np.all(np.isfinite(x))
        for x in [charge, discharge, grid, stored_energy, mode]
    ):
        raise RuntimeError("Solver returned missing or non-finite values.")

    check_params = {
        "demand": demand,
        "charge": charge,
        "discharge": discharge,
        "grid": grid,
        "stored_energy": stored_energy,
        "mode": mode,
        "historical": historical,
        "horizon_peak": horizon_peak,
        "billing_peaks": billing_peaks,
        "group_indices": group_indices,
        "groups": groups,
        "energy_capacity_mwh": energy_capacity_mwh,
        "charge_power_max_mw": charge_power_max_mw,
        "discharge_power_max_mw": discharge_power_max_mw,
        "energy_min": energy_min,
        "energy_max": energy_max,
        "peak_limit_mw": peak_limit_mw,
        "initial_soc": initial_soc,
        "eta_charge": eta_charge,
        "eta_discharge": eta_discharge,
        "dt": dt,
        "verification_tolerance": verification_tolerance
    }
    checks = optimization_validation(**check_params)

    results_params = {
        "demand": demand,
        "groups": groups,
        "group_indices": group_indices,
        "historical": historical,
        "rates": rates,
        "grid": grid,
        "prices": prices,
        "charge": charge,
        "discharge": discharge,
        "eta_charge": eta_charge,
        "eta_discharge": eta_discharge,
        "status": status,
        "objective": objective,
        "n": n,
        "dt": dt,
        "peak_limit_mw": peak_limit_mw,
        "energy_capacity_mwh": energy_capacity_mwh,
        "stored_energy": stored_energy,
        "time_index": time_index

    }
    dispatch, states, billing, summary = process_results(**results_params)

    return {
        "dispatch": dispatch,
        "states": states,
        "billing": billing,
        "summary": summary,
        "verification": checks,
        "model": model,
    }


def optimization_validation(
        demand,
        charge,
        discharge,
        grid,
        stored_energy,
        mode,
        historical,
        horizon_peak,
        billing_peaks,
        group_indices,
        groups,
        energy_capacity_mwh,
        charge_power_max_mw,
        discharge_power_max_mw,
        energy_min,
        energy_max,
        peak_limit_mw,
        initial_soc,
        eta_charge,
        eta_discharge,
        dt,
        verification_tolerance
) -> dict:
    """Independent verification."""
    def positive_max(x):
        return float(np.max(np.maximum(np.asarray(x), 0.0)))

    checks = {
        "grid_balance_mw": float(
            np.max(np.abs(grid - demand - charge + discharge))
        ),
        "energy_balance_mwh": float(
            np.max(np.abs(
                np.diff(stored_energy)
                - eta_charge * charge * dt
                + discharge * dt / eta_discharge
            ))
        ),
        "charge_lower_bound_mw": positive_max(-charge),
        "charge_upper_bound_mw": positive_max(
            charge - charge_power_max_mw
        ),
        "discharge_lower_bound_mw": positive_max(-discharge),
        "discharge_upper_bound_mw": positive_max(
            discharge - discharge_power_max_mw
        ),
        "grid_lower_bound_mw": positive_max(-grid),
        "energy_lower_bound_mwh": positive_max(
            energy_min - stored_energy
        ),
        "energy_upper_bound_mwh": positive_max(
            stored_energy - energy_max
        ),
        "charge_mode_mw": positive_max(
            charge - charge_power_max_mw * mode
        ),
        "discharge_mode_mw": positive_max(
            discharge - discharge_power_max_mw * (1 - mode)
        ),
        "simultaneous_operation_mw": positive_max(
            np.minimum(charge, discharge)
        ),
        "binary_integrality": float(
            np.max(np.minimum(np.abs(mode), np.abs(mode - 1)))
        ),
        "cyclic_energy_mwh": float(
            abs(stored_energy[-1] - stored_energy[0])
        ),
    }

    if peak_limit_mw is not None:
        checks["peak_cap_mw"] = positive_max(grid - peak_limit_mw)

    if initial_soc is not None:
        checks["initial_energy_mwh"] = float(abs(
            stored_energy[0] - initial_soc * energy_capacity_mwh
        ))

    if horizon_peak is not None:
        peak_value = pulp.value(horizon_peak)

        if peak_value is None or not np.isfinite(peak_value):
            raise RuntimeError("Invalid horizon peak returned.")

        checks["horizon_peak_envelope_mw"] = positive_max(
            grid - peak_value
        )

    for i, group in enumerate(groups):
        peak_value = pulp.value(billing_peaks[group])

        if peak_value is None or not np.isfinite(peak_value):
            raise RuntimeError(f"Invalid billing peak for {group}.")

        checks[f"billing_peak_envelope_{i}_mw"] = positive_max(
            grid[group_indices[group]] - peak_value
        )

        checks[f"billing_peak_historical_bound_{i}_mw"] = max(
            historical[group] - peak_value,
            0.0,
        )

    failed = {
        name: violation
        for name, violation in checks.items()
        if violation > verification_tolerance
    }

    if failed:
        raise RuntimeError(
            f"Post-solution verification failed: {failed}"
        )
    return checks


def process_results(
        demand,
        groups,
        group_indices,
        historical,
        rates,
        grid,
        prices,
        charge,
        discharge,
        eta_charge,
        eta_discharge,
        status,
        objective,
        n,
        dt,
        peak_limit_mw,
        energy_capacity_mwh,
        stored_energy,
        time_index
):
    """Billing results."""
    billing_rows = []

    for group in groups:
        month, window = group
        indices = group_indices[group]
        hist = historical[group]
        rate = rates[group]

        # Recompute actual peaks from dispatch. Do not rely on
        # zero-cost or non-objective peak variables being tight.
        peak_before = max(hist, float(np.max(demand[indices])))
        peak_after = max(hist, float(np.max(grid[indices])))

        # Energy quantities within this month and tariff block.
        demand_energy = float(demand[indices].sum() * dt)
        grid_energy = float(grid[indices].sum() * dt)

        # Energy quantities within this month and tariff block.
        demand_energy = float(demand[indices].sum() * dt)
        grid_energy = float(grid[indices].sum() * dt)
        charged_energy = float(charge[indices].sum() * dt)
        discharged_energy = float(discharge[indices].sum() * dt)

        # Calculate interval by interval, so this remains valid even
        # if energy prices change within a month/block.
        energy_cost_before = float(
            np.dot(prices[indices], demand[indices]) * dt
        )
        energy_cost_after = float(
            np.dot(prices[indices], grid[indices]) * dt
        )

        demand_charge_before = rate * peak_before
        demand_charge_after = rate * peak_after

        incremental_demand_before = rate * (peak_before - hist)
        incremental_demand_after = rate * (peak_after - hist)

        billing_rows.append({
            "month": month,
            "window": window,
            "rate_per_mw": rate,
            "historical_peak_mw": hist,

            "billing_peak_before_mw": peak_before,
            "billing_peak_after_mw": peak_after,

            "demand_energy_mwh": demand_energy,
            "grid_energy_mwh": grid_energy,
            "charged_ac_mwh": charged_energy,
            "discharged_ac_mwh": discharged_energy,

            "energy_cost_before": energy_cost_before,
            "energy_cost_after": energy_cost_after,
            "energy_cost_savings": energy_cost_before - energy_cost_after,

            "demand_charge_before": demand_charge_before,
            "demand_charge_after": demand_charge_after,
            "demand_charge_savings": (
                demand_charge_before - demand_charge_after
            ),

            "incremental_demand_charge_before": incremental_demand_before,
            "incremental_demand_charge_after": incremental_demand_after,

            # Energy + full demand charge implied by the observed/modelled peak.
            "combined_charge_before": (
                energy_cost_before + demand_charge_before
            ),
            "combined_charge_after": (
                energy_cost_after + demand_charge_after
            ),

            # Consistent with the optimization's incremental-cost accounting.
            "decision_cost_before": (
                energy_cost_before + incremental_demand_before
            ),
            "decision_cost_after": (
                energy_cost_after + incremental_demand_after
            ),
            "decision_cost_savings": (
                energy_cost_before + incremental_demand_before
                - energy_cost_after - incremental_demand_after
            ),
        })


    billing = pd.DataFrame(billing_rows)

    p_cost_before = float(billing["demand_charge_before"].sum())
    p_cost_after = float(billing["demand_charge_after"].sum())

    p_increment_before = float(
        billing["incremental_demand_charge_before"].sum()
    )
    p_increment_after = float(
        billing["incremental_demand_charge_after"].sum()
    )

    e_cost_before = float(np.dot(prices, demand) * dt)
    e_cost_after = float(np.dot(prices, grid) * dt)
    e_savings = e_cost_before - e_cost_after

    decision_cost_before = e_cost_before + p_increment_before
    decision_cost_after = e_cost_after + p_increment_after

    # ---------------
    # Battery metrics
    # ---------------
    charged_mwh = float(charge.sum() * dt)
    discharged_mwh = float(discharge.sum() * dt)

    charging_loss = (1 - eta_charge) * charged_mwh
    discharging_loss = (1 / eta_discharge - 1) * discharged_mwh

    internal_throughput = (
        eta_charge * charged_mwh
        + discharged_mwh / eta_discharge
    )

    summary = {
        "status": status,
        "objective": objective,
        "horizon_hours": n * dt,
        "billing_group_count": len(groups),
        "peak_limit_mw": peak_limit_mw,

        "energy_cost_before": e_cost_before,
        "energy_cost_after": e_cost_after,
        "energy_cost_savings": e_savings,
        "energy_cost_savings_percent": (
            100 * e_savings / e_cost_before
            if e_cost_before > 0 else None
        ),

        "demand_charge_before": p_cost_before,
        "demand_charge_after": p_cost_after,
        "demand_charge_savings": p_cost_before - p_cost_after,

        "incremental_demand_charge_before": p_increment_before,
        "incremental_demand_charge_after": p_increment_after,

        "decision_cost_before": decision_cost_before,
        "decision_cost_after": decision_cost_after,
        "decision_cost_savings": (
            decision_cost_before - decision_cost_after
        ),

        "horizon_peak_before_mw": float(demand.max()),
        "horizon_peak_after_mw": float(grid.max()),

        "demand_energy_mwh": float(demand.sum() * dt),
        "grid_energy_mwh": float(grid.sum() * dt),
        "charged_ac_mwh": charged_mwh,
        "discharged_ac_mwh": discharged_mwh,
        "charging_loss_mwh": charging_loss,
        "discharging_loss_mwh": discharging_loss,
        "conversion_loss_mwh": charging_loss + discharging_loss,
        "equivalent_full_cycles_rated_capacity": (
            internal_throughput / (2 * energy_capacity_mwh)
        ),
        "initial_energy_mwh": float(stored_energy[0]),
        "final_energy_mwh": float(stored_energy[-1]),
        "initial_soc_percent": (
            100 * stored_energy[0] / energy_capacity_mwh
        ),
        "final_soc_percent": (
            100 * stored_energy[-1] / energy_capacity_mwh
        ),
    }

    # ---------------
    # Output profiles
    # ---------------
    dispatch = pd.DataFrame({
        "timestamp": time_index,
        "interval": np.arange(1, n + 1),
        "hour_start": np.arange(n) * dt,
        "demand_mw": demand,
        "price_per_mwh": prices,
        "charge_mw": charge,
        "discharge_mw": discharge,
        "bess_net_mw": discharge - charge,
        "grid_mw": grid,
    })

    boundary_times = time_index.append(
        pd.DatetimeIndex([
            time_index[-1] + pd.Timedelta(minutes=15)
        ])
    )

    states = pd.DataFrame({
        "timestamp": boundary_times,
        "boundary": np.arange(n + 1),
        "hour": np.arange(n + 1) * dt,
        "energy_mwh": stored_energy,
        "soc_percent": 100 * stored_energy / energy_capacity_mwh,
    })

    return dispatch, states, billing, summary


# ========
# Plotting
# ========

def plot_bess_result(result):
    """Plot the full horizon using elapsed hours."""
    dispatch = result["dispatch"]
    states = result["states"]
    summary = result["summary"]

    # edges = states["hour"].to_numpy()
    edges = np.arange(97) * 0.25

    fig, axes = plt.subplots(
        4, 1,
        figsize=(12, 11),
        sharex=True,
        constrained_layout=True,
    )

    axes[0].stairs(
        dispatch["demand_mw"].to_numpy()[26592:26592+96],
        edges,
        label="Original demand",
        color="0.5",
    )
    axes[0].stairs(
        dispatch["grid_mw"].to_numpy()[26592:26592+96],
        edges,
        label="Net grid demand",
        color="tab:blue",
    )

    if summary["peak_limit_mw"] is not None:
        axes[0].axhline(
            summary["peak_limit_mw"],
            color="tab:red",
            linestyle="--",
            label="Grid demand cap",
        )

    axes[0].set_ylabel("Power [MW]")
    axes[0].legend()

    axes[1].stairs(
        dispatch["price_per_mwh"].to_numpy()[26592:26592+96],
        edges,
        color="tab:orange",
    )
    axes[1].set_ylabel("Energy price\n[CRC/MWh]")

    axes[2].stairs(
        dispatch["bess_net_mw"].to_numpy()[26592:26592+96],
        edges,
        baseline=0,
        fill=True,
        alpha=0.5,
        color="tab:green",
    )
    axes[2].axhline(0, color="black", linewidth=0.7)
    axes[2].set_ylabel("BESS [MW]\n+ discharge / − charge")

    axes[3].plot(
        edges[:-1],
        states["soc_percent"][26592:26592+96],
        color="tab:purple",
    )
    axes[3].set_ylabel("SOC [%]")
    axes[3].set_xlabel("Elapsed hour")

    for ax in axes:
        ax.grid(True, alpha=0.3)

    horizon_hours = float(edges[-1])
    axes[-1].set_xlim(0, horizon_hours)

    if horizon_hours <= 24:
        axes[-1].set_xticks(
            np.arange(0, horizon_hours + 1e-9, 2)
        )
    else:
        axes[-1].set_xticks(
            np.linspace(0, horizon_hours, num=9)
        )

    return fig, axes


def plot_bess_result_simple(result, texfig=False):

    dispatch = result["dispatch"]
    states = result["states"]
    summary = result["summary"]

    # One day: 96 intervals, 15-minute resolution
    n = 96
    t = np.arange(n) * 0.25

    demand = dispatch["demand_mw"].to_numpy()[26592:26592 + 96]
    grid = dispatch["grid_mw"].to_numpy()[26592:26592 + 96]
    price = dispatch["price_per_mwh"].to_numpy()[26592:26592 + 96]
    bess = dispatch["bess_net_mw"].to_numpy()[26592:26592 + 96]

    soc = states["soc_percent"].to_numpy()[26592:26592 + 96]
    t_soc = np.arange(len(soc)) * 0.25

    fig, axes = plt.subplots(
        4, 1,
        figsize=(8, 7),
        sharex=True
    )

    # 1. Demand and grid power
    axes[0].plot(t, demand, label="Original demand",
                 color="gray", linewidth=1.2)

    axes[0].plot(t, grid, label="Net grid demand",
                 color="tab:blue", linewidth=1.2)

    if summary["peak_limit_mw"] is not None:
        axes[0].axhline(
            summary["peak_limit_mw"],
            color="red", linestyle="--",
            linewidth=1, label="Grid demand cap"
        )

    axes[0].set_ylabel("Power [MW]")
    axes[0].legend(frameon=False, ncol=3)

    # 2. Electricity price
    axes[1].plot(
        t, price,
        color="tab:orange",
        linewidth=1.2
    )
    axes[1].set_ylabel("Price\n[CRC/MWh]")

    # 3. BESS power
    axes[2].plot(
        t, bess,
        color="tab:green",
        linewidth=1.2
    )
    axes[2].axhline(0, color="black", linewidth=0.7)
    axes[2].set_ylabel("BESS power\n[MW]")

    # 4. State of charge
    axes[3].plot(
        t_soc, soc,
        color="tab:purple",
        linewidth=1.2
    )
    axes[3].set_ylabel("SOC [%]")
    axes[3].set_xlabel("Elapsed time [h]")

    # Simplified formatting
    for ax in axes:
        ax.grid(axis="y", alpha=0.2)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[-1].set_xlim(0, 24)
    axes[-1].set_xticks(np.arange(0, 25, 2))

    fig.tight_layout()

    if texfig:
        matplot2tikz.save(
            "./Texfigs/fig10.tex",
            axis_width="9cm",
            axis_height="12cm",
            standalone=False
        )

    return fig, axes

# =================
# Example execution
# =================

if __name__ == "__main__":
    # --------------------------------------------------------
    # Load demand: second column must contain MW.
    # If the source is in kW, divide that column by 1000.
    # Add delimiter="," below if the file is comma-separated.
    # --------------------------------------------------------
    purchased_demand = pd.read_csv("./purchased_2026.csv")
    demand = purchased_demand["PowerDemand"].to_numpy()

    # IMPORTANT: replace with the actual first interval start.
    # This example assumes consecutive 15-minute samples.
    PROFILE_START = "2026-01-01 00:00"

    timestamps = pd.date_range(
        start=PROFILE_START,
        periods=len(demand),
        freq="15min",
        tz="America/Costa_Rica",
    )

    # If the file supplies actual timestamps, use those instead.
    # If timestamps label interval ENDS, subtract 15 minutes.

    # -----------------------
    # Energy tariffs: CRC/MWh
    # -----------------------
    energy_tariffs = pd.DataFrame({
        "window": ["head", "shoulder", "knees"],
        "rate_per_mwh": [39.95*1e3, 32.74*1e3, 27.79*1e3],
    })
    # energy_tariffs = pd.DataFrame({
    #     "window": ["head", "shoulder", "knees"],
    #     "rate_per_mwh": [36850.0, 30200.0, 25630.0],
    # })

    (
        timestamps,
        prices_per_mwh,
        demand_window_masks,
        interval_windows,
    ) = prepare_ice_tariff_inputs(
        timestamps,
        energy_tariffs,
    )

    # --------------------------------------------------------
    # Demand tariffs: CRC/MW-month
    # Separate monthly maxima for head and shoulder.
    # --------------------------------------------------------
    demand_rates_per_mw = {
        "head": 2119.17*1e3,
        "shoulder": 2119.17*1e3,
        "knees": 0.0,
    }
    # demand_rates_per_mw = {
    #     "head": 1954510.0,
    #     "shoulder": 1954510.0,
    #     "knees": 0.0,
    # }
    # Peaks recorded BEFORE the modeled horizon.
    # Leave empty for a full-month study starting at month start.
    #
    # Example for a study beginning partway through January:
    # HISTORICAL_PEAKS = {
    #     ("2026-01", "head"): 42.0,
    #     ("2026-01", "shoulder"): 47.0,
    # }
    HISTORICAL_PEAKS = {}

    demand_tariffs = make_demand_tariff_table(
        timestamps,
        demand_window_masks,
        demand_rates_per_mw,
        historical_peaks=HISTORICAL_PEAKS,
    )

    # ---------------
    # BESS parameters
    # ---------------
    bess_parameters = dict(
        energy_capacity_mwh=10.0,
        charge_power_max_mw=5.0,
        discharge_power_max_mw=5.0,
        eta_charge=0.95,
        eta_discharge=0.95,
        soc_min=0.10,
        soc_max=0.90,
        initial_soc=0.50,
    )

    result = optimize_bess(
        demand,
        prices_per_mwh,
        timestamps=timestamps,
        demand_tariffs=demand_tariffs,
        demand_window_masks=demand_window_masks,
        **bess_parameters,
        peak_limit_mw=None,
        peak_reduction=None,
        objective="bill",
        solver_msg=False,
    )

    result["dispatch"]["tariff_window"] = interval_windows

    # -------
    # Reports
    # -------
    print("\nSummary — monetary amounts in CRC:")
    print(pd.Series(result["summary"]).to_string())

    print("\nBilling results by month and window:")
    print(result["billing"].to_string(index=False))

    print("\nFirst dispatch rows:")
    print(result["dispatch"].head().to_string(index=False))

    print("\nConstraint verification:")
    print(pd.Series(result["verification"]).to_string())

    print(
        "\nNote: for partial months, demand charges reflect only "
        "historical peaks plus modeled intervals. Future intervals "
        "may establish higher peaks."
    )

    # ------
    # Export
    # ------
    demand_tariffs.to_csv("bess_demand_tariffs.csv", index=False)
    result["dispatch"].to_csv("bess_dispatch.csv", index=False)
    result["states"].to_csv("bess_soc.csv", index=False)
    result["billing"].to_csv("bess_billing.csv", index=False)
    monthly_columns = [
        "demand_energy_mwh",
        "grid_energy_mwh",
        "charged_ac_mwh",
        "discharged_ac_mwh",
        "energy_cost_before",
        "energy_cost_after",
        "energy_cost_savings",
        "demand_charge_before",
        "demand_charge_after",
        "demand_charge_savings",
        "incremental_demand_charge_before",
        "incremental_demand_charge_after",
        "combined_charge_before",
        "combined_charge_after",
        "decision_cost_before",
        "decision_cost_after",
        "decision_cost_savings",
    ]

    result["monthly"] = (
        result["billing"]
        .groupby("month", as_index=False)[monthly_columns]
        .sum()
    )

    print("\nMonthly totals:")
    print(result["monthly"].to_string(index=False))

    result["monthly"].to_csv("bess_monthly.csv", index=False)

    pd.Series(result["summary"]).to_csv(
        "bess_summary.csv",
        header=["value"],
    )
    plot_bess_result(result)
    # plt.savefig("bess.png", dpi=300)
    plt.show()
