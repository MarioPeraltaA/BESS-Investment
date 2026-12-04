# BESS-DispatchFinance

**Battery energy storage dispatch optimization and project financial assessment.**

BESS-DispatchFinance combines two Python scripts to evaluate a battery energy storage system (BESS):

- **`optbess.py`** optimizes battery operation against time-of-use energy prices and monthly demand charges.
- **`fflow.py`** evaluates project cash flows, net present value (NPV), internal rate of return (IRR), and simple payback using estimated annual operating savings.

The example configuration represents a **5 MW / 10 MWh BESS**, with electricity costs and financial results expressed in **Costa Rican colones (CRC)**.

> **Integration status:** The scripts currently run independently. Annual savings calculated by `optbess.py` must be transferred manually into `fflow.py`. This README explains that workflow.

---

## 1. Repository structure

```text
BESS-DispatchFinance/
├── ./optbess.py                    # Dispatch optimization and billing analysis
├── ./fflow.py                      # Project cash-flow and financial indicators
├── ./inputs/purchased_2026.csv     # User-supplied demand profile
└── README.md
```

Running the dispatch example also generates CSV reports in the working directory.

The demand dataset is an input requirement; the filename above reflects the example configuration.

---

## 2. Requirements and installation

Use **Python 3.10 or later**.

Install the required packages:

```bash
python -m venv .venv
```

Activate the virtual environment:

```bash
# Linux / macOS
source .venv/bin/activate

# Windows PowerShell
.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install numpy pandas matplotlib matplot2tikz pulp
```

`fflow.py` uses only the Python standard library.

`optbess.py` uses PuLP and, by default, its CBC solver interface. Check available solvers with:

```bash
python -c "import pulp; print(pulp.listSolvers(onlyAvailable=True))"
```

The default execution requires `PULP_CBC_CMD` to be available. Solver installation requirements can vary by platform.

> `matplot2tikz` is imported when `optbess.py` starts, so it must be installed even if LaTeX export is not used, unless the import is removed or made optional.

---

## 3. Analysis workflow

```text
15-minute demand profile + electricity tariffs + BESS parameters
                              │
                              ▼
                         optbess.py
                              │
                   Energy and demand savings
                              │
                 Manual transfer of annual totals
                              │
                              ▼
                           fflow.py
                              │
                  Cash flows, NPV, IRR, payback
```

Recommended sequence:

1. Prepare and validate a complete demand profile.
2. Confirm tariff rates, billing rules, and timestamp conventions.
3. Configure BESS operating parameters.
4. Run dispatch optimization.
5. Review billing results and constraint verification.
6. Transfer representative annual savings into the financial model.
7. Run the financial assessment.
8. Test sensitivities such as CAPEX, savings growth, O&M, and residual value.

---

## 4. Dispatch optimization — `optbess.py`

### 4.1 Input demand data

The example reads:

```python
purchased_demand = pd.read_csv("./purchased_2026.csv")
demand = purchased_demand["PowerDemand"].to_numpy()
```

The CSV must contain a `PowerDemand` column with **average power in MW** for consecutive 15-minute intervals:

```csv
PowerDemand
42.10
41.85
41.60
41.40
```

Input requirements:

- One row per 15-minute interval.
- Finite, nonnegative demand values.
- No missing or duplicated intervals.
- Demand in **MW**, not kW or interval energy in kWh.

If the source contains kW:

```python
demand = purchased_demand["PowerDemand"].to_numpy() / 1000
```

If the source contains energy per 15-minute interval in kWh:

```python
demand = purchased_demand["Energy_kWh"].to_numpy() / 250
```

### 4.2 Timestamps

The example constructs timestamps using:

```python
PROFILE_START = "2026-01-01 00:00"

timestamps = pd.date_range(
    start=PROFILE_START,
    periods=len(demand),
    freq="15min",
    tz="America/Costa_Rica",
)
```

Timestamps identify the **start** of each interval.

- Set `PROFILE_START` to the actual first interval.
- If the source provides timestamps, use and validate those instead.
- If source timestamps identify interval ends, subtract 15 minutes.
- Timezone-aware timestamps are converted to `America/Costa_Rica`.
- Naive timestamps are assumed to represent Costa Rica local time.

> Generating timestamps from row count does not detect gaps in the original dataset. Check source-data continuity before assigning a synthetic time index.

### 4.3 Tariff configuration

The example uses three daily time-of-use windows:

| Internal name | Tariff period | Interval-start schedule |
|---|---|---|
| `head` | Punta | 10:00–12:30 and 17:30–20:00 |
| `shoulder` | Valle | 06:00–10:00 and 12:30–17:30 |
| `knees` | Noche | 00:00–06:00 and 20:00–24:00 |

Each range includes its start and excludes its end. The same schedule is applied every day.

Example energy rates:

| Period | CRC/kWh | Model input: CRC/MWh |
|---|---:|---:|
| Punta | 39.95 | 39,950 |
| Valle | 32.74 | 32,740 |
| Noche | 27.79 | 27,790 |

```python
energy_tariffs = pd.DataFrame({
    "window": ["head", "shoulder", "knees"],
    "rate_per_mwh": [39.95e3, 32.74e3, 27.79e3],
})
```

Example monthly demand rates:

```python
demand_rates_per_mw = {
    "head": 2119.17e3,
    "shoulder": 2119.17e3,
    "knees": 0.0,
}
```

Demand-rate units are **CRC/MW-month**. A tariff expressed in CRC/kW-month must be multiplied by 1,000.

The model assumes:

- Separate monthly demand charges for punta and valle.
- One monthly maximum for each period, considering both of its daily windows.
- No demand charge during noche.
- Demand measurement based on the modeled 15-minute average power.

> **Tariff applicability:** These are configured assumptions, not a determination of the currently applicable regulated tariff. Verify schedules, effective dates, rates, taxes, transmission charges, minimum charges, and any other billing provisions against the relevant official tariff.

### 4.4 Historical monthly peaks

For a horizon starting partway through a month, enter peaks already recorded before the modeled intervals:

```python
HISTORICAL_PEAKS = {
    ("2026-01", "head"): 42.0,
    ("2026-01", "shoulder"): 47.0,
}
```

Peak values are in MW. Missing entries default to zero.

The billed peak for each represented month and window is:

```math
P^{bill}_{m,w}
=
\max\left(
P^{historical}_{m,w},
\max_{t\in(m,w)}P^{grid}_t
\right)
```

Historical peaks act as fixed lower bounds and cannot be reduced by subsequent battery operation.

> A one-day or partial-month profile does not establish a complete monthly bill. Unmodeled future intervals may create higher peaks. Windows absent from the modeled timestamps are not included in the generated billing table.

### 4.5 BESS configuration

Default example:

```python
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
```

| Parameter | Default | Meaning |
|---|---:|---|
| Rated energy | 10 MWh | Nominal energy capacity |
| Maximum charging power | 5 MW | AC-side charging limit |
| Maximum discharging power | 5 MW | AC-side discharging limit |
| Charging efficiency | 95% | AC-to-stored-energy efficiency |
| Discharging efficiency | 95% | Stored-energy-to-AC efficiency |
| Minimum SOC | 10% | Minimum stored-energy fraction |
| Maximum SOC | 90% | Maximum stored-energy fraction |
| Initial SOC | 50% | Starting stored-energy fraction |

The default SOC range provides **8 MWh of internal usable energy**. The conversion-efficiency product is:

$$
\eta_{RT}=0.95\times0.95=90.25\%
$$

Setting `initial_soc=None` allows the optimizer to select initial stored energy within the SOC bounds.

### 4.6 Optimization formulation

The model is a **mixed-integer linear program (MILP)**. Charging and discharging powers are continuous, while binary mode variables prevent simultaneous charging and discharging.

For each interval $t$, with $\Delta t=0.25$ hours:

**Grid balance**

```math
P^{grid}_t
=
P^{load}_t+P^{ch}_t-P^{dis}_t
```

**Stored-energy balance**

```math
E_{t+1}
=
E_t+\eta_{ch}P^{ch}_t\Delta t
-\frac{P^{dis}_t\Delta t}{\eta_{dis}}
```

**Energy bounds**

$$
SOC_{min}E_{rated}\le E_t\le SOC_{max}E_{rated}
$$

**Operating mode**

$$
0\le P^{ch}_t\le u_tP^{ch}_{max}
$$

$$
0\le P^{dis}_t\le(1-u_t)P^{dis}_{max},
\qquad u_t\in\{0,1\}
$$

**No export**

$$
P^{grid}_t\ge0
$$

**Cyclic terminal condition**

$$
E_N=E_0
$$

Stored energy is continuous across days and months. The cyclic condition applies **once over the entire optimization horizon**, not daily or monthly.

### 4.7 Objective options

Select the objective in the `optimize_bess()` call:

| Objective | Behavior |
|---|---|
| `"bill"` | Minimize energy cost plus incremental monthly demand charges |
| `"energy"` | Minimize energy cost only |
| `"peak"` | Minimize the maximum grid demand over the entire horizon |

The default `"bill"` objective is:

$$
\min
\left[
\sum_t c_tP^{grid}_t\Delta t
+
\sum_{m,w}d_{m,w}
\left(P^{bill}_{m,w}-P^{historical}_{m,w}\right)
\right]
$$

Historical demand charges are constant, so subtracting them does not change the optimal dispatch compared with minimizing the corresponding full modeled bill.

For `"energy"` and `"peak"`, demand charges are still reported but are not minimized. The `"peak"` objective has no secondary energy-cost objective.

Optional grid limits:

```python
peak_limit_mw=45.0
```

or:

```python
peak_reduction=0.10
```

These options are mutually exclusive. `peak_reduction=0.10` sets the cap to 90% of the **maximum original demand across the entire input horizon**.

An overly restrictive cap may make the model infeasible.

### 4.8 Run the dispatch model

```bash
python optbess.py
```

The script:

1. Loads demand and prepares tariff inputs.
2. Solves the dispatch MILP.
3. Requires a solver-reported proven optimal solution.
4. Independently checks modeled operating constraints.
5. Prints results.
6. Exports CSV reports.
7. Opens a dispatch plot.

For long horizons, the binary variable for every interval can increase solution time substantially.

### 4.9 Output files

| File | Contents |
|---|---|
| `bess_demand_tariffs.csv` | Monthly/window demand rates and historical peaks |
| `bess_dispatch.csv` | Interval demand, price, charging, discharging, and grid power |
| `bess_soc.csv` | Stored energy and SOC at interval boundaries |
| `bess_billing.csv` | Billing results by month and tariff window |
| `bess_monthly.csv` | Monthly energy quantities, charges, and savings |
| `bess_summary.csv` | Horizon-wide economic and battery metrics |

Important summary fields:

| Field | Meaning |
|---|---|
| `energy_cost_savings` | Baseline energy cost minus optimized energy cost |
| `demand_charge_savings` | Baseline demand charges minus optimized demand charges |
| `decision_cost_savings` | Combined energy and demand savings |
| `conversion_loss_mwh` | Calculated charging and discharging losses |
| `equivalent_full_cycles_rated_capacity` | Internal throughput divided by twice rated energy capacity |

Energy savings already account for charging consumption and conversion losses through the optimized grid profile. Do not deduct those losses again as an additional energy expense.

The reported energy and demand savings are components of the **same dispatch**, not results from separately optimized services.

### 4.10 Plotting and LaTeX export

The provided plotting functions currently select a hard-coded day:

```python
[26592:26592 + 96]
```

This is not a general full-horizon plotting configuration.

Before running with shorter data:

- Change the slice to a valid 96-interval day, such as `[0:96]`; or
- Modify the plotting functions to use the full horizon; or
- Comment out `plot_bess_result(result)` in the example execution.

When plotting SOC for a complete day, use **97 boundary states** for the 96 power intervals if the final boundary is to be shown.

Optional LaTeX export is available through:

```python
plot_bess_result_simple(result, texfig=True)
```

Create the destination directory first:

```bash
mkdir Texfigs
```

The configured export path is `./Texfigs/fig10.tex`.

---

## 5. Financial assessment — `fflow.py`

### 5.1 Scope

The financial script evaluates an **unlevered project**, labeled:

```text
Scenario A: CNFL 100% inversión (sin deuda)
```

It includes:

- Initial BESS investment.
- Annual avoided electricity costs.
- O&M costs and escalation.
- Straight-line depreciation.
- Income tax on positive EBIT.
- Optional terminal residual value.
- Pre-tax and after-tax financial indicators.

No debt financing, working capital, or replacement expenditure is modeled.

### 5.2 Default assumptions

| Assumption | Default |
|---|---:|
| Technical life | 15 years |
| Evaluation horizon | 10 years |
| Discount rate | 8.97% annually |
| Installed rated capacity | 10,000 kWh |
| Battery cost assumption | 195 USD/kWh |
| Exchange-rate assumption | 470.14 CRC/USD |
| Initial CAPEX | CRC 916,773,000 |
| Year-1 savings growth basis | Energy plus demand savings |
| Annual savings growth | 3% |
| Year-1 O&M | 3% of CAPEX |
| O&M escalation, year 1 → 2 | 2.07% |
| O&M escalation thereafter | 3% annually |
| Income tax rate | 30% |
| Depreciation period | 15 years |
| Residual value enabled | Yes |

CAPEX is calculated as:

```python
cost_per_kWh = 195.0 * 470.14
installed_kWh = 10 * 1e3
CAPEX_BESS = cost_per_kWh * installed_kWh
```

Confirm that the cost assumption covers the intended project scope. PCS, civil works, interconnection, engineering, taxes, and contingencies are not separately itemized.

### 5.3 Annual savings

The supplied values are:

```python
energy_saving = 29.039052600423393 * 1e6
demand_saving = 254.30045620684598 * 1e6
```

Their sum defines year-1 avoided costs:

$$
S_1=S_{energy}+S_{demand}
$$

Subsequent savings are:

$$
S_t=S_1(1+g)^{t-1}
$$

where `g = savings_growth_rate`.

> The 3% growth assumption directly increases annual savings. It does not model tariff changes, battery degradation, or changing demand explicitly. Support it with a defensible forecast and test alternative values.

### 5.4 O&M, depreciation, and tax

Year-1 O&M:

```math
O_1=CAPEX\times r_{O\&M}
```

For $t\ge2$:

```math
O_t
=
O_1(1+0.0207)(1+0.03)^{t-2}
```

Annual straight-line depreciation:

```math
D=\frac{CAPEX}{15}
```

Depreciation is applied through `depr_years`, then set to zero.

Operating income and tax:

```math
EBIT_t=S_t-O_t-D_t
```

```math
Tax_t=\max(EBIT_t,0)\times\tau
```

The script does not recognize tax benefits from negative EBIT or carry losses forward.

Cash flows are:

```math
CF^{pre}_t=S_t-O_t
```

```math
CF^{after}_t=EBIT_t-Tax_t+D_t
```

Year 0 is the negative initial CAPEX for both series.

### 5.5 Residual value

The default terminal value is:

```python
residual_value = (tech_life - N_YEARS) * annual_depr
```

With the default assumptions, this is approximately **CRC 305.591 million**.

It is added to both pre-tax and after-tax cash flow in the final evaluation year.

This is a **remaining-book-life proxy**, not an estimated market resale value. The script does not separately calculate disposal taxes or decommissioning costs. Under the default matching technical and depreciation lives, the proxy equals remaining book value.

If assumptions change:

- Reassess terminal value independently.
- Check whether disposal creates a taxable gain or loss.
- Avoid a negative residual value from using the formula beyond technical life.
- Consider disabling residual value for a conservative sensitivity:

```python
use_residual_value = False
```

### 5.6 Financial indicators

**Net present value**

$$
NPV=\sum_{t=0}^{N}\frac{CF_t}{(1+r)^t}
$$

**Internal rate of return**

The script estimates the rate satisfying:

$$
0=\sum_{t=0}^{N}\frac{CF_t}{(1+IRR)^t}
$$

**Simple payback**

The first integer year in which cumulative undiscounted cash flow becomes nonnegative.

Implementation notes:

- Payback is not interpolated within a year.
- Terminal residual value is included in the payback calculation when enabled.
- The Newton–Raphson IRR helper does not guarantee convergence or validate the final root.
- Nonconventional cash flows can have multiple IRRs or no meaningful IRR.
- Before-tax and after-tax NPV currently use the same discount rate; confirm that this is appropriate for the assessment.

### 5.7 Run the financial model

```bash
python fflow.py
```

The script prints:

- Assumptions.
- Annual savings, O&M, depreciation, EBIT, tax, and net income.
- Pre-tax and after-tax cash flows.
- NPV, IRR, and simple payback.

The annual table is displayed in **millions of CRC**. Headline monetary values and NPV are printed in **CRC**.

To save console output:

```bash
python fflow.py > financial_results.txt
```

---

## 6. Transfer dispatch savings to the financial model

### 6.1 Use a representative full year

For a complete and representative annual dispatch simulation:

```python
energy_saving = result["summary"]["energy_cost_savings"]
demand_saving = result["summary"]["demand_charge_savings"]
```

These correspond to:

$$
AnnualSavings
=
EnergyCostSavings+DemandChargeSavings
$$

They also equal `decision_cost_savings`, subject to numerical precision.

Do **not** add all three fields together; that would double-count savings.

### 6.2 Read the exported summary

After running `optbess.py`, annual values can be retrieved from the CSV:

```python
import pandas as pd

summary = pd.read_csv(
    "bess_summary.csv",
    index_col=0,
)["value"]

energy_saving = float(summary["energy_cost_savings"])
demand_saving = float(summary["demand_charge_savings"])

print("Year-1 energy savings, CRC:", energy_saving)
print("Year-1 demand savings, CRC:", demand_saving)
```

Copy these values into the corresponding assignments in `fflow.py`.

Alternatively, adapt `fflow.py` to read the CSV directly. Doing so introduces a pandas dependency for the financial script.

### 6.3 Integration checks

Before transferring results, verify:

- **Time coverage:** Savings represent a complete year or a justified annual forecast.
- **Billing completeness:** Monthly maxima are based on complete months where possible.
- **Battery consistency:** Dispatch rated capacity matches financial installed capacity.
- **Currency:** Both models use CRC consistently.
- **Cost scope:** The financial description matches the tariff components actually modeled.
- **No double counting:** Each avoided cost appears once.
- **Forecast consistency:** Savings escalation, O&M escalation, and discount rate use a consistent nominal/real basis.

> Do not annualize demand savings by multiplying one day's or one month's result by a fixed factor without justification. Monthly maximum-demand charges depend on the full load profile.

The comment in `fflow.py` describes energy savings as including variable transmission costs. `optbess.py` has no separate transmission-charge term; such costs are included only if embedded in the configured rates.

---

## 7. Assumptions and limitations

### Dispatch model

- Deterministic optimization with perfect knowledge of the input horizon.
- Fixed battery power, capacity, and efficiencies.
- No capacity fade, calendar aging, or cycling degradation cost.
- No auxiliary consumption or self-discharge.
- No ramp-rate or reactive-power constraints.
- No export or export compensation.
- No network power-flow or voltage constraints.
- No outage scenarios or dedicated backup-energy reserve.
- No explicit ancillary-service revenues.
- Only configured energy and demand charges are represented.
- No demand ratchets, minimum bills, or power-factor penalties unless separately implemented.

A minimum SOC is an operating bound; it is not, by itself, a quantified resilience or reliability service.

### Financial model

- No debt, financing fees, or debt-service analysis.
- No battery augmentation, replacement, or mid-life overhaul.
- No explicit degradation effect on future savings.
- No working capital.
- No separate decommissioning provision.
- No tax-loss carryforward.
- No uncertainty or probabilistic risk analysis.
- Residual value is based on a simplified proxy.

The CNFL scenario label and default tax assumptions do not establish the entity's actual tax or regulatory treatment.

---

## 8. Troubleshooting

| Issue | Suggested action |
|---|---|
| `KeyError: 'PowerDemand'` | Confirm the CSV column name and delimiter. |
| Solver is unavailable | Check `pulp.listSolvers(onlyAvailable=True)` and install/configure a supported solver. |
| No proven optimal solution | Check feasibility, grid cap, SOC bounds, charging opportunities, and solver termination. |
| Constraint verification fails | Inspect violation magnitudes, solver precision, and data scaling before changing tolerance. |
| Plot dimension mismatch | Replace the hard-coded day slice with one inside the dataset or disable plotting. |
| Unexpected demand charges | Verify MW/kW conversions, tariff windows, historical peaks, and month coverage. |
| Negative energy savings | Bill-optimal dispatch may increase energy costs while reducing demand charges by more. |
| Unstable IRR | Inspect cash-flow signs and validate the result using a more robust financial routine. |
| LaTeX export fails | Confirm `matplot2tikz` is installed and `Texfigs/` exists. |

---

## 9. Suggested extensions

- Automate data transfer between dispatch and finance.
- Add configuration files for tariffs, BESS parameters, and financial assumptions.
- Add input-data completeness checks and unit tests.
- Replace hard-coded plot slices with date-based selection.
- Model degradation, augmentation, and replacement costs.
- Add annual tariff and demand scenarios.
- Implement rolling-horizon dispatch with forecast uncertainty.
- Add backup reserve and outage-service valuation.
- Use a validated IRR routine and fractional payback.
- Export financial cash flows to CSV.

---

## 10. Disclaimer

This repository supports technical and economic screening. Results depend on input quality, tariff interpretation, operating assumptions, and financial treatment. Validate these items independently before using results for investment decisions, regulatory filings, procurement, or operational control.
