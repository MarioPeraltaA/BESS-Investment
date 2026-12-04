# ---------------
# Helper functions
# ---------------

def npv(rate, cfs):
    """Net Present Value of a series of cash flows cfs[0..N]."""
    return sum(cf / ((1 + rate) ** t) for t, cf in enumerate(cfs))


def irr(cfs, guess=0.1, tol=1e-6, max_iter=1000):
    """Internal Rate of Return via simple Newton-Raphson."""
    r = guess
    for i in range(max_iter):
        f = 0.0
        df = 0.0
        for t, cf in enumerate(cfs):
            denom = (1 + r) ** t
            f += cf / denom
            if t > 0:
                df -= t * cf / ((1 + r) ** (t + 1))
        if abs(df) < 1e-12:
            break
        r_new = r - f / df
        if abs(r_new - r) < tol:
            print(">>> Iter:", i)
            return r_new
        r = r_new
    return r


def simple_payback(cfs):
    """
    Simple payback period in years (non-discounted).
    Returns None if never recovers.
    """
    cum = 0.0
    for t, cf in enumerate(cfs):
        cum += cf
        if cum >= 0 and t > 0:
            return t
    return None


# ==========================
# Scenario A: CNFL 100% CAPEX
# Proyecto puro, sin deuda
# ==========================

# --------
# Premises
# --------
tech_life = 15
N_YEARS = 10                      # Horizon (years) from official table
discount_rate = 0.0897            # 8.97% annual (UAFC, CNFL cost of capital)

cost_per_kWh = 195.0 * 470.14          # CRC / kWh
installed_kWh = 10*1e3                 # kWh
CAPEX_BESS = cost_per_kWh * installed_kWh

# Savings (avoided cost) from BESS operation
# Total CRC saving in year 1, with 3% growth per year
# ---------------------------------------------------



# Annual saving due to arbitrage this includes variable transmission costs in CRC
energy_saving = 29.039052600423393 * 1e6
# Annual saving due to peak shaving in CRC
demand_saving = 254.30045620684598 * 1e6
annual_savings_base = (energy_saving + demand_saving)    # CRC/year in year 1
savings_growth_rate = 0.03        # 3%/year  <- Pay attention to this parameter

# O&M costs
annual_OandM_rate = 0.03              # Year-1 O&M = 3% of CAPEX
annual_OandM_base = CAPEX_BESS * annual_OandM_rate

# Annual escalation between operating years
OandM_first_escalation = 0.0207        # From year 1 to year 2
OandM_subsequent_escalation = 0.03     # From year 2 onward

# Tax and depreciation
tax_rate = 0.30                          # 30% income tax
depr_years = 15                          # straight-line depreciation over 15 years
annual_depr = CAPEX_BESS / depr_years    # accounting depreciation

# Residual (salvage) value at end of horizon (optional)
use_residual_value = True
residual_value = (tech_life - N_YEARS) * annual_depr       # CRC, set >0 later if you want salvage at year 10

# Notes:
# - No working capital modeled.
# - If CNFL is effectively tax-neutral in this business, set tax_rate = 0.0 to see pre-tax economics only.

# -------------------------
# Build annual cash flows
# -------------------------

years = list(range(0, N_YEARS + 1))   # 0... 10

savings = []
OandM = []
depr = []
EBIT = []
tax = []
net_income = []
cf_after_tax = []    # Proyecto (after tax)
cf_pre_tax = []      # Proyecto (savings - O&M)

for t in years:
    if t == 0:
        # Year 0: investment only
        savings_t = 0.0
        OandM_t = 0.0
        depr_t = 0.0
        ebit_t = 0.0
        tax_t = 0.0
        ni_t = 0.0

        cf_pre_tax_t = -CAPEX_BESS
        cf_after_tax_t = -CAPEX_BESS

    else:
        # Savings in year t
        savings_t = annual_savings_base * ((1 + savings_growth_rate) ** (t - 1))

        # O&M in year t
        if t == 1:
            OandM_t = annual_OandM_base
        else:
            OandM_t = (
                annual_OandM_base
                * (1 + OandM_first_escalation)
                * (1 + OandM_subsequent_escalation) ** (t - 2)
            )

        # Depreciation: straight-line until depr_years, then 0
        if t <= depr_years:
            depr_t = annual_depr
        else:
            depr_t = 0.0

        # EBIT = revenues - cash OPEX - depreciation
        ebit_t = savings_t - OandM_t - depr_t

        # Tax (only if EBIT > 0)
        if ebit_t > 0:
            tax_t = tax_rate * ebit_t
        else:
            tax_t = 0.0

        # Net income
        ni_t = ebit_t - tax_t

        # Cash flow after tax = NI + depreciation (since depreciation is non-cash)
        cf_after_tax_t = ni_t + depr_t

        # Cash flow pre-tax (for comparison): just savings - O&M
        cf_pre_tax_t = savings_t - OandM_t

        # Add residual value in the last year (if any)
        if use_residual_value and (t == N_YEARS):
            cf_after_tax_t += residual_value
            cf_pre_tax_t += residual_value

    # Store
    savings.append(savings_t)
    OandM.append(OandM_t)
    depr.append(depr_t)
    EBIT.append(ebit_t)
    tax.append(tax_t)
    net_income.append(ni_t)
    cf_after_tax.append(cf_after_tax_t)
    cf_pre_tax.append(cf_pre_tax_t)


# -------------------
# Compute indicators
# -------------------

van_pre_tax = npv(discount_rate, cf_pre_tax)
van_after_tax = npv(discount_rate, cf_after_tax)

tir_pre_tax = irr(cf_pre_tax, guess=0.1)
tir_after_tax = irr(cf_after_tax, guess=0.1)

payback_pre_tax = simple_payback(cf_pre_tax)
payback_after_tax = simple_payback(cf_after_tax)


# -------------
# Print results
# -------------

print("Scenario A: CNFL 100% inversión (sin deuda)")
print("===========================================")
print(f"Horizon (years):              {N_YEARS}")
print(f"Discount rate:                {discount_rate*100:.2f} %")
print(f"CAPEX BESS:                   CRC. {CAPEX_BESS:,.0f}")
print(f"Annual savings (year 1):      CRC. {annual_savings_base:,.0f}")
print(f"Savings growth rate:          {savings_growth_rate*100:.2f} %/year")
print(f"Annual O&M (year 1):          CRC. {annual_OandM_base:,.0f}")
print(
    f"O&M escalation (year 1 -> 2):  "
    f"{OandM_first_escalation*100:.2f} %"
)
print(
    f"O&M escalation thereafter:    "
    f"{OandM_subsequent_escalation*100:.2f} %/year"
)

print(f"Tax rate:                     {tax_rate*100:.2f} %")
print(f"Depreciation years:           {depr_years}")
print(f"Annual depreciation:          CRC. {annual_depr:,.0f}")
print(f"Use residual value:           {use_residual_value}")
print(f"Residual value (year {N_YEARS}): CRC. {residual_value:,.0f}")
print()

header = (
    "Year |  Savings   |   O&M     | Deprec.  |   EBIT    |   Tax    | Net Inc. | "
    "CF pre-tax | CF after-tax"
)
print(header)
print("-" * len(header))

for t in years:
    print(f"{t:4d} | "
          f"{savings[t]*1e-6:9.2f} | "
          f"{OandM[t]*1e-6:9.2f} | "
          f"{depr[t]*1e-6:9.2f} | "
          f"{EBIT[t]*1e-6:9.2f} | "
          f"{tax[t]*1e-6:9.2f} | "
          f"{net_income[t]*1e-6:9.2f} | "
          f"{cf_pre_tax[t]*1e-6:10.2f} | "
          f"{cf_after_tax[t]*1e-6:12.2f}")

print("\nIndicators (pre-tax):")
print(f"NPV (VAN) at {discount_rate*100:.2f}%:  CRC. {van_pre_tax:,.2f}")
print(f"IRR (TIR):                             {tir_pre_tax*100:.2f} %")
if payback_pre_tax is not None:
    print(f"Simple payback:                        {payback_pre_tax} years")
else:
    print("Simple payback:                        > horizon (not recovered)")

print("\nIndicators (after-tax):")
print(f"NPV (VAN) at {discount_rate*100:.2f}%:  CRC. {van_after_tax:,.2f}")
print(f"IRR (TIR):                             {tir_after_tax*100:.2f} %")
if payback_after_tax is not None:
    print(f"Simple payback:                        {payback_after_tax} years")
else:
    print("Simple payback:                        > horizon (not recovered)")
