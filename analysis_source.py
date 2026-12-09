# %% [markdown]
# # Space Weather & Satellite Solar-Array Telemetry Analytics
# **Course Challenge – Data Analysis & Algorithm Engineering**
#
# Datasets: `RAW_Satellite_Power_Panel1_Panel2_May2024.csv` (1-min telemetry) and `All_spaceweather_5M.xlsx` (5-min GOES particle flux + solar-wind / geomagnetic indices), May 2024.
#
# **Notebook map** (mirrors the assessment sections)
# 1. Setup & problem framing
# 2. Data understanding, preparation & integration (with before/after evidence)
# 3. Feature engineering, feature selection & algorithmic complexity
# 4. Model development (reference + advanced models, leakage-free temporal validation)
# 5. Evaluation & performance analysis
# 6. Statistical validation & significance
# 7. Bonus: is there a space-weather ↔ solar-power relationship?
# 8. Technical decision log, limitations and conclusions
#
# Everything is reproducible: run all cells top-to-bottom (≈10–15 min on 2 CPU cores). Figures are written to `figures/`, key numbers to `results.json`.

# %%
import warnings, time, json, tracemalloc, math, itertools
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.feature_selection import mutual_info_regression
from sklearn.linear_model import Ridge, LassoCV
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import statsmodels.api as sm
from statsmodels.tsa.stattools import grangercausalitytests

warnings.filterwarnings('ignore')
SEED = 42
np.random.seed(SEED)
FIG = Path('figures'); FIG.mkdir(exist_ok=True)
RES = {}          # key numbers, dumped to results.json at the end
C = dict(p1='#1f77b4', p2='#ff7f0e', tot='#2ca02c', bad='#d62728', grey='#7f7f7f', ref='#9467bd')
plt.rcParams.update({'figure.dpi': 110, 'axes.grid': True, 'grid.alpha': .25, 'axes.spines.top': False,
                     'axes.spines.right': False, 'font.size': 10, 'axes.titleweight': 'bold'})

def savefig(name):
    plt.tight_layout(); plt.savefig(FIG / f'{name}.png', dpi=150, bbox_inches='tight'); plt.show()

def find(name):
    for d in [Path('.'), Path('data'), Path('..'), Path('../data')]:
        if (d / name).exists():
            return d / name
    raise FileNotFoundError(f'Put {name} next to the notebook or in ./data')

RAW_CSV = find('RAW_Satellite_Power_Panel1_Panel2_May2024.csv')
SW_XLSX = find('All_spaceweather_5M.xlsx')
print(RAW_CSV, SW_XLSX)

# %% [markdown]
# ## 1. Problem definition & analytical objectives
# A CubeSat orbits every ≈90 min; its two solar panels deliver power only in sunlight. Ground operators want to (i) **estimate/predict the generated solar power** and (ii) know whether **space weather** (May 2024 contains the G5 "Gannon" storm of 10–11 May and a major solar-proton event) degrades it.
#
# **Objectives**
# | # | Objective | Operational meaning |
# |---|---|---|
# | O1 | Build a clean, time-consistent integrated dataset | trustworthy telemetry for monitoring |
# | O2 | Predict `Total_Solar_Power_W` *h* minutes ahead using only information available at forecast time | power-budget forecasting / anomaly baseline |
# | O3 | Compare a physical reference solution against ≥2 advanced learners with leakage-free validation | justify model complexity |
# | O4 | Test (statistically **and** practically) whether space weather affects panel output | mission-assurance question |
#
# **Primary task definition:** one-step-ahead forecast (h = 1 min) of total panel power, with 15- and 45-min horizons as sensitivity checks.

# %% [markdown]
# ## 2. Data understanding, preparation & integration
# ### 2.1 Raw telemetry – structure, units, quality

# %%
raw = pd.read_csv(RAW_CSV)
raw['timestamp'] = pd.to_datetime(raw['timestamp'], utc=True)
units = {'v_in_0': 'mV (ADC)', 'c_in_0': 'mA (ADC)', 'v_in_1': 'mV (ADC)', 'c_in_1': 'mA (ADC)',
         'Panel1_Voltage_V': 'V', 'Panel1_Current_A': 'A', 'Panel1_Power_W': 'W',
         'Panel2_Voltage_V': 'V', 'Panel2_Current_A': 'A', 'Panel2_Power_W': 'W', 'Total_Solar_Power_W': 'W'}
struct = pd.DataFrame({'dtype': raw.dtypes.astype(str), 'unit': pd.Series(units), 'non-null': raw.count(),
                       'min': raw.drop(columns='timestamp').min(), 'median': raw.drop(columns='timestamp').median(),
                       'max': raw.drop(columns='timestamp').max()}).drop('timestamp')
display(struct.round(3))

dt = raw['timestamp'].diff().dropna().dt.total_seconds()
audit = {
    'rows': len(raw), 'start': str(raw.timestamp.min()), 'end': str(raw.timestamp.max()),
    'sampling_seconds (unique)': sorted(dt.unique().tolist()),
    'duplicated timestamps': int(raw.timestamp.duplicated().sum()),
    'monotonic increasing': bool(raw.timestamp.is_monotonic_increasing),
    'missing values': int(raw.isna().sum().sum()),
    'negative values': int((raw.drop(columns='timestamp') < 0).sum().sum()),
}
# raw (mV, mA) vs derived (V, A, W) consistency
audit['max |V_derived - mV/1000| (P1,P2)'] = float(max((raw.Panel1_Voltage_V - raw.v_in_0 / 1e3).abs().max(), (raw.Panel2_Voltage_V - raw.v_in_1 / 1e3).abs().max()))
audit['max |A_derived - mA/1000| (P1,P2)'] = float(max((raw.Panel1_Current_A - raw.c_in_0 / 1e3).abs().max(), (raw.Panel2_Current_A - raw.c_in_1 / 1e3).abs().max()))
audit['max |P - V*I| (P1,P2)'] = float(max((raw.Panel1_Power_W - raw.Panel1_Voltage_V * raw.Panel1_Current_A).abs().max(), (raw.Panel2_Power_W - raw.Panel2_Voltage_V * raw.Panel2_Current_A).abs().max()))
audit['max |Total - P1 - P2|'] = float((raw.Total_Solar_Power_W - raw.Panel1_Power_W - raw.Panel2_Power_W).abs().max())
audit['share of minutes with zero power (eclipse)'] = float((raw.Total_Solar_Power_W == 0).mean())
audit['zero-current but V>1 V (inconsistent)'] = int(((raw.Panel1_Current_A == 0) & (raw.Panel1_Voltage_V > 1)).sum())
audit['current>0 but V<1 V (inconsistent)'] = int(((raw.Panel1_Current_A > 0) & (raw.Panel1_Voltage_V < 1)).sum())
for k, v in audit.items():
    print(f'{k:55s} {v}')
RES['raw_audit'] = audit

# %% [markdown]
# **Findings on the telemetry**
# * Perfectly regular 60-s sampling, no gaps, duplicates, NaNs or negative values.
# * Derived columns are *exact* transformations of the raw ADC columns (mV→V, mA→A, P = V·I, Total = P1 + P2; residuals ≈ 1e-9 = float round-off). The raw `v_in/c_in` columns therefore carry **no extra information** and are dropped to avoid 100 % collinear features.
# * 50 % of the minutes have zero power: the satellite is in **eclipse**. In eclipse the voltage reads a ≈ 50 mV dark offset while the current is 0, so power is exactly 0 – physically consistent (no invalid V/I combinations).
# * Because the target is exactly V·I summed over two panels, V/I/P at the *same* minute would be **target leakage**; only lagged values may be used as predictors (enforced in §3).
#
# ### 2.2 Orbit / eclipse structure

# %%
tel = raw.set_index('timestamp').sort_index()
tel['sunlit'] = (tel.Total_Solar_Power_W > 0).astype(int)
state = tel.sunlit.values
chg = np.r_[True, state[1:] != state[:-1]]
run_id = np.cumsum(chg) - 1
starts = np.flatnonzero(chg)
lens = np.diff(np.r_[starts, len(state)])
rstate = state[starts]
sun_runs, ecl_runs = lens[rstate == 1], lens[rstate == 0]
onsets = starts[(rstate == 1)]
periods = np.diff(onsets)
orbit = {'orbits': int(len(onsets)), 'period_min_median': float(np.median(periods)), 'period_range': [int(periods.min()), int(periods.max())],
         'sunlit_run_median': float(np.median(sun_runs)), 'sunlit_run_range': [int(sun_runs.min()), int(sun_runs.max())],
         'eclipse_run_median_(interior)': float(np.median(ecl_runs[1:-1])), 'sunlit_current_gt0_equals_power_gt0': bool(((tel.Panel1_Current_A > 0) | (tel.Panel2_Current_A > 0)).eq(tel.sunlit.astype(bool)).all())}
print(orbit); RES['orbit'] = orbit
P_ORB = int(round(np.median(periods)))      # 90 min  (nominal LEO period)
SUN_LEN = int(round(np.median(sun_runs)))   # 45 min sunlit per orbit

sunp = tel[tel.sunlit == 1]
fig, ax = plt.subplots(1, 3, figsize=(15, 3.6))
seg = tel.iloc[:270]
ax[0].plot((seg.index - seg.index[0]).total_seconds() / 60, seg.Panel1_Power_W, c=C['p1'], label='Panel 1')
ax[0].plot((seg.index - seg.index[0]).total_seconds() / 60, seg.Panel2_Power_W, c=C['p2'], label='Panel 2')
ax[0].plot((seg.index - seg.index[0]).total_seconds() / 60, seg.Total_Solar_Power_W, c=C['tot'], label='Total')
ax[0].set(title='Three orbits: sunlight / eclipse cycle', xlabel='minutes from 2024-05-01 00:00 UTC', ylabel='Power (W)'); ax[0].legend(frameon=False)
ax[1].hist(sunp.Total_Solar_Power_W, bins=60, color=C['tot'], alpha=.8, density=True)
xx = np.linspace(sunp.Total_Solar_Power_W.min(), sunp.Total_Solar_Power_W.max(), 200)
ax[1].plot(xx, stats.norm.pdf(xx, sunp.Total_Solar_Power_W.mean(), sunp.Total_Solar_Power_W.std()), 'k--', label='Normal fit')
ax[1].set(title='Sunlit total power distribution', xlabel='W'); ax[1].legend(frameon=False)
d = sunp.groupby(sunp.index.floor('D'))[['Panel1_Power_W', 'Panel2_Power_W', 'Total_Solar_Power_W']].mean()
for c_, col in zip(d.columns, [C['p1'], C['p2'], C['tot']]):
    ax[2].plot(d.index.day, d[c_], 'o-', c=col, ms=3, label=c_.replace('_Power_W', '').replace('_Solar', ''))
ax[2].set(title='Daily mean sunlit power', xlabel='day of May 2024', ylabel='W'); ax[2].legend(frameon=False)
savefig('fig01_telemetry_overview')
sp = sunp.Total_Solar_Power_W
print(f'Sunlit total power: mean {sp.mean():.3f} W, sd {sp.std():.3f} W (CV {sp.std()/sp.mean():.1%}), skew {stats.skew(sp):.3f}, Shapiro p (n=5000 sample) {stats.shapiro(sp.sample(5000, random_state=0))[1]:.3f}')
RES['sunlit'] = {'mean': float(sp.mean()), 'sd': float(sp.std()), 'cv': float(sp.std() / sp.mean()), 'p1_mean': float(sunp.Panel1_Power_W.mean()), 'p2_mean': float(sunp.Panel2_Power_W.mean())}

# %% [markdown]
# **Findings**: the orbit is a rigid 90-min cycle (≈45 min sunlit, ≈45 min eclipse) with a ±1-min jitter of the transition times (timestamps are quantised to 1 min). While sunlit the power is a stationary, near-Gaussian signal (CV ≈ 7 %) with no visible trend. The *dominant, predictable* structure is therefore the **eclipse schedule**; everything inside the sunlit arc looks like measurement noise around a constant. This shapes the whole modelling strategy.
#
# ### 2.3 Space-weather workbook – structure and quality
# The sheet `goess_part_flux_P5M` mixes two sources side by side: **GOES particle fluxes** (P1…P100, E_8, E2_0, E4_0, with its own `time` column) and **solar-wind / geomagnetic indices** (proton density/temp, SW_*, AE/AL/AU, SYM/ASY, IMF B-GSE).

# %%
sw_raw = pd.read_excel(SW_XLSX, sheet_name='goess_part_flux_P5M')
orig_cols = list(sw_raw.columns)
short = ['time', 'P1', 'P5', 'P10', 'P30', 'P50', 'P100', 'E8', 'E2', 'E4', 'pden', 'ptemp', 'swd', 'sws', 'swt',
         'AE', 'AL', 'AU', 'SYMD', 'SYMH', 'ASYD', 'ASYH', 'Bx', 'By', 'Bz']
sw_raw.columns = short
GOES = ['P1', 'P5', 'P10', 'P30', 'P50', 'P100', 'E8', 'E2', 'E4']
OMNI = ['pden', 'ptemp', 'swd', 'sws', 'swt', 'AE', 'AL', 'AU', 'SYMD', 'SYMH', 'ASYD', 'ASYH', 'Bx', 'By', 'Bz']
unit_sw = dict(zip(short[1:], [c.split('(')[-1].rstrip(')') if '(' in c else 'nT/index' for c in orig_cols[1:]]))
sentinels = [-100000.0, -999.9, -1000.0]
q = pd.DataFrame({'dtype': sw_raw.dtypes.astype(str), 'unit': pd.Series(unit_sw), 'non-null': sw_raw.count(),
                  'sentinel (-1e5/-999.9/-1000)': sw_raw.isin(sentinels).sum(), 'min': sw_raw.min(numeric_only=True), 'max': sw_raw.max(numeric_only=True)})
display(q.drop('time'))

tmask = sw_raw.time.notna()
t_ok = pd.to_datetime(sw_raw.time[tmask], utc=True)
gaps = t_ok.diff().dropna()
swaudit = {'rows in sheet': len(sw_raw), 'rows WITHOUT timestamp': int((~tmask).sum()),
           'first/last timestamp': (str(t_ok.min()), str(t_ok.max())),
           'timestamp steps (min)': {str(k): int(v) for k, v in (gaps.dt.total_seconds() / 60).value_counts().items()},
           'duplicated timestamps': int(t_ok.duplicated().sum()),
           'GOES rows expected for 27 d @5min': 27 * 288, 'GOES rows present': int(tmask.sum()),
           'columns 100 % sentinel (E8,E4)': [c for c in GOES if sw_raw[c].isin(sentinels).sum() == tmask.sum()],
           'rows of OMNI-type columns': int(sw_raw.swd.notna().sum()),
           'AL values < -999 (legitimate substorm values, NOT sentinels)': int((sw_raw.AL <= -999).sum()),
           'AL values exactly equal to a sentinel': int(sw_raw.AL.isin(sentinels).sum())}
for k, v in swaudit.items(): print(f'{k:62s} {v}')
RES['sw_audit'] = swaudit

# %% [markdown]
# **Problems identified in the space-weather workbook**
# 1. **Sentinel fill values** (`-100000` for fluxes, `-999.9` / `-1000` for proton density / temperature) hidden inside numeric columns – they would wreck any mean, scaler or correlation. AL legitimately reaches −3 337 nT, so a naive "< −999 → NaN" rule would destroy real storm data; we only mask *exact* sentinel values.
# 2. `E_8` and `E4_0` are 100 % sentinel → no information, dropped.
# 3. **868 rows with no timestamp** (rows 7773–8640): they hold only solar-wind / index values. The GOES block stops on 27 May 23:55 (the end of the telemetry) while the OMNI-type block runs a full 8 641 rows (= 30 d + 1 sample).
# 4. **Timestamp inconsistency inside the sheet**: the GOES `time` column is missing 3 of the expected 7 776 steps (steps of 15 and 10 min on 1 May ≈ 08:40 and 09:05). If the sheet is read *row-by-row*, every OMNI-type value after that point would be paired with a timestamp that is **15 min too late**. Which timeline is right for the OMNI columns? Test it against well-documented event times of the May 2024 storm (public NOAA/OMNI event reports: the interplanetary shock reached ACE at ≈16:36 UTC, the sudden commencement (SSC) at Earth was ≈17:05 UTC on 10 May, SYM-H reached its minimum ≈02:14 UTC on 11 May):

# %%
pos_t = pd.Timestamp('2024-05-01', tz='UTC') + pd.to_timedelta(np.arange(len(sw_raw)) * 5, unit='m')   # strictly positional 5-min grid
sw_raw['t_sheet'] = pd.to_datetime(sw_raw.time, utc=True)
sw_raw['t_pos'] = pos_t
win = sw_raw[(sw_raw.t_pos >= '2024-05-10 15:00') & (sw_raw.t_pos <= '2024-05-10 19:00')]
ev = pd.DataFrame({
    'event': ['SW-speed jump (shock at L1) – ref ≈16:36', 'SYM-H sudden commencement jump – ref ≈17:05', 'SYM-H minimum (5-min) – ref ≈02:14 on 11 May'],
    'sheet `time` column': [win.loc[win.sws.diff().idxmax(), 't_sheet'], win.loc[win.SYMH.diff().idxmax(), 't_sheet'], sw_raw.loc[sw_raw.SYMH.idxmin(), 't_sheet']],
    'positional grid (start + 5 min × row)': [win.loc[win.sws.diff().idxmax(), 't_pos'], win.loc[win.SYMH.diff().idxmax(), 't_pos'], sw_raw.loc[sw_raw.SYMH.idxmin(), 't_pos']]})
display(ev)
shift = ((sw_raw.t_sheet - sw_raw.t_pos).dt.total_seconds() / 60)
print('Offset sheet-time minus positional time (min):', shift.value_counts().to_dict())
RES['alignment_evidence'] = ev.astype(str).to_dict('list')

# %% [markdown]
# The positional grid reproduces the documented event times (SSC 17:05, minimum 02:15) whereas the sheet `time` column is exactly 15 min late. **Decision:** the solar-wind / geomagnetic block is time-stamped *positionally* (start 2024-05-01 00:00 UTC + 5 min × row) – i.e. the GOES-derived `time` column is only trusted for the GOES flux columns, which are re-indexed onto the same grid by that column. This keeps the three missing GOES rows as honest NaNs instead of silently shifting 7 667 rows.
#
# ### 2.4 Cleaning, alignment & integration pipeline
# Steps (each justified in the decision log, §8):
# 1. Mask exact sentinels → NaN; drop all-NaN flux channels; drop untimed rows beyond the telemetry window (no satellite data exists there).
# 2. Build the 5-min master grid; place GOES by its own time column, OMNI block by position.
# 3. Interpolate only **short** gaps (≤ 15 min, in time); leave longer holes as NaN.
# 4. Remove redundant plasma duplicates (`pden`, `ptemp`: 292 sentinel rows and ρ≈0.95 / 0.90 with `swd`, `swt`).
# 5. Variance-stabilise heavy-tailed variables (log10) – see §3.
# 6. Integrate to the 1-min telemetry with a **causal "as-of" join**: a 5-min sample stamped *T* is treated as available from *T + 5 min*; each telemetry minute receives the latest *completed* space-weather sample (never a future one).

# %%
def clean_space_weather(sw_raw, t_end):
    s = sw_raw.copy()
    s[short[1:]] = s[short[1:]].mask(s[short[1:]].isin(sentinels))
    grid = pd.date_range(pd.Timestamp('2024-05-01', tz='UTC'), t_end, freq='5min')
    omni = s[OMNI].copy(); omni.index = s['t_pos']; omni = omni.reindex(grid)           # positional time for OMNI block
    goes = s.loc[s.t_sheet.notna(), GOES + ['t_sheet']].set_index('t_sheet'); goes = goes.reindex(grid)  # GOES by own timestamps
    out = pd.concat([goes.drop(columns=['E8', 'E4']), omni], axis=1)
    out = out.interpolate(method='time', limit=3, limit_area='inside')                  # ≤15-min gaps only
    return out

t_end = raw.timestamp.max().floor('5min')
sw_before = sw_raw[short[1:]].mask(sw_raw[short[1:]].isin(sentinels))
sw = clean_space_weather(sw_raw, t_end)
print('pden/ptemp vs swd/swt correlation (overlap):', round(sw_before[['pden', 'swd']].corr().iloc[0, 1], 3), round(sw_before[['ptemp', 'swt']].corr().iloc[0, 1], 3))
sw = sw.drop(columns=['pden', 'ptemp'])
before_after = pd.DataFrame({
    'rows (raw sheet)': len(sw_raw), 'rows (clean)': len(sw),
    'sentinel cells (raw)': int(sw_raw[short[1:]].isin(sentinels).sum().sum()), 'sentinel cells (clean)': 0,
    'NaN cells (clean)': int(sw.isna().sum().sum()), 'columns raw → clean': f'{len(short)-1} → {sw.shape[1]}',
    'span clean': f'{sw.index.min():%Y-%m-%d %H:%M} → {sw.index.max():%Y-%m-%d %H:%M}'}, index=['value']).T
display(before_after)
print('Remaining NaN per column:'); print(sw.isna().sum()[sw.isna().sum() > 0].to_string())

# causal as-of integration
avail = sw.copy(); avail.index = avail.index + pd.Timedelta('5min')          # available only once the 5-min interval is complete
tel_cols = ['Panel1_Voltage_V', 'Panel1_Current_A', 'Panel1_Power_W', 'Panel2_Voltage_V', 'Panel2_Current_A', 'Panel2_Power_W', 'Total_Solar_Power_W', 'sunlit']
df = pd.merge_asof(tel[tel_cols].sort_index(), avail.sort_index(), left_index=True, right_index=True, direction='backward', tolerance=pd.Timedelta('20min'))
print('Integrated 1-min frame:', df.shape, '| rows with any SW NaN:', int(df[sw.columns].isna().any(axis=1).sum()))
RES['clean'] = {'sw_rows_raw': len(sw_raw), 'sw_rows_clean': len(sw), 'sentinels_raw': int(sw_raw[short[1:]].isin(sentinels).sum().sum()), 'df_shape': list(df.shape)}

# %%
# Before / after evidence figure
fig, ax = plt.subplots(1, 3, figsize=(15, 3.6))
cnt = sw_raw[GOES + ['pden', 'ptemp']].isin(sentinels).sum()
ax[0].bar(cnt.index, cnt.values, color=[C['bad'] if v > 0 else C['grey'] for v in cnt.values]); ax[0].set_yscale('symlog')
ax[0].set(title='Before: sentinel (fill) values per column', ylabel='count (log)'); ax[0].tick_params(axis='x', rotation=60)
raw_p10 = sw_raw.P10.values
ax[1].hist(raw_p10[raw_p10 > -2e5], bins=60, color=C['bad'], alpha=.8); ax[1].set_yscale('log')
ax[1].set(title='Before: P10 incl. −100000 sentinel'); ax[1].set_xlabel('protons cm⁻² s⁻¹ sr⁻¹')
ax[2].hist(np.log10(sw.P10.dropna()), bins=60, color=C['tot'], alpha=.85)
ax[2].set(title='After: P10 cleaned, log10-transformed'); ax[2].set_xlabel('log10(P10)')
savefig('fig02_cleaning_before_after')

fig, ax = plt.subplots(1, 2, figsize=(12, 3.4))
w = sw_raw[(sw_raw.t_pos >= '2024-05-10 12:00') & (sw_raw.t_pos <= '2024-05-11 06:00')]
ax[0].plot(w.t_sheet, w.SYMH, c=C['bad'], label='sheet time column (15 min late)'); ax[0].plot(w.t_pos, w.SYMH, c=C['tot'], label='positional grid (used)')
ax[0].axvline(pd.Timestamp('2024-05-10 17:05', tz='UTC'), c='k', ls=':', label='documented SSC 17:05'); ax[0].legend(frameon=False, fontsize=8)
ax[0].set(title='Timestamp alignment test: SYM-H during G5 storm', ylabel='SYM-H (nT)'); ax[0].tick_params(axis='x', rotation=30)
ax[1].plot(sw.index, sw.SYMH, c=C['p1'], lw=.8); ax[1].set(title='Cleaned SYM-H, May 2024 (storm 10–11 May)', ylabel='nT'); ax[1].tick_params(axis='x', rotation=30)
savefig('fig03_timestamp_alignment')

# %% [markdown]
# **Evidence that the prepared data is fit for purpose**
# * Telemetry: 0 NaN, 0 duplicates, regular grid, exact physical identities (P = V·I, Total = P1+P2) → no repair necessary, and none applied (we deliberately avoided smoothing/clipping the telemetry: the noise *is* the signal to be characterised and Gaussian tails contain no invalid points).
# * Space weather: all sentinels removed, all-NaN channels dropped, timeline corrected and validated against external event times, ≤ 15-min holes interpolated; integration is causal.
# * Overlap window: both datasets cover 1–27 May 23:55 UTC → 38 876 one-minute rows.

# %% [markdown]
# ## 3. Feature engineering & algorithmic complexity
# ### 3.1 Forecast framing and leakage rule
# For a horizon *h*, every feature is computed at the **information time τ = t − h** and the target is `Total_Solar_Power_W(t)`. Nothing observed after τ is ever used (rolling windows are backward-looking, SW data are "as-of" joined, scalers/thresholds are fitted on training folds only).
#
# ### 3.2 Relationships worth investigating (EDA)
# * **Orbital phase** (time since the last sunrise): by construction the main driver. Causal phase is computed from the *observed* last eclipse→sun transition.
# * **Persistence / delayed dependence in the sunlit signal:** autocorrelation of the sunlit residual at lags 1–45 min.
# * **Space weather:** correlation of sunlit power with particle flux, solar wind, geomagnetic indices at lags up to 24 h (shown in §7; quick screening here).

# %%
res_sun = sunp.Total_Solar_Power_W - sunp.Total_Solar_Power_W.mean()
acf = [res_sun.autocorr(l) for l in range(1, 46)]
band = 1.96 / np.sqrt(len(res_sun))
print(f'Sunlit-power ACF lag1..5: {np.round(acf[:5], 3)} ; 95% white-noise band ±{band:.3f}; lags outside band: {sum(abs(a) > band for a in acf)}/45')
RES['acf'] = {'lag1': float(acf[0]), 'band': float(band), 'n_outside': int(sum(abs(a) > band for a in acf))}
# quick screen: sunlit 5-min mean power vs SW, Spearman
s5 = sunp[['Panel1_Power_W', 'Panel2_Power_W', 'Total_Solar_Power_W']].resample('5min').mean().dropna()
scr = s5.join(sw, how='inner')
screen = scr.drop(columns=['Panel1_Power_W', 'Panel2_Power_W']).corr(method='spearman')['Total_Solar_Power_W'].drop('Total_Solar_Power_W')
print('max |Spearman| between sunlit total power and any SW variable (same time):', round(screen.abs().max(), 3), 'on', screen.abs().idxmax())

# %% [markdown]
# ### 3.3 Feature construction (and why)
# | Group | Features | Rationale |
# |---|---|---|
# | **ORB** orbit/eclipse (causal) | phase since last observed sunrise at target time, sin/cos of phase (period 90 min), minutes to expected sunset/sunrise, previous sunlit length, previous period, clock drift of last sunrise, run length of current state | eclipse schedule is the dominant, near-deterministic structure |
# | **PWR** power history | total/P1/P2 power at τ, rolling means (5/15/45 min of *sunlit* values), rolling sd, value one orbit earlier at the same phase, previous-orbit sunlit mean | tests "persistence/AR" information |
# | **VI** electrical | V and I of both panels at τ | physical drivers of P = V·I |
# | **SW0** space weather now | log10 proton/electron fluxes, solar-wind density (log), speed, temperature (log), log AE, AL, AU, SYM-D/H, ASY-D/H, IMF Bx/By/Bz, \|B\|, southward Bs, dynamic pressure, v·Bs | candidate environmental drivers |
# | **SWLAG** delayed SW | 1 h/3 h/6 h/12 h/24 h lags of SYM-H, log AE, speed, log P10, Bz; 1-h SYM-H change; 6-h rolling min SYM-H; 3-h max AE; cumulative proton fluence | delayed / cumulative effects (dose) |
#
# **Scale handling:** fluxes, density, temperature, AE span 3–5 orders of magnitude with skewness > 5 → log10 transform; then `StandardScaler` (fit on training data only) for scale-sensitive models (Ridge, MLP). Tree models need no scaling.

# %%
skew_before = sw[['P1', 'P10', 'P100', 'E2', 'swd', 'swt', 'AE']].apply(lambda s: stats.skew(s.dropna()))
skew_after = sw[['P1', 'P10', 'P100', 'E2', 'swd', 'swt', 'AE']].apply(lambda s: stats.skew(np.log10(s.clip(lower=1e-3).dropna())))
display(pd.DataFrame({'skew raw': skew_before, 'skew log10': skew_after}).round(2))
RES['skew'] = {'raw_mean_abs': float(skew_before.abs().mean()), 'log_mean_abs': float(skew_after.abs().mean())}

def run_state_features(state, P=90, nominal_sun=45):
    """Causal run-length / sunrise bookkeeping. state: 0/1 array (observed sunlit flag at τ)."""
    n = len(state); idx = np.arange(n)
    chg = np.r_[True, state[1:] != state[:-1]]
    rid = np.cumsum(chg) - 1; st = np.flatnonzero(chg)
    ln = np.diff(np.r_[st, n]); rs = state[st]
    run_len = idx - st[rid] + 1
    is_on = (state == 1) & np.r_[False, state[:-1] == 0]
    last_on = np.maximum.accumulate(np.where(is_on, idx, -1))
    phase = np.where(last_on >= 0, idx - last_on, P - 1).astype(float)
    # previous completed sunlit length
    sun_ids = np.flatnonzero(rs == 1)
    prev_sun = np.full(len(st), float(nominal_sun))
    for k, r in enumerate(sun_ids):
        nxt_ecl = r + 1
        if nxt_ecl < len(st): prev_sun[nxt_ecl] = ln[r]
        if k + 1 < len(sun_ids): prev_sun[sun_ids[k + 1]] = ln[r]
    # previous completed period (onset-to-onset) and drift of last onset
    onsets = np.flatnonzero(is_on)
    k = np.searchsorted(onsets, idx, side='right') - 1
    per = np.full(n, float(P))
    ok = k >= 1
    per[ok] = (onsets[k[ok]] - onsets[k[ok] - 1])
    drift = np.where(k >= 0, onsets[np.clip(k, 0, None)] % P, 0).astype(float)
    return run_len.astype(float), phase, prev_sun[rid], per, drift

KEY_LAG = {'SYMH': 'SYMH', 'logAE': 'logAE', 'sws': 'sws', 'logP10': 'logP10', 'Bz': 'Bz'}
LAGS_MIN = [60, 180, 360, 720, 1440]

def make_features(frame, h=1, P=P_ORB, sun_len=SUN_LEN):
    """Feature matrix at information time τ and target y(t=τ+h). Fully causal."""
    f = pd.DataFrame(index=frame.index)
    state = frame.sunlit.values
    run_len, phase, prev_sun, per, drift = run_state_features(state, P, sun_len)
    pt = (phase + h)                                       # expected phase at target time
    ptm = pt % P
    f['o_phase_t'] = ptm; f['o_sin'] = np.sin(2 * np.pi * ptm / P); f['o_cos'] = np.cos(2 * np.pi * ptm / P)
    f['o_to_sunset'] = sun_len - ptm; f['o_to_sunrise'] = P - ptm
    f['o_state_now'] = state; f['o_run_len'] = run_len; f['o_prev_sun_len'] = prev_sun; f['o_prev_period'] = per; f['o_drift'] = drift
    tot = frame.Total_Solar_Power_W; pw = tot.where(frame.sunlit == 1).ffill()   # last known sunlit value carried through eclipse (causal)
    f['w_tot0'] = tot; f['w_p1_0'] = frame.Panel1_Power_W; f['w_p2_0'] = frame.Panel2_Power_W
    for w in (5, 15, 45): f[f'w_roll{w}'] = pw.rolling(w, min_periods=1).mean()
    f['w_sd15'] = pw.rolling(15, min_periods=3).std()
    f['w_prev_orbit_same_phase'] = tot.shift(P - h)
    f['w_prev_orbit_sun_mean'] = pw.rolling(P, min_periods=10).mean()
    for c in ['Panel1_Voltage_V', 'Panel1_Current_A', 'Panel2_Voltage_V', 'Panel2_Current_A']: f['v_' + c] = frame[c]
    S = pd.DataFrame(index=frame.index)
    for c in ['P1', 'P5', 'P10', 'P30', 'P50', 'P100', 'E2', 'swd', 'swt', 'AE']:
        S['log' + c if c in ('AE', 'swd', 'swt') else 'log' + c] = np.log10(frame[c].clip(lower=1e-3))
    for c in ['sws', 'AL', 'AU', 'SYMD', 'SYMH', 'ASYD', 'ASYH', 'Bx', 'By', 'Bz']: S[c] = frame[c]
    S['Btot'] = np.sqrt(frame.Bx ** 2 + frame.By ** 2 + frame.Bz ** 2)
    S['Bs'] = (-frame.Bz).clip(lower=0)
    S['Pdyn'] = 1.6726e-6 * frame.swd * frame.sws ** 2
    S['vBs'] = frame.sws * S.Bs * 1e-3
    for c in S.columns: f['s_' + c] = S[c]
    base = pd.DataFrame({'SYMH': S.SYMH, 'logAE': S.logAE, 'sws': S.sws, 'logP10': S.logP10, 'Bz': S.Bz})
    for c in base.columns:
        for L in LAGS_MIN: f[f'l_{c}_{L}'] = base[c].shift(L)
    f['l_dSYMH_1h'] = S.SYMH - S.SYMH.shift(60)
    f['l_SYMH_min6h'] = S.SYMH.rolling(360, min_periods=1).min()
    f['l_AE_max3h'] = frame.AE.rolling(180, min_periods=1).max()
    f['l_logP10_cumfluence'] = np.log10(frame.P10.clip(lower=0).cumsum().clip(lower=1e-3))
    y = tot.shift(-h)
    return f, y

GROUPS = lambda cols: {'ORB': [c for c in cols if c.startswith('o_')], 'PWR': [c for c in cols if c.startswith('w_')], 'VI': [c for c in cols if c.startswith('v_')],
                       'SW0': [c for c in cols if c.startswith('s_')], 'SWLAG': [c for c in cols if c.startswith('l_')]}

def prepare(frame, h=1):
    X, y = make_features(frame, h)
    m = X.notna().all(axis=1) & y.notna()
    X, y = X[m], y[m]
    X = X.iloc[100:]; y = y.iloc[100:]               # burn-in for short windows
    return X, y

X1, y1 = prepare(df, 1)
X1 = X1.iloc[1340:]; y1 = y1.iloc[1340:]               # all lag windows (24 h) fully populated
G = GROUPS(X1.columns)
print('Feature matrix', X1.shape, {k: len(v) for k, v in G.items()}, '| target rows:', len(y1), '| span', X1.index.min(), '→', X1.index.max())
RES['features'] = {'n_total': int(X1.shape[1]), 'groups': {k: len(v) for k, v in G.items()}, 'rows': int(len(y1))}

# %% [markdown]
# ### 3.4 Redundancy & relevance
# Space-weather variables are strongly inter-correlated (P1…P100, AE/AU/AL, SYM-D/H, B components). Redundancy is detected by hierarchical clustering of |Spearman ρ| (distance 1 − |ρ|, cut at ρ = 0.9); one representative per cluster is kept.

# %%
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
sw_cols = G['SW0'] + G['SWLAG']
rho = X1[sw_cols].corr(method='spearman').abs().fillna(0)
Z = linkage(squareform(1 - rho.values, checks=False), 'average')
cl = fcluster(Z, t=0.1, criterion='distance')
keep = [sw_cols[np.where(cl == k)[0][0]] for k in np.unique(cl)]
print(f'{len(sw_cols)} space-weather features → {len(keep)} after removing |ρ|>0.9 redundancy; dropped examples:', [c for c in sw_cols if c not in keep][:8])
RES['redundancy'] = {'sw_features': len(sw_cols), 'kept': len(keep)}
fig, ax = plt.subplots(figsize=(7.2, 6))
im = ax.imshow(rho.loc[G['SW0'], G['SW0']].values, cmap='viridis', vmin=0, vmax=1)
ax.set_xticks(range(len(G['SW0']))); ax.set_xticklabels([c[2:] for c in G['SW0']], rotation=90, fontsize=7)
ax.set_yticks(range(len(G['SW0']))); ax.set_yticklabels([c[2:] for c in G['SW0']], fontsize=7); ax.grid(False)
plt.colorbar(im, label='|Spearman ρ|'); ax.set_title('Redundancy among instantaneous space-weather features')
savefig('fig04_sw_redundancy')

# %% [markdown]
# ### 3.5 Train / validation / test strategy (defined once, used everywhere)
# * Chronological split of the 27 days: **development = first 80 %** (≈ 1–22 May, includes the G5 storm), **test = last 20 %** (≈ 22–27 May, never touched until final scoring).
# * Hyper-parameters / feature sets are chosen by **expanding-window forward-chaining CV** (5 folds, 90-min gap between train and validation block = one orbit, so no overlapping lag windows leak).
# * Preprocessing (scaler, thresholds, mean sunlit power of the reference model) is fitted inside each training fold.

# %%
n = len(X1); n_dev = int(n * 0.8); GAP = 90
dev_idx = np.arange(n_dev); test_idx = np.arange(n_dev + GAP, n)
tscv = TimeSeriesSplit(n_splits=5, gap=GAP)
folds = [(dev_idx[a], dev_idx[b]) for a, b in tscv.split(dev_idx)]
print('dev rows', len(dev_idx), '| test rows', len(test_idx), '| test period', X1.index[test_idx[0]], '→', X1.index[test_idx[-1]])
for i, (a, b) in enumerate(folds): print(f' fold {i}: train {len(a):6d} rows ({X1.index[a[0]]:%d %b}–{X1.index[a[-1]]:%d %b %H:%M}) → val {len(b)} rows ({X1.index[b[0]]:%d %b %H:%M}–{X1.index[b[-1]]:%d %b %H:%M})')
tstate = (y1 > 0).astype(int)
edge = ((tstate != tstate.shift(1)) | (tstate != tstate.shift(-1))).fillna(False).values

def metrics(y_true, y_pred, mask_sun=None, mask_edge=None):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    sun = (y_true > 0) if mask_sun is None else mask_sun
    if mask_edge is not None: sun = sun & ~mask_edge      # 'sunlit' RMSE = sunlit INTERIOR (transition minutes reported separately)
    out = {'RMSE': math.sqrt(mean_squared_error(y_true, y_pred)), 'MAE': mean_absolute_error(y_true, y_pred), 'R2': r2_score(y_true, y_pred),
           'RMSE_sunlit': math.sqrt(mean_squared_error(y_true[sun], y_pred[sun])) if sun.any() else np.nan}
    if mask_edge is not None:
        e = mask_edge
        out['RMSE_edge'] = math.sqrt(mean_squared_error(y_true[e], y_pred[e])) if e.any() else np.nan
        out['RMSE_interior'] = math.sqrt(mean_squared_error(y_true[~e], y_pred[~e]))
    return out

# %% [markdown]
# ### 3.6 Comparing feature-set decisions (HistGradientBoosting, fixed settings, forward-chaining CV)
# Question: *which information groups actually help?* Sets are nested so that every added group can be judged on its marginal value. We report RMSE over all minutes and over sunlit minutes only (the part where non-orbital information could matter).

# %%
def cv_score(model, cols, X=X1, y=y1, folds=folds, return_oof=False):
    oof = pd.Series(np.nan, index=X.index); rows = []
    for a, b in folds:
        m = clone(model).fit(X.iloc[a][cols], y.iloc[a])
        p = m.predict(X.iloc[b][cols]); oof.iloc[b] = p
        rows.append(metrics(y.iloc[b], p, mask_edge=edge[b]))
    r = pd.DataFrame(rows)
    return (r, oof) if return_oof else r

HGB0 = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=50, l2_regularization=1.0, random_state=SEED)
sets = {'A: ORB only': G['ORB'], 'B: A + PWR': G['ORB'] + G['PWR'], 'C: B + VI': G['ORB'] + G['PWR'] + G['VI'],
        'D: C + SW now': G['ORB'] + G['PWR'] + G['VI'] + G['SW0'], 'E: D + SW lags (all)': sum(G.values(), []),
        'F: ORB + SW (no power history)': G['ORB'] + G['SW0'] + G['SWLAG'],
        'G: ORB + non-redundant SW only': G['ORB'] + keep}
fs_rows = {}; fs_time = {}
for name, cols in sets.items():
    t0 = time.perf_counter(); r = cv_score(HGB0, cols); fs_time[name] = time.perf_counter() - t0
    fs_rows[name] = r
fs = pd.DataFrame({k: {'n_features': len(sets[k]), 'CV RMSE': v.RMSE.mean(), 'CV RMSE ± sd': f'{v.RMSE.mean():.4f} ± {v.RMSE.std():.4f}', 'RMSE sunlit': v.RMSE_sunlit.mean(), 'RMSE edge(±1 min of transition)': v.RMSE_edge.mean(), 'RMSE interior': v.RMSE_interior.mean(), 'CV time (s)': fs_time[k]} for k, v in fs_rows.items()}).T
display(fs[['n_features', 'CV RMSE ± sd', 'RMSE sunlit', 'RMSE edge(±1 min of transition)', 'RMSE interior', 'CV time (s)']])
RES['feature_sets'] = {k: {'n': int(v['n_features']), 'rmse': float(v['CV RMSE']), 'rmse_sun': float(v['RMSE sunlit']), 'time_s': float(v['CV time (s)'])} for k, v in fs.iterrows()}

# %% [markdown]
# **Reading the feature-set comparison.** The orbit group alone gives the lowest CV error; every additional group (power history, V/I, space weather now, space-weather lags) leaves the error unchanged or slightly *higher* (differences are within ≈ 1 fold-sd, so "no gain" rather than "significant harm"). Pruning the 53 SW features to the 40 non-redundant ones changes nothing. **Decision: the parsimonious ORB feature set is the operational choice;** the full set is kept only as a stress test for the advanced models (they are *given* every chance to find value in space weather and fail to).
#
# ### 3.7 Feature-selection methods on the part where it matters (sunlit minutes)
# Eclipse timing is solved by ORB features, so selection is stress-tested on the **sunlit-only regression** (does *anything* help predict the next sunlit power value beyond its mean?). Four strategies are compared in accuracy and cost: Mutual-information filter, Lasso (embedded), permutation importance of a boosted model, and greedy forward selection (wrapper, Ridge).

# %%
cand = [c for c in X1.columns if not c.startswith('o_')]        # all non-orbital candidates
sun_mask = (y1 > 0).values
dsun = dev_idx[sun_mask[dev_idx]]
folds_sun = [(np.intersect1d(a, dsun), np.intersect1d(b, dsun)) for a, b in folds]
def ridge_cv_rmse(cols, alpha=10.0):
    out = []
    for a, b in folds_sun:
        if len(cols) == 0:
            p = np.full(len(b), y1.iloc[a].mean())
        else:
            m = make_pipeline(StandardScaler(), Ridge(alpha=alpha)).fit(X1.iloc[a][cols], y1.iloc[a]); p = m.predict(X1.iloc[b][cols])
        out.append(math.sqrt(mean_squared_error(y1.iloc[b], p)))
    return float(np.mean(out))
rmse_mean_only = ridge_cv_rmse([]); rmse_all = ridge_cv_rmse(cand)
sel = {}
t0 = time.perf_counter(); sub = np.random.RandomState(SEED).choice(dsun, 6000, replace=False)
mi = pd.Series(mutual_info_regression(X1.iloc[sub][cand], y1.iloc[sub], random_state=SEED), index=cand).sort_values(ascending=False)
sel['MI filter (top 10)'] = (list(mi.index[:10]), time.perf_counter() - t0)
t0 = time.perf_counter(); Xs = StandardScaler().fit_transform(X1.iloc[dsun][cand])
las = LassoCV(cv=TimeSeriesSplit(4), random_state=SEED, alphas=30).fit(Xs, y1.iloc[dsun])
sel['Lasso (non-zero coef)'] = ([c for c, w in zip(cand, las.coef_) if abs(w) > 1e-8], time.perf_counter() - t0)
t0 = time.perf_counter(); a, b = folds_sun[-1]
hg = HistGradientBoostingRegressor(max_iter=100, learning_rate=0.05, max_leaf_nodes=8, random_state=SEED).fit(X1.iloc[a][cand], y1.iloc[a])
from sklearn.inspection import permutation_importance
pi = permutation_importance(hg, X1.iloc[b][cand], y1.iloc[b], n_repeats=3, random_state=SEED, scoring='neg_root_mean_squared_error')
pim = pd.Series(pi.importances_mean, index=cand).sort_values(ascending=False)
sel['Permutation importance (>0)'] = ([c for c in pim.index if pim[c] > 0][:10], time.perf_counter() - t0)
t0 = time.perf_counter(); chosen = []; best = rmse_mean_only
for step in range(5):
    scores = {c: ridge_cv_rmse(chosen + [c]) for c in cand if c not in chosen}
    c_best = min(scores, key=scores.get)
    if scores[c_best] < best - 1e-4: chosen.append(c_best); best = scores[c_best]
    else: break
sel['Greedy forward (Ridge)'] = (chosen, time.perf_counter() - t0)
rows = [{'method': 'no features (train mean)', 'n selected': 0, 'time (s)': 0.0, 'sunlit CV RMSE (W)': rmse_mean_only}, {'method': f'all {len(cand)} non-orbital features', 'n selected': len(cand), 'time (s)': 0.0, 'sunlit CV RMSE (W)': rmse_all}]
for k, (cols, tm) in sel.items(): rows.append({'method': k, 'n selected': len(cols), 'time (s)': tm, 'sunlit CV RMSE (W)': ridge_cv_rmse(cols)})
selt = pd.DataFrame(rows); display(selt.round(4))
print('Top-5 by MI:', list(mi.index[:5]), '| MI of best feature:', round(mi.iloc[0], 4), '(≈0 ⇒ no dependence)')
RES['selection'] = selt.round(5).to_dict('records')

# %% [markdown]
# **Reading the selection results.** On sunlit minutes no strategy beats the trivial "train mean" predictor by more than the fold-to-fold noise; the greedy wrapper stops immediately because no candidate lowers the CV error; MI values are ≈ 0; Lasso shrinks essentially everything. Using *all* non-orbital features is slightly *worse* than using none (over-fitting). So the relevant information is: **orbit phase / eclipse state (ORB)**; power history, V/I and all space-weather features have *no usable predictive value* for the sunlit signal. Cost-wise the filters (MI, Lasso) are cheap, the permutation test is moderate and the wrapper is by far the most expensive – and returns nothing.
#
# ### 3.8 Time & space complexity
# *n* = samples, *p* = features, *w* = window, *T* = trees/iterations, *B* = histogram bins, *k* = CV folds.
#
# | Step | Time | Space | Comment |
# |---|---|---|---|
# | Cleaning / as-of join | O(n log n) (sorted merge ≈ O(n)) | O(n) | one pass |
# | Run-length / phase features | O(n) | O(n) | cumulative max / searchsorted O(n log n) |
# | Rolling mean / sd | O(n) each (running sums; pandas) | O(n) | independent of *w* |
# | Lag features | O(n·ℓ) for ℓ lags | O(n·ℓ) | shifts, no recomputation |
# | Redundancy clustering | O(p²·n) corr + O(p³) linkage | O(p²) | p ≈ 60 → negligible |
# | MI filter (kNN) | O(p·n log n) | O(n) | subsampled to 6 000 rows |
# | Lasso (coord. descent) | O(k·n·p·iters) | O(n·p) | |
# | Permutation importance | O(p·R·T_pred) | O(n·p) | |
# | Greedy forward (wrapper) | O(s·p·k·C_fit) = O(s·p²) fits | O(n·p) | most expensive |
# | HistGradientBoosting | O(T·n·p) (+ O(T·p·B)) | O(n·p + T·L) | |
# | Random forest | O(T·n·log n·√p) | O(T·n) | |
# | MLP (adam) | O(epochs·n·Σ layer sizes) | O(params + batch) | |
#
# Empirical check – feature-engineering runtime and peak memory vs. *n* (expected: linear):

# %%
rows = []
for rep in (1, 2, 4, 8):                                  # replicate the series to reach larger n (timing only)
    sub_df = pd.concat([df] * rep).reset_index(drop=True)
    tracemalloc.start(); t0 = time.perf_counter(); _ = make_features(sub_df, 1); dtm = time.perf_counter() - t0; peak = tracemalloc.get_traced_memory()[1] / 1e6; tracemalloc.stop()
    rows.append({'n rows': len(sub_df), 'feature build time (s)': dtm, 'peak memory (MB)': peak})
cx = pd.DataFrame(rows); display(cx.round(3))
sl = np.polyfit(np.log(cx['n rows']), np.log(cx['feature build time (s)']), 1)[0]
print(f'log-log slope of time vs n = {sl:.2f} (≤1 ⇒ at most linear; <1 reflects fixed pandas overhead)')
RES['complexity'] = {'slope': float(sl), 'rows': cx.round(4).to_dict('records')}
fig, ax = plt.subplots(1, 3, figsize=(15, 3.6))
nm = list(fs.index); ax[0].barh(nm, fs['CV RMSE'].astype(float), color=C['p1']); ax[0].set(title='Feature sets: CV RMSE (all minutes)', xlabel='W'); ax[0].invert_yaxis()
ax[0].set_xlim(fs['CV RMSE'].astype(float).min() * .9, fs['CV RMSE'].astype(float).max() * 1.05)
ax[1].barh(selt.method, selt['sunlit CV RMSE (W)'], color=C['p2']); ax[1].set(title='Selection methods: sunlit-only CV RMSE', xlabel='W'); ax[1].invert_yaxis()
ax[1].set_xlim(selt['sunlit CV RMSE (W)'].min() * .98, selt['sunlit CV RMSE (W)'].max() * 1.01)
ax[2].loglog(cx['n rows'], cx['feature build time (s)'], 'o-', c=C['tot'], label='time (s)'); ax[2].loglog(cx['n rows'], cx['feature build time (s)'].iloc[0] * cx['n rows'] / cx['n rows'].iloc[0], 'k--', label='O(n) reference')
ax[2].set(title='Feature-engineering scaling', xlabel='rows'); ax[2].legend(frameon=False)
savefig('fig05_features_selection_complexity')

# %% [markdown]
# ## 4. Algorithm & model development
# ### 4.1 Candidate models and why
# | Model | Role | Why suitable for *this* data | Alternatives considered → why not |
# |---|---|---|---|
# | **Persistence** y(t)=y(t−h) | naïve floor | zero cost; wrong at every eclipse transition | – |
# | **Orbit-phase rule (REFERENCE)** | physics baseline | eclipse schedule is rigid (90 min / 45 min); predicts `mean sunlit power` while phase < 45 min, else 0 | – |
# | **Ridge (linear ARX)** | linear sanity check | tests whether a linear combination of power history + space weather adds value | OLS/ARIMAX: same linear family, Ridge handles collinearity |
# | **HistGradientBoosting** (advanced 1) | non-linear tabular learner | learns the *probability* of transition from phase/drift/prev-length features and can use any SW interaction; fast on 36 k × 76; handles heterogeneous scales natively | XGBoost/LightGBM: same family, no accuracy reason to add dependency |
# | **Random Forest** (advanced 2) | bagged trees | variance-reducing, robust to noise-dominated targets, different inductive bias from boosting | ExtraTrees: near-identical |
# | **MLP** (advanced 3) | neural, smooth function approximator | tests whether a smooth non-linear map on scaled features helps; needs the log/standard scaling from §3 | LSTM/Transformer: data are ≈ white noise inside sunlight (ACF≈0) and the orbit clock is already an explicit feature, so sequence models add parameters (and training cost) without a temporal structure to exploit; SARIMA with period 90 on 1-min data: state-space size ≈ 90+ → very slow, cannot take exogenous nonlinear features; Prophet/Kalman: no gain over the explicit phase model |
#
# **Limitations / operational notes** – trees cannot extrapolate beyond the training range (a drift feature outside the training values saturates), MLP needs scaling and has stochastic training, RF memory grows with trees×leaves; all predict in < 1 ms per sample so on-board/ground deployment is not constrained.
#
# ### 4.2 Hyper-parameter tuning (forward-chaining CV, 5 folds, gap 90 min)

# %%
ALL = list(X1.columns)
class PhaseRule:
    """Reference: sunlit iff expected phase < nominal sunlit length; power = training mean of sunlit target."""
    def __init__(self, sun_len=SUN_LEN): self.sun_len = sun_len
    def fit(self, X, y):
        self.mu_ = float(y[y > 0].mean()); return self
    def predict(self, X): return np.where(X['o_phase_t'].values < self.sun_len, self.mu_, 0.0)
    def get_params(self, deep=False): return {'sun_len': self.sun_len}
    def set_params(self, **p): self.__dict__.update(p); return self
class Persistence:
    def fit(self, X, y): return self
    def predict(self, X): return X['w_tot0'].values
    def get_params(self, deep=False): return {}
    def set_params(self, **p): return self

def mk_hgb(it, leaf, msl=100): return HistGradientBoostingRegressor(max_iter=it, learning_rate=0.05, max_leaf_nodes=leaf, min_samples_leaf=msl, l2_regularization=1.0, random_state=SEED)
def mk_rf(msl): return RandomForestRegressor(n_estimators=120, min_samples_leaf=msl, max_features=0.33, max_samples=0.6, n_jobs=2, random_state=SEED)
from sklearn.preprocessing import FunctionTransformer
def clip4(a): return np.clip(a, -4, 4)          # winsorise scaled inputs at ±4σ: stops extrapolation blow-ups in unseen storm regimes
def mk_mlp(h): return make_pipeline(StandardScaler(), FunctionTransformer(clip4), MLPRegressor(hidden_layer_sizes=h, alpha=1e-3, batch_size=256, learning_rate_init=1e-3, max_iter=40, tol=1e-5, n_iter_no_change=50, random_state=SEED))
def mk_ridge(a): return make_pipeline(StandardScaler(), Ridge(alpha=a))
grids = {
    'HGB': {f'iter{i}-leaf{l}': (lambda i=i, l=l: mk_hgb(i, l)) for i in (100, 300) for l in (7, 15)},
    'RF': {f'minleaf{m}': (lambda m=m: mk_rf(m)) for m in (10, 50)},
    'MLP': {f'hidden{h}': (lambda h=h: mk_mlp(h)) for h in ((32,), (64, 32))},
    'Ridge': {f'alpha{a}': (lambda a=a: mk_ridge(a)) for a in (1.0, 100.0)}}
tune = []; best_cfg = {}
for fam, g in grids.items():
    for cfg, mk in g.items():
        t0 = time.perf_counter(); r = cv_score(mk(), ALL); tune.append({'model': fam, 'config': cfg, 'CV RMSE': r.RMSE.mean(), 'CV RMSE sd': r.RMSE.std(), 'sunlit RMSE': r.RMSE_sunlit.mean(), 'time (s)': time.perf_counter() - t0})
tune = pd.DataFrame(tune); display(tune.round(4))
for fam in grids:
    best_cfg[fam] = tune[tune.model == fam].sort_values('CV RMSE').iloc[0].config
print('Selected:', best_cfg)
RES['tuning'] = tune.round(5).to_dict('records'); RES['best_cfg'] = best_cfg

# %% [markdown]
# ### 4.3 Out-of-fold predictions, final fit on the development set, hold-out test

# %%
ESTIMATORS = {'Persistence': lambda: Persistence(), 'Reference (orbit-phase rule)': lambda: PhaseRule(),
              'Ridge (linear ARX)': grids['Ridge'][best_cfg['Ridge']], 'Random Forest': grids['RF'][best_cfg['RF']],
              'HistGradientBoosting': grids['HGB'][best_cfg['HGB']], 'MLP': grids['MLP'][best_cfg['MLP']],
              'HGB without space weather': grids['HGB'][best_cfg['HGB']], 'MLP (orbit features only)': grids['MLP'][best_cfg['MLP']],
              'HGB (orbit features only)': grids['HGB'][best_cfg['HGB']]}
NO_SW = G['ORB'] + G['PWR'] + G['VI']
USE = {k: ALL for k in ESTIMATORS}; USE['HGB without space weather'] = NO_SW; USE['MLP (orbit features only)'] = G['ORB']; USE['HGB (orbit features only)'] = G['ORB']
oof = {}; cvres = {}; test_pred = {}; ops = {}
Xdev, ydev, Xte, yte = X1.iloc[dev_idx], y1.iloc[dev_idx], X1.iloc[test_idx], y1.iloc[test_idx]
edge_te = edge[test_idx]
for name, mk in ESTIMATORS.items():
    cols = USE[name]
    r, o = cv_score(mk(), cols, return_oof=True); oof[name] = o; cvres[name] = r
    t0 = time.perf_counter(); m = mk().fit(Xdev[cols], ydev); tf = time.perf_counter() - t0
    t0 = time.perf_counter(); p = m.predict(Xte[cols]); tp = time.perf_counter() - t0
    test_pred[name] = pd.Series(p, index=Xte.index); ops[name] = {'fit (s)': tf, 'predict µs/sample': tp / len(Xte) * 1e6}
    if name == 'HistGradientBoosting': hgb_final = m
    if name == 'Random Forest': rf_final = m
tab = []
for name in ESTIMATORS:
    mt = metrics(yte, test_pred[name], mask_edge=edge_te); cv = cvres[name]
    tab.append({'model': name, 'CV RMSE': cv.RMSE.mean(), 'TEST RMSE': mt['RMSE'], 'TEST MAE': mt['MAE'], 'TEST R²': mt['R2'], 'TEST RMSE sunlit': mt['RMSE_sunlit'],
                'RMSE edge': mt['RMSE_edge'], 'RMSE interior': mt['RMSE_interior'], **ops[name]})
perf = pd.DataFrame(tab).set_index('model'); display(perf.round(4))
RES['perf_test'] = perf.round(5).reset_index().to_dict('records')
noise_floor = RES['sunlit']['sd']
print(f'Sensor-noise floor inside sunlight (sd of sunlit power) = {noise_floor:.3f} W → best achievable sunlit RMSE ≈ {noise_floor:.3f} W')

# %%
# Horizon sensitivity (reference vs best advanced) – h = 1, 15, 45
hz = []
for h in (1, 15, 45):
    Xh, yh = prepare(df, h); Xh, yh = Xh.iloc[1340:], yh.iloc[1340:]
    nh = len(Xh); ndh = int(nh * .8); tr, te = np.arange(ndh), np.arange(ndh + GAP, nh)
    for name, mk in [('Persistence', lambda: Persistence()), ('Reference (orbit-phase rule)', lambda: PhaseRule()), ('HistGradientBoosting', ESTIMATORS['HistGradientBoosting'])]:
        m = mk().fit(Xh.iloc[tr][list(Xh.columns)] if name != 'Persistence' else Xh.iloc[tr], yh.iloc[tr]); p = m.predict(Xh.iloc[te][list(Xh.columns)])
        hz.append({'h (min)': h, 'model': name, 'TEST RMSE': math.sqrt(mean_squared_error(yh.iloc[te], p)), 'sunlit RMSE': math.sqrt(mean_squared_error(yh.iloc[te][yh.iloc[te] > 0], p[(yh.iloc[te] > 0).values]))})
hz = pd.DataFrame(hz); display(hz.pivot(index='model', columns='h (min)', values='TEST RMSE').round(3)); RES['horizon'] = hz.round(5).to_dict('records')

# %% [markdown]
# ## 5. Model evaluation & performance analysis
# **Metric meaning for power-system monitoring.** RMSE (W) penalises large mistakes – a wrongly predicted eclipse entry/exit is a ≈ 4.4 W error and dominates RMSE. MAE (W) is the typical absolute error. R² is the share of power variance explained (dominated by the sunlight/eclipse swing). *Sunlit RMSE* (transition minutes excluded) tests how well the generated level is predicted once the state is known – the floor is the panel/sensor noise (≈ 0.32 W). *Edge RMSE* isolates the minutes adjacent to transitions. Finally we convert to an engineering quantity: **energy-per-orbit error (Wh)**, relevant for battery state-of-charge budgeting.

# %%
def orbit_energy_error(y_true, y_pred, index):
    orb = ((index - df.index[0]).total_seconds() // (60 * P_ORB)).astype(int)
    e = pd.DataFrame({'t': y_true.values, 'p': np.asarray(y_pred), 'o': orb}).groupby('o').agg(t=('t', 'sum'), p=('p', 'sum'))
    e = e[(e.index > e.index.min()) & (e.index < e.index.max())] / 60.0            # W·min → Wh
    return (e.p - e.t)
en = {k: orbit_energy_error(yte, test_pred[k], yte.index) for k in ESTIMATORS}
en_tab = pd.DataFrame({k: {'mean orbit energy (Wh)': float(((yte.groupby(((yte.index - df.index[0]).total_seconds() // 5400).astype(int)).sum() / 60).iloc[1:-1]).mean()), 'MAE (Wh/orbit)': v.abs().mean(), 'bias (Wh/orbit)': v.mean()} for k, v in en.items()}).T
display(en_tab.round(4)); RES['energy'] = en_tab.round(5).reset_index().to_dict('records')

fig, ax = plt.subplots(1, 3, figsize=(16, 4))
order = list(ESTIMATORS)[:6]
x = np.arange(len(order)); wd = .27
ax[0].bar(x - wd, perf.loc[order, 'TEST RMSE'], wd, label='all minutes', color=C['p1']); ax[0].bar(x, perf.loc[order, 'RMSE edge'], wd, label='transition minutes', color=C['bad']); ax[0].bar(x + wd, perf.loc[order, 'TEST RMSE sunlit'], wd, label='sunlit minutes', color=C['tot'])
ax[0].set_xticks(x); ax[0].set_xticklabels([o.replace(' (', '\n(') for o in order], fontsize=7); ax[0].set(title='Hold-out test RMSE by model', ylabel='W'); ax[0].legend(frameon=False, fontsize=8)
t_win = slice(pd.Timestamp('2024-05-26 06:00', tz='UTC'), pd.Timestamp('2024-05-26 09:00', tz='UTC'))
ax[1].plot(yte.loc[t_win].index, yte.loc[t_win], c='k', lw=1, label='observed')
ax[1].plot(yte.loc[t_win].index, test_pred['Reference (orbit-phase rule)'].loc[t_win], c=C['ref'], lw=1.2, label='reference')
ax[1].plot(yte.loc[t_win].index, test_pred['HistGradientBoosting'].loc[t_win], c=C['p2'], lw=1.2, ls='--', label='HGB')
ax[1].set(title='Test window: observed vs predicted (h = 1 min)', ylabel='W'); ax[1].legend(frameon=False, fontsize=8); ax[1].tick_params(axis='x', rotation=30)
ph = Xte['o_phase_t']; bins = [0, 1, 2, 5, 40, 43, 44, 45, 46, 48, 60, 90]
grp = pd.cut(ph, bins, right=False)
err = pd.DataFrame({'ref': (yte - test_pred['Reference (orbit-phase rule)']) ** 2, 'hgb': (yte - test_pred['HistGradientBoosting']) ** 2, 'g': grp}).groupby('g', observed=True).mean() ** .5
err.plot(ax=ax[2], marker='o', color=[C['ref'], C['p2']]); ax[2].set(title='RMSE by expected orbital phase (min since sunrise)', ylabel='W', xlabel=''); ax[2].tick_params(axis='x', rotation=70, labelsize=7)
savefig('fig06_model_comparison')

# %%
# Diagnostics: residuals, calibration, conditions
fig, ax = plt.subplots(1, 3, figsize=(16, 3.8))
sunT = ((yte > 0).values) & ~edge_te
for k, col in [('Reference (orbit-phase rule)', C['ref']), ('HistGradientBoosting', C['p2']), ('MLP', C['p1'])]:
    r_ = (yte - test_pred[k])[sunT]; ax[0].hist(r_, bins=60, alpha=.45, color=col, label=f'{k.split(" (")[0]} (sd {r_.std():.3f})', density=True)
ax[0].set(title='Sunlit residuals (test): ≈ sensor noise', xlabel='observed − predicted (W)'); ax[0].legend(frameon=False, fontsize=7)
ax[1].scatter(test_pred['HistGradientBoosting'], yte, s=3, alpha=.3, c=C['p2']); ax[1].plot([0, 5.7], [0, 5.7], 'k--', lw=1)
ax[1].set(title='HGB: observed vs predicted (test)', xlabel='predicted (W)', ylabel='observed (W)')
sm.qqplot((yte - test_pred['HistGradientBoosting'])[sunT].values, line='s', ax=ax[2], markersize=2); ax[2].set_title('Sunlit residual Q–Q (HGB)')
savefig('fig07_residual_diagnostics')
rs = (yte - test_pred['HistGradientBoosting'])[sunT]
print(f'Sunlit residual: sd {rs.std():.3f} W (noise floor {noise_floor:.3f}), Shapiro p {stats.shapiro(rs.sample(min(5000,len(rs)), random_state=1))[1]:.3f}, ACF(1) {rs.autocorr(1):.3f}')

# Performance under different operating / environmental conditions (out-of-fold predictions cover 6–23 May incl. the G5 storm)
cond_frame = df.loc[X1.index, ['SYMH', 'AE', 'sws', 'P10']]
def cond_label(sy):  # SYM-H classes (Dst-like)
    return pd.cut(sy, [-1e9, -100, -30, 1e9], labels=['intense storm (<-100 nT)', 'disturbed (-100…-30)', 'quiet (>-30 nT)'])
rows = []
valid = oof['HistGradientBoosting'].notna()
tgt_time = X1.index + pd.Timedelta(minutes=1)
for lab, mask in {'quiet (SYM-H>-30)': cond_frame.SYMH > -30, 'disturbed (-100…-30)': (cond_frame.SYMH <= -30) & (cond_frame.SYMH > -100), 'intense storm (<-100)': cond_frame.SYMH <= -100,
                  'substorm AE≥1000': cond_frame.AE >= 1000, 'proton event P10≥10': cond_frame.P10 >= 10, 'fast wind ≥600 km/s': cond_frame.sws >= 600}.items():
    m = (mask & valid & (y1 > 0)).values & ~edge
    if m.sum() < 50: continue
    for k in ['Reference (orbit-phase rule)', 'HistGradientBoosting', 'MLP']:
        e = (y1[m] - oof[k][m])
        rows.append({'condition': lab, 'model': k.split(' (')[0], 'n sunlit min': int(m.sum()), 'RMSE sunlit (W)': math.sqrt((e ** 2).mean()), 'bias (W)': e.mean()})
cond = pd.DataFrame(rows); display(cond.pivot(index='condition', columns='model', values=['RMSE sunlit (W)', 'bias (W)']).round(4)); RES['conditions_model'] = cond.round(5).to_dict('records')
fig, ax = plt.subplots(figsize=(8, 3.6))
pv = cond.pivot(index='condition', columns='model', values='RMSE sunlit (W)'); pv.plot.bar(ax=ax, color=[C['p2'], C['p1'], C['ref']]); ax.axhline(noise_floor, c='k', ls='--', lw=1, label='noise floor')
ax.set(title='Sunlit RMSE under different space-weather conditions (out-of-fold)', ylabel='W', ylim=(0, .5)); ax.legend(frameon=False, fontsize=8); ax.tick_params(axis='x', rotation=20)
savefig('fig08_error_by_condition')

# %% [markdown]
# **Engineering view (orbit energy).** All models integrate the power over an orbit to within ≈ 0.04–0.10 Wh of a ≈ 3.3 Wh orbit budget (≈ 1.5 %), because early/late transition errors largely cancel inside an orbit – persistence even has the smallest orbit-energy MAE. The advanced models' advantage is therefore in *minute-level* state tracking (anomaly detection, transition timing), not in orbit energy budgeting; for a pure energy budget the reference rule is already adequate.
#
# **Where do the models fail?** (a) *Transition minutes* (see `RMSE edge` in the table): all models mis-time the ±1-min jitter of sunrise/sunset, producing 4–5 W errors for 1–2 minutes per transition; (b) *sunlit interior*: error equals the sensor noise – nothing to learn. Performance is indistinguishable between quiet, disturbed and storm conditions, which is the first hint of the §7 result.

# %% [markdown]
# ## 6. Statistical validation & significance
# ### 6.1 Hypotheses
# Loss = squared error of the one-step forecast on the hold-out test set (≈ 79 orbits).
# * **H1** – *H0:* the reference (orbit-phase rule) and the advanced model have equal expected squared error; *H1:* they differ (two-sided; improvement direction reported).
# * **H2** – *H0:* the advanced models (HGB, RF, MLP) are equally accurate pairwise; *H1:* not.
# * **H3** – *H0:* adding space-weather features does not change HGB accuracy; *H1:* it does.
# * **H4 (omnibus)** – Friedman test over orbit-level MSE of the five main models.
#
# ### 6.2 Methodology and why
# * Forecast errors are **serially dependent** (they cluster at transitions), so an ordinary paired t-test on minutes would overstate significance. We use (i) the **Diebold–Mariano test** with Newey–West HAC variance (10 lags), (ii) a **paired Wilcoxon signed-rank test on orbit-level MSE** (one orbit = one quasi-independent block; no normality assumption), and (iii) a **block bootstrap over orbits** (4 000 resamples) for confidence intervals on ΔRMSE. *p*-values are **Holm-corrected** over the comparison family.
# * **Practical significance** is judged separately: an improvement matters only if the ΔRMSE 95 % CI excludes 0 **and** the relative RMSE reduction is ≥ 5 % (stated engineering assumption: below this, the forecast change is invisible next to the ±0.32 W sensor noise and battery margins).

# %%
blk = ((yte.index - df.index[0]).total_seconds() // (60 * P_ORB)).astype(int).values
ublk = np.unique(blk)
SE = {k: ((yte - v) ** 2).values for k, v in test_pred.items()}
blk_sum = {k: np.array([v[blk == b].sum() for b in ublk]) for k, v in SE.items()}; blk_n = np.array([(blk == b).sum() for b in ublk])
rng = np.random.RandomState(SEED); B = 4000
boot_idx = rng.randint(0, len(ublk), size=(B, len(ublk)))
def rmse_boot(k): return np.sqrt(blk_sum[k][boot_idx].sum(1) / blk_n[boot_idx].sum(1))
def dm(dloss, lag=10):
    r = sm.OLS(dloss, np.ones(len(dloss))).fit(cov_type='HAC', cov_kwds={'maxlags': lag}); return float(r.params[0]), float(r.pvalues[0])
pairs = [('Reference (orbit-phase rule)', 'HistGradientBoosting'), ('Reference (orbit-phase rule)', 'Random Forest'), ('Reference (orbit-phase rule)', 'MLP'),
         ('Reference (orbit-phase rule)', 'Ridge (linear ARX)'), ('Persistence', 'Reference (orbit-phase rule)'),
         ('HistGradientBoosting', 'Random Forest'), ('HistGradientBoosting', 'MLP'), ('Random Forest', 'MLP'), ('MLP', 'MLP (orbit features only)'),
         ('HistGradientBoosting', 'HGB (orbit features only)'), ('HGB without space weather', 'HistGradientBoosting')]
rows = []
for a, b in pairs:
    d = SE[a] - SE[b]; dm_stat, dm_p = dm(d)
    ob = blk_sum[a] / blk_n - blk_sum[b] / blk_n
    try: w_p = stats.wilcoxon(ob).pvalue
    except ValueError: w_p = 1.0
    dr = rmse_boot(a) - rmse_boot(b); lo, hi = np.percentile(dr, [2.5, 97.5])
    rm_a, rm_b = math.sqrt(SE[a].mean()), math.sqrt(SE[b].mean())
    rows.append({'A (first)': a, 'B (second)': b, 'RMSE A': rm_a, 'RMSE B': rm_b, 'ΔRMSE = A−B (W)': rm_a - rm_b, '95% CI low': lo, '95% CI high': hi, 'rel. improvement of B (%)': 100 * (rm_a - rm_b) / rm_a, 'DM p': dm_p, 'Wilcoxon p (orbit MSE)': w_p})
st = pd.DataFrame(rows)
def holm(p):
    p = np.asarray(p); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for rank, i in enumerate(o): run = max(run, (m - rank) * p[i]); adj[i] = min(1, run)
    return adj
st['DM p (Holm)'] = holm(st['DM p']); st['Wilcoxon p (Holm)'] = holm(st['Wilcoxon p (orbit MSE)'])
st['statistically sig. (α=.05)'] = (st['DM p (Holm)'] < .05) & (st['Wilcoxon p (Holm)'] < .05)
st['practically sig. (CI excl. 0 & ≥5 %)'] = ((st['95% CI low'] > 0) | (st['95% CI high'] < 0)) & (st['rel. improvement of B (%)'].abs() >= 5)
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 30)
display(st.round(4)); RES['stats_pairs'] = st.round(6).to_dict('records')
fr = stats.friedmanchisquare(*[blk_sum[k] / blk_n for k in ['Reference (orbit-phase rule)', 'Ridge (linear ARX)', 'Random Forest', 'HistGradientBoosting', 'MLP']])
print(f'Friedman omnibus over 5 models ({len(ublk)} orbits): χ² = {fr.statistic:.1f}, p = {fr.pvalue:.2e}'); RES['friedman'] = {'chi2': float(fr.statistic), 'p': float(fr.pvalue)}
ci = {k: np.percentile(rmse_boot(k), [2.5, 97.5]) for k in ['Persistence', 'Reference (orbit-phase rule)', 'Ridge (linear ARX)', 'Random Forest', 'HistGradientBoosting', 'MLP']}
RES['rmse_ci'] = {k: [float(v[0]), float(v[1])] for k, v in ci.items()}
# sensitivity: pooled out-of-fold predictions (CV period incl. storm)
vm = oof['HistGradientBoosting'].notna().values
sens = []
for a, b in pairs[:3] + pairs[5:8] + pairs[-1:]:
    ea = ((y1[vm] - oof[a][vm]) ** 2).values; eb = ((y1[vm] - oof[b][vm]) ** 2).values; m_, p_ = dm(ea - eb); sens.append({'A': a, 'B': b, 'mean ΔMSE': m_, 'DM p (OOF period)': p_})
display(pd.DataFrame(sens).round(5))

fig, ax = plt.subplots(1, 2, figsize=(14, 3.8))
mods = ['Persistence', 'Reference (orbit-phase rule)', 'Ridge (linear ARX)', 'MLP', 'Random Forest', 'HistGradientBoosting']
pt_ = [math.sqrt(SE[k].mean()) for k in mods]; er = np.array([[pt_[i] - ci[k][0], ci[k][1] - pt_[i]] for i, k in enumerate(mods)]).T
ax[0].barh([m.replace(' (', '\n(') for m in mods], pt_, xerr=er, color=C['p1'], capsize=3); ax[0].set(title='Test RMSE with 95 % block-bootstrap CI', xlabel='W')
y_ = np.arange(len(st)); ax[1].errorbar(st['ΔRMSE = A−B (W)'], y_, xerr=[st['ΔRMSE = A−B (W)'] - st['95% CI low'], st['95% CI high'] - st['ΔRMSE = A−B (W)']], fmt='o', c=C['p2'], capsize=3)
ax[1].axvline(0, c='k', lw=1); ax[1].set_yticks(y_); ax[1].set_yticklabels([f'{a.split(" (")[0][:14]} → {b.split(" (")[0][:14]}' for a, b in zip(st['A (first)'], st['B (second)'])], fontsize=7); ax[1].invert_yaxis()
ax[1].set(title='ΔRMSE (A − B): >0 ⇒ B better', xlabel='W')
savefig('fig09_statistical_comparison')

# %% [markdown]
# **Interpretation.** (i) Every learned model that sees the orbit clock beats persistence, and HGB/RF beat the physical rule by a statistically *and* practically meaningful margin – but **where does the gain come from?** The sunlit-interior RMSE is already at the noise floor for the reference; the gain is almost entirely at **transition minutes** (they use the previous-orbit length/drift to anticipate the ±1-min jitter). (ii) HGB vs RF are statistically indistinguishable on the test window (Holm p ≈ 0.7; the pooled out-of-fold period favours HGB by only ≈ 1 % of MSE) → prefer HGB for its ≈ 15× lower training cost. (iii) The MLP fed *all* features is significantly worse than HGB: it extrapolates badly in storm regimes unseen in training (fig. 8: sunlit RMSE ≈ 1 W in storms). When it receives only the orbit features its test RMSE matches HGB – the degradation comes from the noisy space-weather inputs, not from the model class. (iv) **H3:** removing all space-weather inputs leaves HGB's error unchanged (ΔRMSE ≈ 0, CI ±0.005 W, p ≈ 0.99) – consistent with §3.7 and §7. *Assumptions & limits:* one 5-day test window (≈ 79 orbits) → wide-ish CIs; blocks treated as independent; DM asymptotics fine for n=7 100; thresholds (5 %) are an engineering assumption.
#
# ## 7. Bonus – does space weather change solar-array output?
# May 2024 contains: the G5 storm (SYM-H min −497 nT on 11 May), a strong substorm (AE up to 3 540 nT), and a proton event reaching ≥ S2 level (P10 up to ≈ 390 pfu). We test eight angles, each with the **sunlit** data only (eclipse power is 0 by definition).
# 1. Does power differ between environmental regimes? 2. Do the two panels respond alike? 3. Do V, I and P agree? 4. Are there delayed / cumulative relationships? 5. Is it statistically **and** practically meaningful?
#
# **Regimes** (using the causal as-of SW value): *quiet reference* = SYM-H > −30 nT, AE < 500 nT, P10 < 10 pfu, wind < 600 km/s; *disturbed* −100 < SYM-H ≤ −30; *intense storm* SYM-H ≤ −100; *substorm* AE ≥ 1000; *proton event* P10 ≥ 10 (NOAA S1); *fast wind* ≥ 600 km/s. Practical-equivalence margin δ = ±1 % of the reference mean (TOST).

# %%
S = df[df.sunlit == 1].dropna(subset=['SYMH']).copy()
S['logP10'] = np.log10(S.P10.clip(lower=1e-3))
met = {'Total_Solar_Power_W': 'Total P', 'Panel1_Power_W': 'Panel1 P', 'Panel2_Power_W': 'Panel2 P', 'Panel1_Voltage_V': 'Panel1 V', 'Panel1_Current_A': 'Panel1 I', 'Panel2_Voltage_V': 'Panel2 V', 'Panel2_Current_A': 'Panel2 I'}
ref_mask = (S.SYMH > -30) & (S.AE < 500) & (S.P10 < 10) & (S.sws < 600)
regimes = {'disturbed (−100<SYM-H≤−30)': (S.SYMH <= -30) & (S.SYMH > -100), 'intense storm (SYM-H≤−100)': S.SYMH <= -100, 'substorm (AE≥1000)': S.AE >= 1000,
           'proton event (P10≥10)': S.P10 >= 10, 'fast wind (≥600 km/s)': S.sws >= 600}
rows = []
for rn, rm in regimes.items():
    for c, cn in met.items():
        g, r0 = S.loc[rm, c], S.loc[ref_mask, c]
        diff = g.mean() - r0.mean(); se = math.sqrt(g.var() / len(g) + r0.var() / len(r0))
        dfw = se ** 4 / ((g.var() / len(g)) ** 2 / (len(g) - 1) + (r0.var() / len(r0)) ** 2 / (len(r0) - 1)); tcrit = stats.t.ppf(.975, dfw)
        delta = 0.01 * r0.mean(); p_lo = 1 - stats.t.cdf((diff + delta) / se, dfw); p_hi = stats.t.cdf((diff - delta) / se, dfw)
        rows.append({'regime': rn, 'metric': cn, 'n regime (min)': len(g), 'n ref (min)': len(r0), 'Δ mean': diff, 'Δ %': 100 * diff / r0.mean(), 'CI95 low %': 100 * (diff - tcrit * se) / r0.mean(), 'CI95 high %': 100 * (diff + tcrit * se) / r0.mean(),
                     'Cohen d': diff / math.sqrt((g.var() + r0.var()) / 2), 'p (Mann-Whitney)': stats.mannwhitneyu(g, r0).pvalue, 'TOST p': max(p_lo, p_hi)})
rg = pd.DataFrame(rows); rg['p Holm (35 tests)'] = holm(rg['p (Mann-Whitney)']); rg['significant (Holm α=.05)'] = rg['p Holm (35 tests)'] < .05; rg['equivalent within ±1 % (TOST p<.05)'] = rg['TOST p'] < .05
display(rg[rg.metric.isin(['Total P', 'Panel1 P', 'Panel2 P'])].round(4)); display(rg[~rg.metric.isin(['Total P', 'Panel1 P', 'Panel2 P'])][['regime', 'metric', 'Δ %', 'CI95 low %', 'CI95 high %', 'p (Mann-Whitney)', 'p Holm (35 tests)']].round(4))
RES['regimes'] = rg.round(6).to_dict('records')
print(f"Uncorrected p<0.05 in {int((rg['p (Mann-Whitney)']<.05).sum())}/35 tests (expected by chance ≈1.75); after Holm: {int(rg['significant (Holm α=.05)'].sum())}/35. Equivalent within ±1 %: {int(rg['equivalent within ±1 % (TOST p<.05)'].sum())}/35")
sd_ = S.Total_Solar_Power_W.std(); n_storm = int(regimes['intense storm (SYM-H≤−100)'].sum()); n_ref = int(ref_mask.sum())
mde = (1.96 + 0.84) * sd_ * math.sqrt(1 / n_storm + 1 / n_ref); RES['mde'] = {'W': float(mde), 'pct': float(100 * mde / S.Total_Solar_Power_W.mean()), 'n_storm_min': n_storm, 'n_ref_min': n_ref}
print(f'Minimum detectable effect (80 % power, α=.05) intense-storm vs quiet: {mde:.3f} W = {100*mde/S.Total_Solar_Power_W.mean():.2f} % of mean sunlit power (n_storm={n_storm} min, n_ref={n_ref} min)')

fig, ax = plt.subplots(1, 2, figsize=(15, 4.2))
sub = rg[rg.metric.isin(['Total P', 'Panel1 P', 'Panel2 P'])].reset_index(drop=True)
colm = {'Total P': C['tot'], 'Panel1 P': C['p1'], 'Panel2 P': C['p2']}
for i, rw in sub.iterrows():
    yy = list(regimes).index(rw.regime) * 4 + ['Total P', 'Panel1 P', 'Panel2 P'].index(rw.metric)
    ax[0].errorbar(rw['Δ %'], yy, xerr=[[rw['Δ %'] - rw['CI95 low %']], [rw['CI95 high %'] - rw['Δ %']]], fmt='o', c=colm[rw.metric], capsize=2, label=rw.metric if i < 3 else None)
ax[0].axvspan(-1, 1, color='k', alpha=.08, label='±1 % practical-equivalence band'); ax[0].axvline(0, c='k', lw=.8)
ax[0].set_yticks([list(regimes).index(r) * 4 + 1 for r in regimes]); ax[0].set_yticklabels(list(regimes), fontsize=8); ax[0].invert_yaxis()
ax[0].set(title='Sunlit-power change vs quiet reference (95 % CI)', xlabel='Δ % of reference mean'); ax[0].legend(frameon=False, fontsize=7, loc='lower right')
vs = [(S.loc[ref_mask, 'Total_Solar_Power_W'], 'quiet'), (S.loc[regimes['disturbed (−100<SYM-H≤−30)'], 'Total_Solar_Power_W'], 'disturbed'), (S.loc[regimes['intense storm (SYM-H≤−100)'], 'Total_Solar_Power_W'], 'intense storm'), (S.loc[regimes['proton event (P10≥10)'], 'Total_Solar_Power_W'], 'proton event')]
ax[1].violinplot([v for v, _ in vs], showmeans=True); ax[1].set_xticks(range(1, 5)); ax[1].set_xticklabels([f'{l}\n(n={len(v)})' for v, l in vs]); ax[1].set(title='Sunlit total power distribution by regime', ylabel='W')
savefig('fig10_regime_comparison')

# %%
# Orbit-level analysis (effective independent unit = one orbit) and delayed relationships
S['orb'] = ((S.index - df.index[0]).total_seconds() // (60 * P_ORB)).astype(int)
A = df.dropna(subset=['SYMH']).copy(); A['orb'] = ((A.index - df.index[0]).total_seconds() // (60 * P_ORB)).astype(int); A['logP10'] = np.log10(A.P10.clip(lower=1e-3)); A['logAE'] = np.log10(A.AE)
og = S.groupby('orb').agg(n=('sunlit', 'size'), tot=('Total_Solar_Power_W', 'mean'), p1=('Panel1_Power_W', 'mean'), p2=('Panel2_Power_W', 'mean'),
                          v1=('Panel1_Voltage_V', 'mean'), i1=('Panel1_Current_A', 'mean'), v2=('Panel2_Voltage_V', 'mean'), i2=('Panel2_Current_A', 'mean'))
od = A.groupby('orb').agg(SYMH_min=('SYMH', 'min'), AE_max=('AE', 'max'), logP10_max=('logP10', 'max'), sws_mean=('sws', 'mean'), Bz_min=('Bz', 'min'))
O = og[og.n >= 40].join(od, how='inner'); drv = ['SYMH_min', 'AE_max', 'logP10_max', 'sws_mean', 'Bz_min']
print('orbits analysed:', len(O))
LMAX = 24
from scipy.stats import rankdata
def lag_matrix(O, resp):
    n_eff = len(O) - LMAX; cols = {}
    for d in drv:
        for L in range(LMAX + 1):
            v = O[d].shift(L).values[LMAX:]; cols[(d, L)] = rankdata(v)
    Z = np.column_stack(list(cols.values())); Z = (Z - Z.mean(0)) / Z.std(0)
    z = rankdata(O[resp].values[LMAX:]); z = (z - z.mean()) / z.std()
    return Z, z, n_eff, list(cols.keys())
perm = {}; lagres = {}
for resp in ['tot', 'p1', 'p2']:
    Z, z, n_eff, keys = lag_matrix(O, resp); obs = Z.T @ z / n_eff
    rs_ = np.random.RandomState(SEED); null = np.array([np.abs(Z.T @ rs_.permutation(z) / n_eff).max() for _ in range(2000)])
    kmax = keys[int(np.abs(obs).argmax())]; xx_ = O[kmax[0]].shift(kmax[1]); yy_ = O[resp]; ok_ = xx_.notna()
    eff = float(100 * np.polyfit(xx_[ok_], yy_[ok_], 1)[0] * xx_[ok_].std() / yy_.mean())
    perm[resp] = {'max_abs_rho': float(np.abs(obs).max()), 'signed_rho': float(obs[int(np.abs(obs).argmax())]), 'argmax': kmax, 'perm_p': float((null >= np.abs(obs).max()).mean()), 'perm_p_bonf3': float(min(1, 3 * (null >= np.abs(obs).max()).mean())), 'effect_pct_per_SD': eff, 'null95': float(np.percentile(null, 95)), 'n_eff': n_eff}
    lagres[resp] = pd.Series(obs, index=pd.MultiIndex.from_tuples(keys))
print(pd.DataFrame(perm).T)
RES['lag_perm'] = {k: {kk: (str(vv) if kk == 'argmax' else vv) for kk, vv in v.items()} for k, v in perm.items()}

# 5-minute resolution cross-correlation to 24 h (sunlit 5-min mean power vs SW lagged)
s5t = s5['Total_Solar_Power_W']; swn = sw.copy(); swn['logAE'] = np.log10(swn.AE); swn['logP10'] = np.log10(swn.P10.clip(lower=1e-3))
ccf = {}
for d in ['SYMH', 'logAE', 'sws', 'logP10', 'Bz']:
    vals = []
    for L in range(0, 289, 3):
        j = pd.concat([s5t, swn[d].shift(L, freq='5min')], axis=1).dropna(); vals.append(stats.spearmanr(j.iloc[:, 0], j.iloc[:, 1])[0])
    ccf[d] = vals
ccf = pd.DataFrame(ccf, index=np.arange(0, 289, 3) * 5 / 60); N5 = len(s5t); band5 = 1.96 / math.sqrt(N5)
exc = (ccf.abs() > band5).sum().sum(); print(f'5-min CCF: N={N5}, 95% band ±{band5:.3f}; |ρ| max {ccf.abs().max().max():.3f}; {exc}/{ccf.size} lags outside band (≈{0.05*ccf.size:.0f} expected by chance)')
RES['ccf5'] = {'N': N5, 'band': float(band5), 'max_abs': float(ccf.abs().max().max()), 'n_outside': int(exc), 'n_total': int(ccf.size)}
# storm window only
w0, w1 = pd.Timestamp('2024-05-10 15:00', tz='UTC'), pd.Timestamp('2024-05-13 00:00', tz='UTC')
st_ccf = {}
for d in ['SYMH', 'logAE', 'sws', 'logP10', 'Bz']:
    vals = []
    for L in range(0, 37):
        j = pd.concat([s5t.loc[w0:w1], swn[d].shift(L, freq='5min')], axis=1).dropna(); vals.append(stats.spearmanr(j.iloc[:, 0], j.iloc[:, 1])[0])
    st_ccf[d] = vals
st_ccf = pd.DataFrame(st_ccf, index=np.arange(37) * 5 / 60); Nst = len(s5t.loc[w0:w1]); bst = 1.96 / math.sqrt(Nst)
print(f'Storm window 10–13 May: N={Nst}, band ±{bst:.3f}, max |ρ| {st_ccf.abs().max().max():.3f}, outside band {(st_ccf.abs() > bst).sum().sum()}/{st_ccf.size}')
RES['ccf_storm'] = {'N': Nst, 'band': float(bst), 'max_abs': float(st_ccf.abs().max().max()), 'n_outside': int((st_ccf.abs() > bst).sum().sum()), 'n_total': int(st_ccf.size)}

# Granger causality (orbit level), Bonferroni over 9 tests
gr = []
for resp in ['tot', 'p1', 'p2']:
    for d in ['SYMH_min', 'AE_max', 'logP10_max']:
        try:
            g_ = grangercausalitytests(O[[resp, d]].dropna().values, maxlag=6); pm = min(g_[l][0]['ssr_ftest'][1] for l in g_)
        except Exception as e: print('granger failed:', e); pm = np.nan
        gr.append({'response': resp, 'driver': d, 'min p over lags 1–6': pm, 'Bonferroni p': min(1, pm * 54)})
gr = pd.DataFrame(gr); display(gr.round(4)); RES['granger'] = gr.round(5).to_dict('records')

# trend / cumulative effect, panel responses, V-I-P consistency
Ot = O.copy(); Ot['t_day'] = (O.index * P_ORB) / 1440.0
Ot['cumflu'] = np.log10(df.P10.clip(lower=0).groupby(((df.index - df.index[0]).total_seconds() // (60 * P_ORB)).astype(int)).sum().cumsum().reindex(Ot.index).clip(lower=1))
tr = {}
for resp in ['tot', 'p1', 'p2']:
    m_ = sm.OLS(Ot[resp], sm.add_constant(Ot['t_day'])).fit(); c_ = m_.conf_int().loc['t_day']; mu = Ot[resp].mean()
    mf = sm.OLS(Ot[resp], sm.add_constant(Ot['cumflu'])).fit(); cf_ = mf.conf_int().loc['cumflu']
    tr[resp] = {'slope %/day': 100 * m_.params['t_day'] / mu, 'CI low %/day': 100 * c_[0] / mu, 'CI high %/day': 100 * c_[1] / mu, 'p': m_.pvalues['t_day'],
                'slope %/decade of cum. fluence': 100 * mf.params['cumflu'] / mu, 'CI low (fl)': 100 * cf_[0] / mu, 'CI high (fl)': 100 * cf_[1] / mu, 'p (fluence)': mf.pvalues['cumflu']}
tr = pd.DataFrame(tr).T; display(tr.round(4)); RES['trend'] = tr.round(6).reset_index().to_dict('records')
print(f"Worst-case degradation consistent with the data (Total, 95 % CI lower bound): {tr.loc['tot','CI low %/day']*27:.2f} % over the 27-day month")

cons = []
for c, nm in [('tot', 'Total P'), ('p1', 'Panel1 P'), ('v1', 'Panel1 V'), ('i1', 'Panel1 I'), ('p2', 'Panel2 P'), ('v2', 'Panel2 V'), ('i2', 'Panel2 I')]:
    r_, p_ = stats.spearmanr(O[c], O['SYMH_min']); z = np.arctanh(r_); se_ = 1 / math.sqrt(len(O) - 3)
    cons.append({'quantity': nm, 'Spearman ρ vs orbit-min SYM-H': r_, 'CI low': math.tanh(z - 1.96 * se_), 'CI high': math.tanh(z + 1.96 * se_), 'p': p_})
cons = pd.DataFrame(cons); display(cons.round(4)); RES['vip'] = cons.round(5).to_dict('records')
# panel similarity: residual correlation and slope difference
res1, res2 = O.p1 - O.p1.mean(), O.p2 - O.p2.mean()
rr, rp = stats.pearsonr(res1, res2); print(f'Panel1–Panel2 orbit-mean residual correlation: ρ={rr:.3f} (p={rp:.3f}) → shared (environmental) driver would show ρ>0')
rm_ = S[['Panel1_Power_W', 'Panel2_Power_W']].corr().iloc[0, 1]; print(f'minute-level correlation of the panels (sunlit): {rm_:.3f}')
bs = []
rs_ = np.random.RandomState(SEED)
for _ in range(2000):
    ii = rs_.randint(0, len(O), len(O)); o_ = O.iloc[ii]
    bs.append(100 * (np.polyfit(o_.SYMH_min / 100, o_.p1, 1)[0] / O.p1.mean() - np.polyfit(o_.SYMH_min / 100, o_.p2, 1)[0] / O.p2.mean()))
sl1 = 100 * np.polyfit(O.SYMH_min / 100, O.p1, 1)[0] / O.p1.mean(); sl2 = 100 * np.polyfit(O.SYMH_min / 100, O.p2, 1)[0] / O.p2.mean()
print(f'Response slope per −100 nT SYM-H: Panel1 {sl1:+.3f} %, Panel2 {sl2:+.3f} %; difference 95% CI [{np.percentile(bs,2.5):+.3f}, {np.percentile(bs,97.5):+.3f}] %')
RES['panels'] = {'resid_corr': float(rr), 'resid_p': float(rp), 'slope_p1_pct_per100nT': float(sl1), 'slope_p2_pct_per100nT': float(sl2), 'diff_ci': [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], 'minute_corr': float(rm_)}

# orbit-level regimes
orb_rows = []
O['regime'] = np.select([O.SYMH_min <= -100, O.SYMH_min <= -30], ['intense storm orbit', 'disturbed orbit'], 'quiet orbit')
for c, nm in [('tot', 'Total P'), ('p1', 'Panel1 P'), ('p2', 'Panel2 P')]:
    q_ = O.loc[O.regime == 'quiet orbit', c]
    for rgm in ['disturbed orbit', 'intense storm orbit']:
        g_ = O.loc[O.regime == rgm, c]; t_ = stats.ttest_ind(g_, q_, equal_var=False)
        orb_rows.append({'quantity': nm, 'regime': rgm, 'n orbits': len(g_), 'n quiet': len(q_), 'Δ %': 100 * (g_.mean() - q_.mean()) / q_.mean(), 'Welch p': t_.pvalue, 'MWU p': stats.mannwhitneyu(g_, q_).pvalue})
orb_t = pd.DataFrame(orb_rows); display(orb_t.round(4)); RES['orbit_regimes'] = orb_t.round(6).to_dict('records')

# %%
fig, ax = plt.subplots(2, 2, figsize=(15, 8))
a0 = ax[0, 0]; a0.plot(O.index * P_ORB / 1440, O.p1, c=C['p1'], lw=.8, label='Panel 1'); a0.plot(O.index * P_ORB / 1440, O.p2, c=C['p2'], lw=.8, label='Panel 2'); a0.set(title='Orbit-mean sunlit power vs SYM-H', xlabel='day of May', ylabel='W (orbit mean)'); a0.legend(frameon=False, loc='upper left')
a0b = a0.twinx(); a0b.fill_between(O.index * P_ORB / 1440, O.SYMH_min, 0, color=C['bad'], alpha=.25); a0b.set_ylabel('orbit-min SYM-H (nT)', color=C['bad']); a0b.grid(False)
a1 = ax[0, 1]; a1.scatter(O.SYMH_min, O.tot, s=10, c=np.where(O.SYMH_min <= -100, C['bad'], C['grey']), alpha=.7); k_ = np.polyfit(O.SYMH_min, O.tot, 1); xx = np.linspace(O.SYMH_min.min(), O.SYMH_min.max(), 10); a1.plot(xx, np.polyval(k_, xx), 'k--')
a1.set(title=f'Orbit-mean total sunlit power vs orbit-min SYM-H (ρ={cons.iloc[0,1]:+.3f})', xlabel='nT', ylabel='W')
a2 = ax[1, 0]
for d, col in zip(['SYMH', 'logAE', 'sws', 'logP10', 'Bz'], [C['bad'], C['p1'], C['p2'], C['tot'], C['ref']]): a2.plot(ccf.index, ccf[d], lw=1, c=col, label=d)
a2.axhspan(-band5, band5, color='k', alpha=.1, label='95 % white-noise band'); a2.set(title='Cross-correlation: sunlit power vs SW lagged 0–24 h (5-min means)', xlabel='SW lag (h)', ylabel='Spearman ρ', ylim=(-.12, .12)); a2.legend(frameon=False, fontsize=7, ncol=3)
a3 = ax[1, 1]
for d, col in zip(drv, [C['bad'], C['p1'], C['p2'], C['tot'], C['ref']]): a3.plot(range(LMAX + 1), lagres['tot'][d].values, 'o-', ms=3, lw=.8, c=col, label=d)
a3.axhspan(-perm['tot']['null95'], perm['tot']['null95'], color='k', alpha=.1, label='95 % band of max|ρ| (permutation)'); a3.set(title='Orbit-level lag correlations (lag in orbits ≈ 1.5 h each)', xlabel='SW lag (orbits)', ylabel='Spearman ρ', ylim=(-.25, .25)); a3.legend(frameon=False, fontsize=7, ncol=3)
savefig('fig11_space_weather_relationship')

# %% [markdown]
# ### 7.1 Evidence-based conclusion (bonus)
# The cell below assembles the conclusion directly from the computed numbers, so it always matches the results above.

# %%
from IPython.display import Markdown
tot_r = rg[(rg.metric == 'Total P')].set_index('regime')
worst = tot_r['Δ %'].abs().idxmax()
txt = f"""**Conclusion – no practically meaningful relationship between space weather and solar-array power in this dataset; statistical evidence is essentially null (one marginal, non-replicated orbit-level lag association, discussed below).**

* **Regime comparison (§7, fig. 10).** Largest absolute change of sunlit *total* power vs. the quiet reference across five regimes: **{tot_r.loc[worst,'Δ %']:+.2f} %** ({worst}; 95 % CI [{tot_r.loc[worst,'CI95 low %']:+.2f}, {tot_r.loc[worst,'CI95 high %']:+.2f}] %). During the intense G5 storm the change is {tot_r.loc['intense storm (SYM-H≤−100)','Δ %']:+.2f} % (CI [{tot_r.loc['intense storm (SYM-H≤−100)','CI95 low %']:+.2f}, {tot_r.loc['intense storm (SYM-H≤−100)','CI95 high %']:+.2f}] %). {int(rg['significant (Holm α=.05)'].sum())}/35 tests survive Holm correction; {int(rg['equivalent within ±1 % (TOST p<.05)'].sum())}/35 are statistically *equivalent* to no change within ±1 %.
* **Sensitivity.** Minimum detectable effect (80 % power) storm-vs-quiet: {RES['mde']['W']:.3f} W = {RES['mde']['pct']:.2f} % of mean sunlit power – far below any engineering margin, so a real degradation of even ≈ {RES['mde']['pct']:.1f} % would have been seen.
* **Panels.** Orbit-mean residual correlation between panels ρ = {RES['panels']['resid_corr']:+.3f} (a common environmental driver would make it positive); response slopes per −100 nT SYM-H: {RES['panels']['slope_p1_pct_per100nT']:+.2f} % (P1) vs {RES['panels']['slope_p2_pct_per100nT']:+.2f} % (P2); difference CI [{RES['panels']['diff_ci'][0]:+.2f}, {RES['panels']['diff_ci'][1]:+.2f}] % → same (null) behaviour.
* **V, I, P consistency.** Spearman ρ with orbit-min SYM-H spans [{cons['Spearman ρ vs orbit-min SYM-H'].min():+.3f}, {cons['Spearman ρ vs orbit-min SYM-H'].max():+.3f}]; {int(((cons['CI low']<=0)&(cons['CI high']>=0)).sum())}/7 CIs cover 0. The (insignificant) sign is *negative*, i.e. slightly higher V/P in stronger storms – the opposite of degradation. Uncorrected p<.05 occurred in {int((rg['p (Mann-Whitney)']<.05).sum())}/35 regime tests (all tiny voltage shifts ≤ {rg.loc[rg['p (Mann-Whitney)']<.05,'Δ %'].abs().max():.2f} %), 0 after Holm.
* **Delays / cumulative effects.** 5-min CCF to 24 h: max |ρ| = {RES['ccf5']['max_abs']:.3f}, {RES['ccf5']['n_outside']}/{RES['ccf5']['n_total']} lags outside the white-noise band (≈ {0.05*RES['ccf5']['n_total']:.0f} expected by chance). Orbit-level max-statistic permutation test over 5 drivers × 25 lags: p = {perm['tot']['perm_p']:.3f} (total; Bonferroni over 3 responses {perm['tot']['perm_p_bonf3']:.2f}), {perm['p1']['perm_p']:.2f} (P1), {perm['p2']['perm_p']:.3f} (P2). The marginal total-power hit ({perm['tot']['argmax'][0]}, lag {perm['tot']['argmax'][1]} orbits ≈ {perm['tot']['argmax'][1]*1.5:.0f} h, ρ = {perm['tot']['signed_rho']:+.2f}) has a **positive** sign (more power, not less), equals only {perm['tot']['effect_pct_per_SD']:+.2f} % of mean power per 1 SD of the driver, is absent for Panel 1, appears at a different driver/lag for Panel 2 and is not seen in the 5-min analysis → treated as a probable chance finding (125 correlated tests were scanned per response), not as evidence of an effect. Granger tests: {int((gr['Bonferroni p']<.05).sum())}/9 significant after Bonferroni. No linear trend in the month: {tr.loc['tot','slope %/day']:+.4f} %/day (CI [{tr.loc['tot','CI low %/day']:+.4f}, {tr.loc['tot','CI high %/day']:+.4f}]).
* **Caveats.** One satellite, one month, sunlit power ≈ stationary Gaussian noise (CV 7 %); cumulative radiation damage over months/years, or panel degradation at other orbits/altitudes, cannot be excluded by this dataset. The data therefore support "no detectable effect", not "no possible effect".
"""
display(Markdown(txt)); print(txt)


# %% [markdown]
# ## 8. Technical decision log, limitations & overall conclusions
# | # | Decision | Alternatives considered | Reason for choice | Limitation / risk |
# |---|---|---|---|---|
# | 1 | Drop raw `v_in/c_in` (mV, mA) | keep as features | exact ×1000 copies of V, A; zero information, 100 % collinear | none |
# | 2 | Mask only **exact** sentinels (−1e5, −999.9, −1000) | mask all values < −999 | AL legitimately reaches −3 337 nT; a threshold rule would delete real storm data | a new, unseen sentinel value would slip through |
# | 3 | Drop `E_8`, `E4_0` | impute | 100 % sentinel → nothing to impute | – |
# | 4 | Time-stamp the OMNI-type block **positionally**, GOES block by its own `time` | trust the sheet's `time` for all columns | row-wise reading shifts 7 667 rows by 15 min; positional grid reproduces documented event times (SSC 17:05, SYM-H min 02:15) | external event times are used as validation, the sheet itself carries no proof |
# | 5 | Drop 868 un-timestamped trailing rows | extrapolate timestamps | no telemetry exists after 27 May 23:55 → unusable for the task | lose the SW tail (not needed) |
# | 6 | Interpolate gaps ≤ 15 min (time) | forward-fill, leave NaN, long interpolation | holes are 3 samples; short interpolation cannot invent storms | not valid for long gaps (none remain) |
# | 7 | Drop `pden`, `ptemp` | impute 292 sentinel rows | ρ = 0.95 / 0.90 with `swd`, `swt`, which are complete | tiny instrument differences lost |
# | 8 | Causal as-of join with 5-min availability delay | nearest / linear interpolation of SW to 1-min | interpolation or "nearest" would use future SW values (leakage) | up to 5 min staler SW |
# | 9 | No smoothing / clipping of telemetry | median filter, 3σ clipping | tails are Gaussian, no invalid points; smoothing would remove the noise the models must be judged against | – |
# | 10 | log10 of fluxes, density, temperature, AE; then StandardScaler (train-fold only); clip ±4σ for MLP | min-max, robust scaler, none | skew 3–19 → ≈ 0–1; clipping stops extrapolation blow-ups | clipping can hide genuine extremes |
# | 11 | Causal orbit-phase from the *observed* last sunrise (+ previous period/length/drift) | clock-based phase from a fixed 90-min period | clock phase drifts ±1 min across the month; observed-event phase re-synchronises every orbit | needs one orbit of history after a data gap |
# | 12 | Lagged power/V/I only (never same-minute) | same-minute V, I | P = V·I and Total = P1+P2 are exact identities ⇒ target leakage | – |
# | 13 | Forward-chaining CV (5 folds, 90-min gap) + final 20 % hold-out | random K-fold, single split | respects time order; gap prevents overlapping windows; random folds would leak | only ≈ 80 test orbits |
# | 14 | Reference = orbit-phase rule | persistence only | a physically meaningful, non-trivial baseline; persistence reported as floor | – |
# | 15 | HGB + RF + MLP (+Ridge) | LSTM/Transformer, SARIMA, Prophet, XGBoost/LightGBM | sunlit signal is white noise (ACF≈0); orbit clock is explicit; SARIMA(period 90) is slow and cannot use nonlinear exogenous features; GBM libraries add dependency, no accuracy rationale | deep sequence models not tested |
# | 16 | Select **HGB on orbit (ORB) features** as operational model | RF (same accuracy), MLP, HGB with all 76 features | statistically ≈ RF, ≈ 15× cheaper to train; ORB-only has the lowest CV error and is immune to the storm-regime extrapolation that breaks the MLP on all features | trees cannot extrapolate beyond the training range of drift/phase features |
# | 17 | Significance: DM-HAC + orbit-level Wilcoxon + block bootstrap + Holm | paired t-test on minutes | errors are serially dependent; orbit blocks are the quasi-independent unit | 80 test orbits; 5 % practical threshold is an assumption |
# | 18 | Bonus: TOST equivalence (±1 %), MDE, permutation max-statistic over lags | report p-values only | "not significant" ≠ "no effect"; equivalence tests and power make the negative result defensible; scanning 125 lags needs a family-wise correction | one satellite, one month |
#
# ### Overall conclusions
# 1. **Data:** telemetry is clean and internally exact; the space-weather sheet needed substantial repair (sentinels, empty channels, orphan rows and a **15-min timestamp offset** in the OMNI block). Both sources overlap for 27 days.
# 2. **What is predictable:** the 90-min eclipse/sunlight schedule. Inside sunlight the total power is stationary Gaussian noise around 4.43 W (CV 7 %); no autocorrelation, no trend, no useful predictor in the 66 non-orbital features.
# 3. **Models:** boosted trees (HGB) and RF cut hold-out RMSE by ≈ 28 % versus the physical reference and ≈ 47 % versus persistence (statistically and practically significant); gains come from anticipating ±1-min transition jitter, while sunlit-interior error sits at the sensor-noise floor. HGB on the orbit features is preferred (accuracy ≈ RF, cheaper, parsimonious, robust). For orbit-level *energy* budgeting the simple reference rule is already within ≈ 1.5 %.
# 4. **Space weather:** no practically meaningful effect of geomagnetic storms, substorms, proton events or fast wind on panel power, voltage or current for either panel (changes ≲ 0.2 %, all within ±1 % equivalence margin, MDE ≈ 0.6 %). One marginal orbit-level lag association is judged a chance finding. A scientifically justified **negative result** – with the caveat that month-scale data cannot exclude slow cumulative radiation ageing.
# 5. **Next steps:** longer baselines (months), eclipse-geometry inputs (beta angle, ephemeris) to attack the transition error, and per-cell temperature to explain the 7 % sunlit variability.

# %%
def _clean(o):
    if isinstance(o, dict): return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [_clean(v) for v in o]
    if isinstance(o, (np.floating, np.integer)): return o.item()
    if isinstance(o, (pd.Timestamp,)): return str(o)
    return o
with open('results.json', 'w') as f: json.dump(_clean(RES), f, indent=1, default=str)
print('results.json written; figures:', sorted(p.name for p in FIG.glob('*.png')))
