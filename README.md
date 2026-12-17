# SPY Volatility Screen and Cost-Sensitivity Tool (JiuwenSwarm Skill)

> **On the offline demo, tripling trading costs turns a simulated gain of 1,779 USD into a
> loss of 2,289 USD.** The demo runs on built-in synthetic sample data, so you can see
> this result on your own machine in a few minutes. Ask: *"Using the sample data, what
> happens if trading costs triple?"*

## Quick start (if you have never used a Skill)

### What can it do for me?
It checks a list of SPY options to see which are priced as if the market will move much
more, or much less, than SPY has recently moved. It then works out whether that gap would
survive the cost of trading, and replays the trades to show how the result changes when
costs go up.

- **You provide** a question in the chat. For the demo you need no files: sample data is
  included.
- **You get back** a short answer in the chat, plus a written note
  (`analytical_note.md`) and a spreadsheet (`arb_report.xlsx`) with every number.
- **One limitation:** it is a learning tool, not a trading signal. In the demo none of the
  22 flagged contracts is statistically significant, and the replay holds each option's
  implied volatility fixed, which flatters or penalises the result depending on the day
  the prices were taken.

### How do I get started?
1. **Get the app.** The Skill runs in **JiuwenSwarm**, openJiuwen's agent app (free,
   Apache-2.0). Download it from https://openjiuwen.com/en/jiuwenswarm (Windows 10/11,
   macOS on Apple Silicon) or install it with Python 3.11-3.14:
   `pip install workswarm`, `jiuwenswarm-init`, `jiuwenswarm-start`, then open
   http://localhost:5173. JiuwenSwarm needs a chat model. Add one under
   **More → Configuration**. The model provider may charge for use, but the Skill itself
   is free (MIT) and needs no API keys.
2. **Get the Skill.** Download the `spy-vol-screen` folder from its openJiuwen Agentic Hub
   listing, or get the source at https://github.com/hans45867/spy-vol-screen (green
   **Code** button, then **Download ZIP**, then unzip). Rename the folder to
   `spy-vol-screen` if it has a suffix.
3. **Install it.** In JiuwenSwarm, click **Skills** in the left sidebar, then
   **Import local skill** (top right), and enter the full path of the `spy-vol-screen`
   folder, for example `C:\Users\<you>\Downloads\spy-vol-screen`. Alternatively, copy the
   folder into `~/.jiuwenswarm/agent/workspace/skills/` (on Windows
   `C:\Users\<you>\.jiuwenswarm\agent\workspace\skills\`).
4. **Enable it.** Under **Skills → My Skills**, switch on **spy-vol-screen**. If it does
   not appear, restart JiuwenSwarm.
5. **Python packages.** The Skill runs Python 3.10 or later on the computer where
   JiuwenSwarm runs, with the packages in `requirements.txt`. On the first run the agent
   checks for them and asks before it installs anything. To install them yourself, run
   `python -m pip install -r requirements.txt` in the folder.

### What do I type?
Open a new chat in JiuwenSwarm, paste this into the message box at the bottom and press
Enter:

```text
Using the sample data, what happens if trading costs triple?
```

No files to attach: the sample data are in the Skill's `examples/synthetic/data` folder.
The demo works offline and takes about 20 seconds after the packages are installed.

### Did it work?
An answer like this one means everything is set up correctly. The agent's wording will
vary, but the numbers should match:

> **Synthetic sample data. These prices are invented, so the results say nothing about
> real markets.**
>
> We checked 25 contracts. 22 had a volatility gap larger than their estimated trading
> cost, and all 22 were replayed as delta-hedged trades from July to December 2024.
>
> | scenario | trading costs (USD) | net result (USD) |
> |---|---|---|
> | official costs | 2,007.01 | **+1,779.41** |
> | costs tripled | 6,021.03 | **-2,289.13** |
>
> Tripling costs adds about 4,000 USD of cost and turns the gain into a loss, so the
> result depends heavily on trading costs. None of the 25 contracts was significant after
> the Benjamini-Hochberg correction at 5% (smallest q-value 0.43).
>
> Independent checks: 12 passed, 0 failed, 0 skipped. The full note and spreadsheet are in
> `runs/example_synthetic/` inside the Skill folder (`analytical_note.md`,
> `arb_report.xlsx`).

The same run from a terminal (`python scripts/volarb_cli.py run --config
config/example_synthetic.yaml` in the Skill folder) prints:

```text
SYNTHETIC SAMPLE DATA: invented prices, not real market results.
run example_synthetic: We checked 25 contracts; 22 had a vol gap larger than their estimated trading cost, and 22 became tickets for the scenario replay.
Significant after Benjamini-Hochberg at 0.05: 0 of 25 (smallest q 0.43).
Scenario net USD: official 1,779.41 | frictionless 3,813.68 | 3x costs -2,289.13 | weekly hedge -10,007.52
Independent checks: 12 passed, 0 failed, 0 skipped
outputs: <skill folder>/runs/example_synthetic
```

If the numbers differ, or a check fails or is skipped, the setup is not right. Compare with
[`examples/synthetic/expected/key_numbers.json`](examples/synthetic/expected/key_numbers.json)
and see [Troubleshooting](#troubleshooting).

### What do the results mean? The first flagged contract, in plain English
The note explains the top-ranked contract (ticket T001) for you. On the synthetic data:

- **Why it made the list.** `SPY250620P00460000` is a put option with a strike of 460 USD,
  15% below the 539.92 USD spot, expiring 20 June 2025. Its price implies that SPY will
  swing about 23.2% a year. The benchmark built from SPY's recent moves says 14.0%. That
  gap of 9.2 percentage points is the largest among the 25 contracts (z = 2.38). Trading
  it in and out would cost about 34.80 USD, or 1.34 points, so 7.84 points of the gap
  remain after costs. That makes it the top candidate to *sell* volatility.
- **What we can conclude.** Very little. Taken alone, its p-value is 0.017. But 25
  contracts were tested at once, and after correcting for that (Benjamini-Hochberg) its
  q-value is 0.43, far above the 5% threshold. We cannot tell the gap apart from the
  ordinary spread expected among 25 contracts. It is also a low-strike put, and these
  normally trade at a higher implied volatility than a flat benchmark (the "skew"). So the
  gap is expected and is not a sign of mispricing. Its 949.92 USD profit in the replay
  mostly reflects the fixed-volatility assumption.

### Troubleshooting
- **`No module named ...`**: install the packages (step 5 above).
- **"We checked N contracts and none covered the estimated costs"**: the scan finished
  and found no trade worth its costs. This is a valid result, not an error. The scenario
  checks R5-R8 are then listed as *skipped*, because there is nothing to replay.
- **`ERROR (RequiredDataError) ... not found`**: an input file is missing. The message
  names it. Point `--data-dir` at the folder that holds it, or re-fetch.
- **`volarb check` says "verification incomplete"** (exit code 2): a run file is missing,
  so some checks could not run. They are listed as `SKIPPED` with the reason. Re-run
  `volarb run` with the same `--out` to regenerate them.
- **`... was frozen for a different config`**: you changed the config but reused an output
  folder. Pass a new `--out`.

## About the tool

`volarb` screens listed SPY options for implied volatility (IV) that diverges from a
realized-volatility benchmark, estimates what it would cost to trade each candidate, and
replays the flagged trades as a **delta-hedged scenario** to show how costs, dividends,
financing and market jumps change the outcome. Every number in the report is produced by
deterministic code and re-derived by an independent check module.

> **What the results do and do not show.** This is a screening and cost-sensitivity tool
> for learning and research. It is not a source of trading signals and not evidence of
> arbitrage. The scenario P&L holds each option at its snapshot IV, so it mostly reflects
> the IV level on the snapshot date. The generated note says how far that level was from
> the test window's. See [Financial scope](#financial-scope).

**Finance user, task, and supported scope:**
A student or desk quant who wants to (1) rank SPY options by how far their implied vol sits
from a realized-volatility benchmark, (2) see how much of that gap survives bid-ask spreads,
hedging costs, borrow fees and commissions, and (3) see how a delta-hedged book of the
flagged trades would have behaved along the realized SPY path under stated assumptions.
Scope: listed SPY options (American, 100 shares per contract), SPY daily prices and
dividends, ^VIX (cost regime) and US Treasury rates. The symbol and contract multiplier are
configuration values, but only SPY is tested and documented.

**Required software/model access and tested versions:**
- Python 3.10 or later; verified on Python 3.12.4.
- Packages pinned in [`requirements.txt`](requirements.txt): numpy 1.26.4, pandas 2.2.2,
  scipy 1.13.1, PyYAML 6.0.3, openpyxl 3.1.2, arch 9.0.0, requests 2.34.2, yfinance 1.3.0,
  pytest 7.4.4.
- No API keys. Network access is needed only for `volarb fetch`; the example runs offline.
- JiuwenSwarm (openJiuwen; PyPI `workswarm`) is needed only to run the agent skill defined in
  [`SKILL.md`](SKILL.md); the package runs
  without it.

**Input files/fields, units, sources, and data-access instructions:**

| config key (`data.files`) | default file | source and format | fields used |
|---|---|---|---|
| `spot` | `yf_SPY.csv` | Yahoo Finance `SPY`, daily, `auto_adjust=False` | Date (New York), Open, High, Low, Close (USD), Volume (shares) |
| `dividends` | `yf_SPY_dividends.csv` | Yahoo Finance `SPY` dividends | Date (ex-dividend date), Dividends (USD per share) |
| `vix` | `yf_VIX.csv` | Yahoo Finance `^VIX`, daily | Date, Close (index points) |
| `rate_3m` | `fred_DGS3MO.csv` | FRED DGS3MO CSV | observation_date, value (percent) |
| `rate_1y` | `fred_DGS1.csv` | FRED DGS1 CSV | observation_date, value (percent) |
| `option_chain` | `yf_SPY_option_chain.csv` | Yahoo Finance option chain, every expiry within `scan.min/max_days_to_expiry`, calls and puts in one CSV | contractSymbol (OCC, e.g. `SPY250620P00460000`), lastTradeDate (UTC), strike, bid/ask (USD per share), volume, openInterest, impliedVolatility (vendor's, diagnostic only) |
| — | `snapshot_meta.json` | written by `volarb fetch` | `option_chain_fetched_at_utc` (or set `data.snapshot_time_utc`) |

`volarb fetch --config <cfg> --data-dir <dir>` downloads all of these and writes
`fetch_log.jsonl` with a SHA-256 per file. **Fetch during US market hours**: outside them
Yahoo often shows zero bids, and the run then stops with a clear error. All paths in a
config are relative to the config file, and `--data-dir` / `--out` override them.

**How to start from the command line (without JiuwenSwarm):**

```bash
git clone https://github.com/hans45867/spy-vol-screen.git
cd spy-vol-screen
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .

volarb run --config config/example_synthetic.yaml        # offline example, about 20 s
pytest                                                   # 102 tests

# live data (a new snapshot, so new results). First edit config/spy_live.yaml so that
# test_end is on or before the last full trading day before you fetch.
volarb fetch --config config/spy_live.yaml --data-dir data/live
volarb run   --config config/spy_live.yaml --data-dir data/live --out runs/live
```

`python -m volarb ...` and `python scripts/volarb_cli.py ...` (no `pip install -e .`
needed) work the same as `volarb ...`. Exit codes: 0 success, 2 required
data missing or unusable, 3 an independent check failed, 4 configuration error.

As a JiuwenSwarm skill: see the [Quick start](#quick-start-if-you-have-never-used-a-skill).
The offline demo needs no approvals. For live data the agent asks for explicit approval at
Gate A (before `volarb fetch`) and Gate B (after `volarb calibrate`, before the screen).

**Edge cases and regression tests** (run them with `pytest tests/test_edge_cases.py`, about 1 minute):
- *Valid input, no matches:* `costs.commission_per_contract_side: 5000` leaves no contract
  worth its costs. The run finishes with exit code 0 and says "We checked 25 contracts and
  none covered the estimated costs". Checks R5-R8 are reported as skipped, with the reason.
- *Missing input:* a missing data file stops the run with exit code 2 and names the file.
  `volarb check` on a run folder missing `scenario_daily.csv` lists 5 `SKIPPED` checks,
  prints "verification incomplete" and exits with code 2. It no longer reports success.
- *Known answer, repeated row:* the test puts the same contract on lines 2 and 5 of the
  option-chain CSV. The run reports both lines, screens the contract once and reproduces the
  expected tickets. If the two lines have different quotes, the run stops and names both
  lines.

**One small example and its expected checks:**
[`examples/synthetic/data`](examples/synthetic/data) holds a fixed synthetic dataset: a
SPY-like price path for 2019-2024 (about 16% volatility with clustering, occasional negative
jumps, quarterly ex-dividend drops), its dividends, VIX, Treasury rates, and a 130-contract
option chain in Yahoo's format with an equity-index skew, captured 2024-12-31 at 10:00 New
York time. `python examples/synthetic/make_synthetic_data.py` regenerates it from a fixed
seed, and a test checks that the regenerated files match the committed ones. The data
are invented and say nothing about real markets.
`volarb run --config config/example_synthetic.yaml` writes `runs/example_synthetic/` and
should report:

| quantity | expected |
|---|---|
| fair vol / dividend yield | 0.140366 / 0.013324 |
| screened / candidates / tickets | 25 / 22 / 22 (17 short vol, 5 long vol) |
| significant after BH-FDR at 5% | 0 |
| official scenario net USD | 1,779.41 (gross -1,067.12, dividends -465.00, interest +5,318.53, costs 2,007.01; 52 rolls) |
| frictionless / 3x costs / weekly hedge net USD | 3,813.68 / -2,289.13 / -10,007.52 |
| jump days | 3, contributing -3,723.83 USD |
| VIX at snapshot / test-window mean | 17.89 / 15.52 (the note warns that short-vol P&L is likely overstated) |
| independent checks | 12 passed, 0 failed, 0 skipped |

The full set is in [`examples/synthetic/expected/key_numbers.json`](examples/synthetic/expected/key_numbers.json),
and `tests/test_example_end_to_end.py` compares a fresh run against it. The tests also cover
pricing (textbook values, put-call parity with and without dividends, IV round trip, tree and
Monte-Carlo convergence, American early exercise), cost accounting (sign convention, per-row
identity, spread/hedge/borrow/commission/impact formulas, contract multiplier, dividend cash,
rolling settlement, frictionless and 3x scenarios) and required-data failures (missing or empty
inputs, a chain for another underlying, a chain with no two-sided quotes, truncated or gappy
spot history, unknown snapshot time, Yahoo unavailable), each of which stops the run with
`RequiredDataError` and exit code 2.

**Output files and what they mean:** (in the run's output directory)

| file | content |
|---|---|
| `analytical_note.md` | generated narrative; interpretive sentences are chosen from the numbers |
| `arb_report.xlsx` | Overview, Estimators, Screen_Universe, Tickets, Cost_Sensitivity, Per_Ticket_Scenarios, Portfolio_Daily_Official, Jump_Days, Jump_Decomposition, Independent_Checks, Data_Lineage |
| `estimators.csv`, `n_trials.log`, `frozen_params.json` | train/validation evidence, the trial count, the parameters frozen before the screen |
| `fair_vol.json`, `screen_universe.csv`, `scan_facts.json`, `tickets.csv` | benchmark and dividend yield; every screened contract with IV, divergence, z, BH q, costs and net edge; filter counts; the tickets |
| `scenario_daily.csv`, `per_ticket.csv`, `portfolio_daily_official.csv`, `cost_sensitivity.csv` | scenario P&L by ticket and day (including the rolling contract's strike and expiry), by ticket, by day, and per scenario |
| `jump_days.csv` | jump days and their P&L |
| `checks.json` | independent recomputation results |
| `data_manifest.json`, `summary.json` | input hashes, versions, snapshot time; key numbers |

**How to verify/reproduce the important result:**
- `volarb check --config <cfg> --out <run dir>` re-runs the independent module
  [`src/volarb/recompute.py`](src/volarb/recompute.py) against an output directory. It does
  not import the pipeline's estimator, scan or simulation code. From the raw files it
  re-derives the dividend yield, fair vol, every contract's IV from its bid/ask mid (its own
  Black-Scholes-Merton and a bisection root finder), the divergences, z-scores, BH q-values
  and costs, the P&L identity on every row, scenario totals, and replays every
  official-scenario ticket (roll schedule, marks, hedge, gross P&L and dividend cash).
- The synthetic example is the exact reproduction path. A live run uses a new snapshot and
  gives new results; keep the fetched directory (its `fetch_log.jsonl` has every file's hash)
  to reproduce that run later.

**Financial scope:**
- **Screen.** IV is computed from each contract's bid/ask mid with Black-Scholes-Merton,
  the Treasury rate for its expiry and the trailing 12-month dividend yield. SPY options
  are American, so this is a European-equivalent IV. Only out-of-the-money contracts are
  screened by default, which keeps the early-exercise premium small. The note reports its
  size, measured on a binomial tree. Fair vol is a single number per run (a 50/50 blend of
  EWMA and Yang-Zhang realized vol). It has no smile or term structure, so the index skew
  shows up as divergence, and the most extreme z-scores are usually low-strike puts. The
  z-scores rank contracts against each other on one snapshot. They do not test whether any
  contract is mispriced.
- **Scenario replay, not a backtest.** Yahoo gives one current snapshot and no listing
  dates. Each ticket is therefore replayed across the test window as the same trade
  repeated back to back:
  - Each contract has the ticket's moneyness (strike/spot) and days to expiry, and is
    struck at moneyness × spot on the day it opens.
  - It is marked daily at the snapshot IV and delta-hedged in SPY shares.
  - It settles at intrinsic value on the first trading day on or after expiry and is
    replaced at once. The contract open on `test_end` is closed at model value.

  The hedge receives, or if short pays, the actual cash dividends. A short hedge pays a
  borrow fee, and cash earns or pays the 3-month Treasury rate. The trades were chosen from
  a snapshot taken after the simulated period, and the IV is held at its snapshot level, so
  the output shows how such trades would have behaved along the realized SPY path under
  these assumptions. It is not a causal historical trading backtest.
- **Consistency checks are not predictive evidence.** Black-Scholes inversion returning the
  input vol, and trees/Monte-Carlo agreeing with Black-Scholes, show the pricing code is
  internally consistent. The estimator selection metric (agreement with trailing realized
  vol on the same day) is also not a forecast test. `forecast_rmse_val` reports the error in
  predicting the next 21 days of realized vol on the validation window.

**Known failures and limitations:**
- **Constant IV.** Every replayed contract is priced at its snapshot IV for the whole window,
  so the P&L depends heavily on whether the snapshot was calm or stressed. The note compares
  VIX at the snapshot with its test-window average and says which way the bias likely runs.
  Vega P&L is absent.
- **Quotes.** Yahoo's chain is delayed, and bid, ask and the spot close are not
  synchronised. Outside US market hours bids are often zero, and the fetch is then unusable.
- **American exercise.** Marks and IVs are European-equivalent and early exercise is not
  simulated. In-the-money contracts are excluded by default for this reason.
- **Dividends.** Pricing uses one continuous yield, while the hedge receives the discrete
  dividends actually paid. Realized vol uses the unadjusted close, so the four ex-dividend
  drops a year (about 0.3% each) are counted as price moves.
- **Costs.** By default 50% of the quoted spread is paid per round trip in normal markets
  and 100% in stress. Hedges cost 1 bps one way (3 bps in stress), borrow is 30 bps a year,
  and commission is $0.65 per contract per side. Exercise and assignment fees and margin
  are not modelled.
- **No listing dates.** The replay uses synthetic strikes of the same moneyness, not the
  listed contract, so it cannot say what that specific contract would have done.

**Repository layout:**

| path | content |
|---|---|
| `src/volarb/` | the implementation: `fetch`, `data`, `vol_estimators`, `pricing`, `scan`, `simulate`, `recompute`, `report`, `pipeline`, `cli` |
| `config/` | `example_synthetic.yaml` (offline example), `spy_live.yaml` (live template) |
| `examples/synthetic/` | generator, fixed dataset, expected key numbers |
| `tests/` | pricing, cost accounting, required-data failures, end-to-end example |
| `SKILL.md` | the JiuwenSwarm skill definition (the repository folder is the skill folder) |
| `scripts/volarb_cli.py` | runs `volarb` from the folder without installing it |
| `tools/build_skill_folder.py` | builds the folder and zip to upload to the Agentic Hub |
| `assets/icon.png` | listing icon |

**Reused work, AI assistance, license, and attribution:**
- Built for the HKUST Finance x AI WorkSwarm final project. This community version adapts
  the original Deribit BTC tool to SPY options. The BTC version, with its published run,
  corrections and outputs, is at
  [btc-vol-arbitrage-scanner](https://github.com/notificationinfastructure-prog/btc-vol-arbitrage-scanner).
- AI assistance: DeepSeek was used for code generation and prompt refinement in the
  original run; Claude (Anthropic) assisted with the December 2026 revisions (packaging,
  tests, synthetic examples, independent checks and the SPY adaptation).
- Methods: Yang and Zhang (2000) volatility estimator; Benjamini and Hochberg (1995) FDR;
  Bailey and Lopez de Prado (2014) deflated Sharpe ratio; Black-Scholes-Merton,
  Cox-Ross-Rubinstein and Boyle trees.
- Data: Yahoo Finance via `yfinance`, FRED (Federal Reserve Bank of St. Louis). Check each
  provider's terms before redistributing data; fetched data are not committed.
- Licensed under the MIT License; see [LICENSE](LICENSE).

**openJiuwen GitHub link; public project version:**
- openJiuwen repo: https://github.com/openJiuwen-ai/jiuwenswarm
- Project version: skill `spy-vol-screen` 1.0.0; package `volarb` 2.1.0 (SPY community version).
