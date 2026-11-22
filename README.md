# BTC Volatility Arbitrage Scanner (WorkSwarm Skill)

**Finance user, task, and supported scope:**
Desk quants seeking to identify BTC options where implied volatility (IV) diverges materially from model-fair volatility. The scope is restricted to Deribit BTC options and BTC-USD spot data from 2020 to present.

**Required software/model access and tested versions:**
- Python 3.10+
- WorkSwarm (OpenJiuwen)
- Packages: `pandas`, `numpy`, `scipy`, `yfinance`, `requests`, `openpyxl`

**Input files/fields, units, sources, and data-access instructions:**
- `config.yaml`: Declares the time-split (Train/Val/Test/Embargo), transaction costs, and model parameters.
- Data is acquired automatically via Deribit Public API, Yahoo Finance, and FRED.

**How to start (exact command or skill invocation):**
1. Ensure the `btc-vol-scanner-skill` folder is placed in your WorkSwarm `skills/` directory.
2. Provide the `config.yaml` in your working directory.
3. Invoke the skill: `swarmskill run btc-vol-arbitrage-scanner`
4. **Important:** You must provide explicit text approvals for Gate A (Pre-fetch) and Gate B (Pre-freeze) when prompted by the agent.

**One small example and its expected checks:**
See `outputs/sample_report.xlsx`. The expected check is that the "Cost Sensitivity Matrix" sheet shows a clear degradation of net edge from Frictionless -> Optimized Weekly -> Official Frozen costs.

**Output files and what they mean:**
- `arb_report.xlsx`: Contains trade tickets, delta-hedge P&L, Cost Sensitivity Matrix, and Data Lineage audit.
- `analytical_note.md`: Narrative summary and limitations.
- `data_fetch_log.jsonl`: Audit trail of all data fetches (timestamps, SHA-256 hashes).

**How to verify/reproduce the important result:**
Use the `scripts/manual_check.py` script to independently recompute the Black-Scholes fair value for the top candidate in the report using raw cached data. Compare the output to the Excel sheet.

**Known failures and limitations:**
- Deribit API history may not extend back to 2020-01-01 for all expiries. The agent will log the actual start date.
- Model-fair volatility is subject to estimator bias.
- Crypto counterparty risk is not modeled.

**Reused work, AI assistance, license, and attribution:**
- Built for the HKUST Finance x AI WorkSwarm final project.
- AI assistance (DeepSeek) was used for code generation and prompt refinement.
- This project is licensed under the MIT License.

**openJiuwen GitHub link; public project version:**
- OpenJiuwen Repo: https://github.com/openJiuwen-ai/jiuwenswarm
- Project Commit: [Insert exact commit hash after pushing]