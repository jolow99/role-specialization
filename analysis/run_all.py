"""Run every stage in order. From the repository root:
    uv run python analysis/run_all.py [stage numbers, e.g. 03 04]
"""

import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCRIPTS = [
    "01_inference/fit_inference.py", "01_inference/report_accuracy.py", "01_inference/plot_calibration.py",
    "02_ranking/topk_analysis.py",
    "03_response_fitting/fit_models.py", "03_response_fitting/make_tables.py",
    "04_team_cases_and_indiv/indiv_fits.py", "04_team_cases_and_indiv/team_cases.py",
    "05_bot_rounds/bot_adaptation.py", "05_bot_rounds/bot_inference.py", "05_bot_rounds/within_round.py",
    "06_si_robustness/value_by_turns.py", "06_si_robustness/time_sensitive.py",
    "06_si_robustness/objective_fits.py", "06_si_robustness/nonupdater_diagnostics.py",
]

for s in SCRIPTS:
    if len(sys.argv) == 1 or s[:2] in sys.argv[1:]:
        print(f"\n=== {s}", flush=True)
        subprocess.run([sys.executable, HERE / s], check=True)
