"""Central configuration: paths, simulation size, time splits and business costs."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"
MODELS = ROOT / "models"

# ---- Simulation (follows the design of the ULB Fraud Detection Handbook simulator) ----
SEED = 42
N_CUSTOMERS = 5_000
N_TERMINALS = 10_000
N_DAYS = 183
START_DATE = "2018-04-01"
TERMINAL_RADIUS = 5            # customers use terminals within this distance on a 100x100 map

# ---- Time-based splits (no shuffling: we always train on the past, test on the future) ----
FEATURE_BURN_IN_END = "2018-04-30"   # first month only builds customer/terminal history
TRAIN = ("2018-05-01", "2018-07-31")
VALID = ("2018-08-08", "2018-08-21")   # 7-day gap after training = fraud labels arrive late
TEST = ("2018-08-29", "2018-09-25")    # another 7-day gap; scored once at the end

# ---- Real-time feature settings ----
CUSTOMER_WINDOWS = [1, 7, 30]   # days
TERMINAL_WINDOWS = [1, 7, 30]   # days
LABEL_DELAY_DAYS = 7            # a transaction's fraud label is only known ~1 week later

# ---- Business costs ----
REVIEW_COST = 5.0               # $ for an analyst to review one alert (+ customer friction)
ANALYST_CAPACITY = 100          # cards the fraud team can check per day
RULE_AMOUNT = 200.0             # legacy rule: alert on any transaction above $200
