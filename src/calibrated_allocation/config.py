"""Central configuration.

All split dates, model hyperparameters, and portfolio constraints are fixed here
before test-set evaluation. Test-period results are never used for tuning.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
ARTIFACTS = ROOT / "artifacts"
REPORTS = ROOT / "reports"

# Candidate pool: large-cap US names listed before 2002. The final universe is
# selected from names with complete history using 2003-2004 dollar volume only.
CANDIDATES = [
    "AAPL",
    "MSFT",
    "AMZN",
    "NVDA",
    "JPM",
    "JNJ",
    "PG",
    "UNH",
    "HD",
    "DIS",
    "BAC",
    "ADBE",
    "XOM",
    "CVX",
    "KO",
    "PEP",
    "WMT",
    "COST",
    "TMO",
    "ABT",
    "MRK",
    "PFE",
    "T",
    "VZ",
    "CMCSA",
    "INTC",
    "AMD",
    "CSCO",
    "ORCL",
    "IBM",
    "QCOM",
    "TXN",
    "MCD",
    "NKE",
    "LOW",
    "SBUX",
    "AMGN",
    "GILD",
    "MDT",
    "HON",
    "UPS",
    "CAT",
    "DE",
    "BA",
    "GE",
    "LMT",
    "RTX",
    "MMM",
    "AXP",
    "GS",
    "MS",
    "BLK",
    "C",
    "WFC",
    "USB",
    "PNC",
    "SCHW",
    "SPGI",
    "AON",
    "CB",
    "MET",
    "PRU",
    "DUK",
    "SO",
    "NEE",
    "D",
    "AEP",
    "O",
    "SPG",
    "PLD",
    "LIN",
    "SHW",
    "ECL",
    "APD",
    "NEM",
    "FCX",
    "COP",
    "EOG",
    "SLB",
    "HAL",
    "OXY",
    "VLO",
    "WMB",
]

# Static GICS-like sector labels for the candidate pool. Sector membership is a
# coarse, fixed classification used for concentration caps and diagnostics; it is
# not a point-in-time GICS history and is disclosed as such.
SECTOR_BY_TICKER = {
    # Information Technology
    "AAPL": "Technology",
    "MSFT": "Technology",
    "NVDA": "Technology",
    "ADBE": "Technology",
    "AMD": "Technology",
    "INTC": "Technology",
    "CSCO": "Technology",
    "ORCL": "Technology",
    "IBM": "Technology",
    "QCOM": "Technology",
    "TXN": "Technology",
    "CRM": "Technology",
    # Communication Services
    "GOOGL": "Communication Services",
    "DIS": "Communication Services",
    "CMCSA": "Communication Services",
    "VZ": "Communication Services",
    "T": "Communication Services",
    "NFLX": "Communication Services",
    # Consumer Discretionary
    "AMZN": "Consumer Discretionary",
    "HD": "Consumer Discretionary",
    "LOW": "Consumer Discretionary",
    "SBUX": "Consumer Discretionary",
    "NKE": "Consumer Discretionary",
    "MCD": "Consumer Discretionary",
    # Consumer Staples
    "PG": "Consumer Staples",
    "KO": "Consumer Staples",
    "PEP": "Consumer Staples",
    "WMT": "Consumer Staples",
    "COST": "Consumer Staples",
    # Financials
    "JPM": "Financials",
    "BAC": "Financials",
    "WFC": "Financials",
    "C": "Financials",
    "GS": "Financials",
    "MS": "Financials",
    "BLK": "Financials",
    "AXP": "Financials",
    "USB": "Financials",
    "PNC": "Financials",
    "SCHW": "Financials",
    "SPGI": "Financials",
    "AON": "Financials",
    "CB": "Financials",
    "MET": "Financials",
    "PRU": "Financials",
    "V": "Financials",
    "MA": "Financials",
    # Health Care
    "JNJ": "Health Care",
    "UNH": "Health Care",
    "ABT": "Health Care",
    "TMO": "Health Care",
    "MRK": "Health Care",
    "PFE": "Health Care",
    "AMGN": "Health Care",
    "GILD": "Health Care",
    "MDT": "Health Care",
    # Industrials
    "HON": "Industrials",
    "UPS": "Industrials",
    "CAT": "Industrials",
    "DE": "Industrials",
    "BA": "Industrials",
    "GE": "Industrials",
    "LMT": "Industrials",
    "RTX": "Industrials",
    "MMM": "Industrials",
    # Energy
    "XOM": "Energy",
    "CVX": "Energy",
    "COP": "Energy",
    "EOG": "Energy",
    "SLB": "Energy",
    "HAL": "Energy",
    "OXY": "Energy",
    "VLO": "Energy",
    "MPC": "Energy",
    "PSX": "Energy",
    "KMI": "Energy",
    "WMB": "Energy",
    # Utilities
    "DUK": "Utilities",
    "SO": "Utilities",
    "NEE": "Utilities",
    "D": "Utilities",
    "AEP": "Utilities",
    # Real Estate
    "O": "Real Estate",
    "SPG": "Real Estate",
    "PLD": "Real Estate",
    # Materials
    "LIN": "Materials",
    "SHW": "Materials",
    "ECL": "Materials",
    "APD": "Materials",
    "NEM": "Materials",
    "FCX": "Materials",
}

DATA_START = "2002-01-01"
DATA_END = "2026-12-01"  # exclusive; month-end panel ends 2026-11-30
UNIVERSE_SELECT_START = "2003-01-01"
UNIVERSE_SELECT_END = "2004-12-31"
UNIVERSE_SIZE = 50

# A rebalance at month-end t earns the return of month t+1.
TRAIN_START = "2005-01-31"
TRAIN_END = "2015-12-31"
CALIB_START = "2016-01-31"
CALIB_END = "2018-12-31"
TEST_START = "2019-01-31"
TEST_END = "2026-10-31"  # last rebalance with a fully observed next-month return
WARMUP_START = "2018-11-30"  # two pre-test rebalances establish drifted w_prev


@dataclass(frozen=True)
class PortfolioConfig:
    # Risk aversion gamma=5 in decimal-return units equals 0.05 when returns and
    # covariance are expressed in percent and percent-squared, respectively.
    gamma: float = 0.05
    cost_rate: float = (
        0.0010  # 10 bps per unit traded; in percent units cost_pct = 0.10
    )
    max_weight: float = 0.10
    turnover_cap: float = 0.30  # cap on sum |w_t - w_{t-1}|; one-way turnover <= 15%
    min_weight: float = 0.0

    @property
    def cost_pct(self) -> float:
        return self.cost_rate * 100.0


@dataclass(frozen=True)
class ModelConfig:
    feature_dim: int = 11
    state_dim: int = 7
    hidden: int = 64
    hidden2: int = 32
    dropout: float = 0.10
    weight_decay: float = 1e-4
    seed: int = 20261217
    mse_epochs: int = 400
    mse_lr: float = 2e-3
    mse_val_months: int = 24
    mse_patience: int = 60
    dfl_epochs: int = 15
    dfl_patience: int = 4
    dfl_chunk_months: int = 24
    dfl_lr: float = 5e-4
    dfl_weight_decay: float = 1e-4
    pinball_weight: float = 0.05
    coverage_alpha: float = 0.10
    ambiguity_factors: int = 5  # systematic-factor ambiguity set (partial ambiguity)
    batch_months: int = 0  # deprecated; chunking is controlled by dfl_chunk_months


@dataclass(frozen=True)
class ExperimentConfig:
    portfolio: PortfolioConfig = field(default_factory=PortfolioConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    n_bootstrap: int = 20
    n_perturb: int = 5
    perturbation_scale: float = 0.2  # fraction of one-sigma forecast error per asset
    seed: int = 20261217
