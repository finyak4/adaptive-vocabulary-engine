"""Offline prototype for 1PL Item Response Theory (IRT) and LLTM vocabulary profiling."""

import logging
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

DEFAULT_CSV_PATH = (
    Path(__file__).resolve().parent / "data_ready" / "fin_master_complete.csv"
)


class AdaptiveVocabProfiler:
    """
    Stateful 1PL IRT adaptive vocabulary profiler that selects maximum-information
    words and computes personalized LLTM word knowledge probabilities.
    """

    def __init__(self, csv_path: Path = DEFAULT_CSV_PATH) -> None:
        """Load the master lexicon DataFrame and initialize ability theta to 0.0."""
        self.df = pd.read_csv(csv_path)
        self.theta = 0.0
        self.asked_indices: set[int] = set()
        self.step = 0
        logger.info("Initialized AdaptiveVocabProfiler with %d words", len(self.df))

    def get_next_word(self) -> tuple[int, pd.Series]:
        """Select the unasked word whose b_base is closest to current theta."""
        available = self.df.loc[~self.df.index.isin(self.asked_indices)]
        idx = int((available["b_base"] - self.theta).abs().idxmin())
        self.asked_indices.add(idx)
        return idx, self.df.loc[idx]

    def submit_answer(self, word_idx: int, known: int) -> float:
        """Update theta based on a binary known/unknown response at `word_idx`."""
        b = float(self.df.loc[word_idx, "b_base"])

        # 1PL IRT Probability
        p = 1.0 / (1.0 + np.exp(-(self.theta - b)))

        # Dynamic learning rate: big steps early, small fine-tuning steps later
        lr = 1.2 / (1.0 + 0.15 * self.step)

        self.theta += lr * (known - p)
        self.theta = float(np.clip(self.theta, -3.0, 3.0))
        self.step += 1
        logger.debug("Step %d updated theta to %.3f", self.step, self.theta)
        return self.theta

    def get_personalized_probabilities(
        self,
        cognate_scores: pd.Series,
        domain_scores: pd.Series,
        w_cog: float = 1.5,
        w_dom: float = 1.0,
    ) -> pd.DataFrame:
        """Apply LLTM difficulty shifts for cognates and domains to compute P(known)."""
        b_prime = (
            self.df["b_base"] - (w_cog * cognate_scores) - (w_dom * domain_scores)
        )
        self.df["p_known"] = 1.0 / (1.0 + np.exp(-(self.theta - b_prime)))
        return self.df
