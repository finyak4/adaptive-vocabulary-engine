from pathlib import Path
import numpy as np
import pandas as pd

DEFAULT_CSV_PATH = Path(__file__).resolve().parent / "data_ready" / "fin_master_complete.csv"

class AdaptiveVocabProfiler:
    def __init__(self, csv_path=DEFAULT_CSV_PATH):
        self.df = pd.read_csv(csv_path)
        self.theta = 0.0
        self.asked_indices = set()
        self.step = 0

    def get_next_word(self):
        # Filter out already asked words (and optionally filter to low-cognate words for pure calibration)
        available = self.df.loc[~self.df.index.isin(self.asked_indices)]
        
        # Pick the word whose b_base is closest to current theta (Maximum Fisher Information)
        idx = (available['b_base'] - self.theta).abs().idxmin()
        self.asked_indices.add(idx)
        return idx, self.df.loc[idx]

    def submit_answer(self, word_idx, known: int):
        b = self.df.loc[word_idx, 'b_base']
        
        # 1PL IRT Probability
        p = 1.0 / (1.0 + np.exp(-(self.theta - b)))
        
        # Dynamic learning rate: big steps early, small fine-tuning steps later
        lr = 1.2 / (1.0 + 0.15 * self.step)
        
        # Update theta
        self.theta += lr * (known - p)
        self.theta = np.clip(self.theta, -3.0, 3.0)
        self.step += 1
        return self.theta

    def get_personalized_probabilities(self, cognate_scores, domain_scores, w_cog=1.5, w_dom=1.0):
        # Shift b_base using LLTM feature weights
        b_prime = self.df['b_base'] - (w_cog * cognate_scores) - (w_dom * domain_scores)
        
        # Final probability for every word in fin.csv
        self.df['p_known'] = 1.0 / (1.0 + np.exp(-(self.theta - b_prime)))
        return self.df