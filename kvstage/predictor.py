"""
Estimate how many tokens a running decode request has left.

The estimate is a lookup table built from past requests (the history trace):
for a request that has generated g tokens so far, it is the median of L - g
over past requests whose output length L is greater than g. These are the
past requests that would also still have been running at that point.

Conventions match the simulator:
    L  is the output length after the simulator's generation cap.
    g  counts every generated token, including the first one from prefill,
       so a request with output length L has L - g tokens left.
"""

from statistics import median

import pandas as pd


class RemainingLengthTable:
    def __init__(self, output_lengths, generation_cap):
        lengths = [min(int(n), generation_cap) for n in output_lengths]
        if not lengths:
            raise ValueError("need at least one past output length")
        self.generation_cap = generation_cap
        # table[g] = median remaining tokens after g generated, for g < cap.
        self.table = []
        for g in range(generation_cap):
            remaining = [n - g for n in lengths if n > g]
            # No past request ran this long: guess it finishes next step.
            self.table.append(median(remaining) if remaining else 1)

    @classmethod
    def from_trace(cls, path, generation_cap):
        """Build from a SplitwiseSim trace CSV, e.g. traces/mooncake_conv_history.csv."""
        return cls(pd.read_csv(path)["token_size"], generation_cap)

    def estimate(self, generated_tokens: int) -> float:
        """Estimated tokens left, counting the one from the in-progress step (>= 1)."""
        if generated_tokens >= self.generation_cap:
            return 1
        return max(self.table[max(generated_tokens, 0)], 1)
