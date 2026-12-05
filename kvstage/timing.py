"""Profile-based decode timing for sensitivity runs."""

import numpy as np

from splitwise_sim.performance_model import DatabasePerformanceModel


class BatchProfilePerformanceModel(DatabasePerformanceModel):
    """Use measured batch sizes at a fixed prompt context for pure decode."""

    def __init__(self, db_path, decode_prompt_tokens):
        super().__init__(db_path)
        self.decode_prompt_tokens = decode_prompt_tokens
        rows = self.db[self.db["prompt_size"] == decode_prompt_tokens]
        self.decode_profiles = {}
        for key, group in rows.groupby(["model", "hardware", "tensor_parallel"], observed=True):
            medians = group.groupby("batch_size")["token_time"].median().sort_index()
            self.decode_profiles[key] = (medians.index.to_numpy(), medians.to_numpy())

    def get_decode_step_time(self, instance, batch_size):
        if batch_size == 0:
            return 0.
        key = (instance.model.name, instance.processors[0].name,
               instance.model.parallelism.tensor_parallelism)
        if key not in self.decode_profiles:
            raise ValueError(f"No decode batch profile for {key} at {self.decode_prompt_tokens} prompt tokens")
        sizes, times = self.decode_profiles[key]
        if not sizes[0] <= batch_size <= sizes[-1]:
            raise ValueError(f"Decode batch size {batch_size} is outside the profile range [{sizes[0]}, {sizes[-1]}]")
        return float(np.interp(batch_size, sizes, times))
