"""95% interval of a mean. Whole task groups are resampled, so near-copies stay together."""
import numpy as np
import pandas as pd

from shared_paths import SEED


def grouped_bootstrap(values, groups, n=1000, seed=SEED):
    frame = pd.DataFrame({"value": np.asarray(values, float), "group": np.asarray(groups)})
    per_group = frame.groupby("group")["value"].agg(["sum", "count"])
    group_sum = per_group["sum"].to_numpy()
    group_count = per_group["count"].to_numpy()

    # Each resample draws the same number of task groups, with replacement, so near-copies stay together.
    rng = np.random.default_rng(seed)
    drawn = rng.integers(0, len(group_sum), size=(n, len(group_sum)))
    means = group_sum[drawn].sum(axis=1) / group_count[drawn].sum(axis=1)
    low = float(np.percentile(means, 2.5))
    high = float(np.percentile(means, 97.5))
    return low, high
