"""group and split on a Native run row.

Pair: s01_data_in_native_step.py fills the Native step row from a Raw log entry.
This file does not read the log. It names the task group and assigns train, validation, or test.

The same split is copied onto each Native step row of that run.
"""
import hashlib
import re


def norm_hash(s, n=3000):
    """group column on a Native run row."""
    s = re.sub(r"\s+", " ", (s or "").strip().lower())[:n]
    return hashlib.sha1(s.encode()).hexdigest()[:16]


def split_of(group, train=0.70, validation=0.15):
    """split column on a Native run row. About 70% train, 15% validation, 15% test."""
    u = int(hashlib.sha1(group.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    return "train" if u < train else ("validation" if u < train + validation else "test")
