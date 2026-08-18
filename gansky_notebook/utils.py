"""
utils.py
========
Small shared helpers used across the other modules.
"""

import time


def log(msg):
    """Timestamped print, flushed immediately (important for overnight runs
    where you might be tailing a log file)."""
    print(f'[{time.strftime("%H:%M:%S")}] {msg}', flush=True)


def gb(n_elements, dtype_bytes=4):
    """Rough memory footprint in GB for an array with n_elements of dtype_bytes each."""
    return n_elements * dtype_bytes / 1e9
