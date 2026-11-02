"""Separate customer seed ranges for training, validation and test.

Every simulated customer is generated from one integer seed, so these ranges
guarantee the three groups never share a customer. Test customers are opened
once, at the very end.
"""
TRAIN = range(0, 1_000_000)
VALIDATION = range(1_000_000, 1_001_000)
# Simulator v4 uses a fresh test range: 2,000,000-2,001,999 was opened for the
# v3 final test (results/old_simulator_v3/test) and is never reused.
TEST = range(3_000_000, 3_002_000)
