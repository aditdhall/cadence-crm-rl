"""Separate customer seed ranges for training, validation and test.

Every simulated customer is generated from one integer seed, so these ranges
guarantee the three groups never share a customer. Test customers are opened
once, at the very end.
"""
TRAIN = range(0, 1_000_000)
VALIDATION = range(1_000_000, 1_001_000)
TEST = range(2_000_000, 2_002_000)
