"""Separate customer seed ranges for training, validation and test.

Every simulated customer is generated from one integer seed, so these ranges
guarantee the three groups never share a customer. Test customers are opened
once, at the very end.
"""
TRAIN = range(0, 1_000_000)
VALIDATION = range(1_000_000, 1_001_000)
TEST = range(2_000_000, 2_002_000)

# v5 (industries). Calibration customers are separate from validation and test.
CALIBRATION = range(5_000_000, 5_002_000)
# Fresh test ranges per industry, opened once at the end of v5.
TEST_V5 = {
    "I1_bank": range(4_000_000, 4_002_000),
    "I2_olist": range(4_100_000, 4_102_000),
    "I3_saas": range(4_200_000, 4_202_000),
    "I4_trucks": range(4_300_000, 4_302_000),   # E3 holdout; v3's truck test range is not reused
}
