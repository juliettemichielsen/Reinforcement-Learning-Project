import numpy as np

from analysis.statistical_analysis import paired_bootstrap
# Identical results must produce a zero difference.
def test_identical_results():

    results = paired_bootstrap(
        [1, 0, 1, 0],
        [1, 0, 1, 0]
    )
