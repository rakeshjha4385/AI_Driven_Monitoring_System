import numpy as np


def calculate_psi(expected, actual, buckets=10):
    expected_percents = np.histogram(expected, buckets)[0] / len(expected)
    actual_percents = np.histogram(actual, buckets)[0] / len(actual)

    psi_values = (expected_percents - actual_percents) * np.log(
        expected_percents / actual_percents
    )

    return np.sum(psi_values)