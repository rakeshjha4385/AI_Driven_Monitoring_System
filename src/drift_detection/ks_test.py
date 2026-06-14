from scipy.stats import ks_2samp


def calculate_ks(expected, actual):

    statistic, p_value = ks_2samp(
        expected,
        actual
    )

    return {
        "ks_statistic": round(statistic, 4),
        "p_value": round(p_value, 4)
    }