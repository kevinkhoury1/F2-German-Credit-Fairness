import math
import numpy as np
from scipy.stats import norm


def positive_sample_size(p1=0.7, p2=0.8, alpha=0.05, power=0.8):
    """Equal-allocation positive-label count per group (two-sided normal approx)."""
    if not (0 < p1 < 1 and 0 < p2 < 1 and p1 != p2 and 0 < alpha < 1 and 0.5 < power < 1):
        raise ValueError('Probabilities must be interior, distinct; power must exceed 0.5')
    mean = (p1 + p2) / 2
    value = (
        norm.ppf(1 - alpha / 2) * np.sqrt(2 * mean * (1 - mean))
        + norm.ppf(power) * np.sqrt(p1 * (1 - p1) + p2 * (1 - p2))
    ) ** 2 / (p1 - p2) ** 2
    return math.ceil(value)


def unequal_positive_sample_size(p1=0.7, p2=0.8, ratio=1.0, alpha=0.05, power=0.8):
    """Unequal-allocation positive counts (n1, n2) with n2 = ratio * n1."""
    if not (0 < p1 < 1 and 0 < p2 < 1 and p1 != p2 and 0 < alpha < 1 and 0.5 < power < 1 and ratio > 0):
        raise ValueError('Probabilities must be interior and distinct; power > 0.5; ratio > 0')
    p_bar = (p1 + ratio * p2) / (1 + ratio)
    se0 = math.sqrt(p_bar * (1 - p_bar) * (1 + 1 / ratio))
    se1 = math.sqrt(p1 * (1 - p1) + p2 * (1 - p2) / ratio)
    n1 = math.ceil(((norm.ppf(1 - alpha / 2) * se0 + norm.ppf(power) * se1) / (p1 - p2)) ** 2)
    n2 = math.ceil(ratio * n1)
    return n1, n2


def total_applicants(n, group_population_fraction, positive_prevalence):
    if group_population_fraction <= 0 or positive_prevalence <= 0:
        return np.nan
    return math.ceil(n / (group_population_fraction * positive_prevalence))
