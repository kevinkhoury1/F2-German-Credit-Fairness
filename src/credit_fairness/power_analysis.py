import math
import numpy as np
from scipy.stats import norm

def positive_sample_size(p1=.7,p2=.8,alpha=.05,power=.8):
    if not (0<p1<1 and 0<p2<1 and p1!=p2 and 0<alpha<1 and .5<power<1):
        raise ValueError('Probabilities must be interior, distinct; power must exceed 0.5')
    mean=(p1+p2)/2
    value=(norm.ppf(1-alpha/2)*np.sqrt(2*mean*(1-mean))+norm.ppf(power)*np.sqrt(p1*(1-p1)+p2*(1-p2)))**2/(p1-p2)**2
    return math.ceil(value)

def total_applicants(n,group_population_fraction,positive_prevalence):
    if group_population_fraction<=0 or positive_prevalence<=0: return np.nan
    return math.ceil(n/(group_population_fraction*positive_prevalence))
