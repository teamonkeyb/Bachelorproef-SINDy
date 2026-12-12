import numpy as np
import numpy.random as random
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import itertools
from typing import Literal
from scipy.integrate import solve_ivp


variable_names = ["x", "y", "z", "u", "v", "w"]
std_devsalt = np.load("std_devs_log_-1.5to1_300_100_0.3alt.npy")
generated_coeffsalt = np.load("coeffs_log_-1.5to1_300_100_0.3alt.npy")

def polymonial_library(values, max_degree=2):
    num_vars = values.shape[1]
    if num_vars > len(variable_names):
        raise ValueError("Not enough variable names, please fill thme with more variables")

    arrays = [np.ones(values.shape[0])]
    names = ["1"]

    for degree in range(1, max_degree + 1):
        for terms in itertools.combinations_with_replacement(list(range(num_vars)), degree):
            term_degrees = [terms.count(i) for i in range(num_vars)]
            total_name = ""
            total_value = np.ones(values.shape[0])

            for (term_degree, name, value) in zip(term_degrees, variable_names, values.transpose()):
                if term_degree > 0:
                    if term_degree == 1:
                        total_name += name
                    else:
                        total_name += name + "^" + str(term_degree)

                    total_value *= value ** term_degree

            arrays.append(total_value)
            names.append(total_name)

    return np.column_stack(arrays), names


def make_rhs(coeffs_est, library_creator):
    def rhs(t, state):
        theta, _ = library_creator(np.asarray(state).reshape(1, -1))
        return (theta @ coeffs_est).ravel()
    return rhs

n_std, n_iter, n_meth, n_acc, n_terms, n_states = generated_coeffsalt.shape
solutions = np.zeros((150, 5, 10000, 3))
for i in range(150):
  for j in range(5):
    sol_est = solve_ivp(make_rhs(generated_coeffsalt[i,j,1,0,:,:],polymonial_library),(0,100),[0,1 ,1.05],t_eval = np.arange(0, 100, 0.01),method="DOP853", rtol=1e-10, atol=1e-10)
    solutions[i,j] = sol_est.y.T
    print(((i*5)+j)/750)

np.save("solutions_altcoeffs.npy",solutions)
