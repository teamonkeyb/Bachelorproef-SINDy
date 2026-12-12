import numpy as np
import numpy.random as random
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import itertools
from typing import Literal

import scipy as sp
from scipy import sparse
from scipy.sparse import linalg as splin
import numba
import time

def add_noise(array, std_dev):
    noise = random.normal(scale=std_dev, size=array.shape)
    return array + noise


variable_names = ["x", "y", "z", "u", "v", "w"]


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


def get_poly_library_creator(degree):
    # convenience wrapper to pass this later on
    return lambda values: polymonial_library(values, degree)


central_derivative_coeffs = [
    [0],
    [0, 1 / 2],
    [0, 2 / 3, -1 / 12],
    [0, 3 / 4, -3 / 20, 1 / 60],
    [0, 4 / 5, -1 / 5, 4 / 105, -1 / 280]
]

forward_derivative_coeffs = [
    [0],
    [-1, 1],
    [-3 / 2, 2, -1 / 2],
    [-11 / 6, 3, -3 / 2, 1 / 3],
    [-25 / 12, 4, -3, 4 / 3, -1 / 4],
    [-137 / 60, 5, -5, 10 / 3, -5 / 4, 1 / 5],
    [-49 / 20, 6, -15 / 2, 20 / 3, -15 / 4, 6 / 5, -1 / 6],
]


def derive(x, dt, method: Literal["forward", "central", "backward"]="central", accuracy=2, coeffs=None):
    """
        Method indicates whether a forward, central or backward finite difference is used.
        Accuracy is the degree of the error term in function of dt.
        When using a central method, accuracy must be even and only until 8 is supported.
        For forward and backward, accuracy until 6 is supported.
        This method will cut off the ends of the array depending on the method used,
        A slice indicating what was cut off is returned
    """
    if method == "central":
        if accuracy % 2 == 1:
            raise ValueError("Accuracy must be even when using central difference.")

        if coeffs is None:
            coeffs = central_derivative_coeffs[accuracy // 2]
        cutoff = len(coeffs) - 1
        derivative = np.zeros((x.shape[0] - 2 * cutoff, *x.shape[1:]))

        for (i, coeff) in enumerate(coeffs):
            derivative += coeff * x[cutoff + i:x.size - (cutoff - i)]
            derivative += -coeff * x[cutoff - i:x.size - (cutoff + i)]

        return (derivative / dt, slice(cutoff, x.shape[0] - cutoff))

    elif method == "forward" or method == "backward":
        left = 1 if method == "backward" else 0
        right = 1 if method == "forward" else 0
        dir = (-1) ** left

        if coeffs is None:
            coeffs = forward_derivative_coeffs[accuracy]
        cutoff = len(coeffs) - 1
        derivative = np.zeros((x.shape[0] - cutoff, *x.shape[1:]))

        for (i, coeff) in enumerate(coeffs):
            derivative += dir * coeff * x[left * cutoff + dir * i:x.size - (right * cutoff - dir * i)]

        return (derivative / dt, slice(left * cutoff, x.shape[0] - right * cutoff))

    else:
        raise ValueError("Method must be either 'forward, 'central' or 'backward'.")


def derive_cols(array, dt, method, args):
    return np.column_stack([(s := method(col, dt, *args))[0] for col in array.transpose()]), s[1]


def unnorm_stlsq(library_matrix, derivatives, thresholds: float | int | np.ndarray = 0.1, max_iter=10):
    """
    Sequentially Thresholded Least Squares, without applying normalization to the coefficients, as it was in the starting version
    tresholds can be a seperate treshold for each library term
    """
    if (not isinstance(thresholds, np.ndarray)):
        thresholds = np.ones(library_matrix.shape[1]) * thresholds

        # Initial least-squares solution
    coeffs = np.linalg.lstsq(library_matrix, derivatives, rcond=None)[0]
    for _ in range(max_iter):

        # Identify small coefficients
        small = np.abs(coeffs) < thresholds

        # Set them to zero
        coeffs[small] = 0.0

        # Which terms remain?
        active = ~small

        # Stop if everything has been removed
        if not np.any(active):
            break

        for i, (variable, active_coeff_names) in enumerate(zip(derivatives.T, active.T)):
            # Refit using only the active terms
            active_coeffs = np.linalg.lstsq(
                library_matrix[:, active_coeff_names],
                variable,
                rcond=None
            )[0]

            # Put the coefficients back into the full vector
            coeffs[:, i] = 0.0
            coeffs[active_coeff_names, i] = active_coeffs

    return coeffs


EXPECTED_LENGTH = 10_001

EPS = 1e-6
CGTOL = 1e-4
def stlsq(library_matrix, derivatives, threshold=0.1, max_iter=10):
    """
    Sequentially Thresholded Least Squares.
    Normalizes the tresholds per library size and length, applying a correction
      term to make the treshold behave as it did for terms of length 10_001.
    """
    # print(threshold)
    thresholds = (np.column_stack([
                                      threshold
                                      # vectors with higher norm will have lower coefficients to make them
                                      # of the same size compared to other terms, so they need a lower treshold
                                      # scaled with the norm
                                      / np.linalg.norm(library_matrix, axis=0)
                                      # if the vector gets longer, its norm will increase, but this doesn't warrant a lower threshold
                                      # If we take a constant vector, its norm will be sqrt(length),
                                      # so to keep the treshold the same for this constant vector (independent of its length),
                                      # we need to rescale with the sqrt(length).
                                      * np.sqrt(library_matrix.shape[0])
                                      # since we divide with the norm, which scales along sqrt(length),
                                      # this changes the treshold relative to before.
                                      # so we apply a correction term such that we can keep reasoning with the same treshold size as before
                                      # this was not a good idea, dividing by length already scales it as expected
                                      # * np.sqrt(EXPECTED_LENGTH)
                                  ] * derivatives.shape[1])
                  # we also want to normalize the derivatives, since some have higher norm than others.
                  # since these occur on the other side of the equation, we multiply and scale again with their length
                  * np.linalg.norm(derivatives, axis=0) / np.sqrt(derivatives.shape[0]))
    # print(thresholds)
    return unnorm_stlsq(library_matrix, derivatives, thresholds, max_iter)


def sindy_from_derivatives(values, derivatives, library_creator=get_poly_library_creator(2), treshold=.1):
    library, names = library_creator(values)
    return stlsq(library, derivatives, treshold), names


def eq_to_str(coeffs, names, tol=1e-10):
    return "\n".join(
        f"{varname}' = " + " + ".join(
            [f"{coeff:.5f}{name}" for name, coeff in zip(names, curr_coeffs) if abs(coeff) > tol]) for
        (varname, curr_coeffs) in zip(variable_names, coeffs.T)
    )


def sindy_from_values(values, dt=0.01, library_creator=get_poly_library_creator(2), treshold=.1,
                      methode: Literal["forward", "central", "backward"] = "central", accuracy=2):
    variables = values.shape[1]
    cols = []
    valuecols = []
    for i in range(variables):
        colva = values[:, i]
        derivative, sli = derive(colva, dt, methode, accuracy)
        cols.append(derivative)
        newvalue = colva[sli.start: sli.stop]
        valuecols.append(newvalue)
    derivatives = np.column_stack(cols)
    newvalues = np.column_stack(valuecols)
    return sindy_from_derivatives(newvalues, derivatives, library_creator, treshold)

def generate_coefficients(correct_values, std_devs, threshold, num_values, methods=("backward", "central", "forward"), accuracies=(2, 4, 6), dt=0.01, library_creator=get_poly_library_creator(2)):
    """
        generates the coefficients sindy gives for noise with std_dev for each of the values of std_dev.
        For each std_dev value, it generates noise num_values times, to then apply all the different given methods to it.
        So, coefficients at the same iteration and std_dev for different methods are from the same noisy coefficients, allowing to compare them better
    """
    _, names = library_creator(correct_values) # some library test to get the number of terms
    coeffs = np.zeros((len(std_devs), num_values, len(methods), len(accuracies), len(names), correct_values.shape[1]))
    for (i1, std_dev) in enumerate(std_devs):
        print(i1, "/", len(std_devs))
        for i2 in range(num_values):
            noisy_values = add_noise(correct_values, std_dev)
            for (i3, method) in enumerate(methods):
                for (i4, acc) in enumerate(accuracies):
                    current_coeffs, _ = sindy_from_values(noisy_values, dt, library_creator, threshold, method, acc)
                    coeffs[i1, i2, i3, i4, :, :] = current_coeffs

    return coeffs

@numba.jit(nopython=True)
def fixed_poly_degree_2_creator(values):
    transposed = values.transpose()
    return np.column_stack((
        np.ones(len(values)),
        transposed[0],
        transposed[1],
        transposed[2],
        transposed[0] ** 2,
        transposed[1] ** 2,
        transposed[2] ** 2,
        transposed[0] * transposed[1],
        transposed[0] * transposed[2],
        transposed[1] * transposed[2]
    ))

@numba.jit(nopython=True)
def AT(w):
    return (np.sum(w) * np.ones(len(w)) -
                        np.transpose(np.concatenate((np.asarray([0.0]),
                                                    np.cumsum(w[:-1])))))

def tvregdiff_derive(x, dt, iterations, alpha): # alpha should match approximately the noise levels
    n = x.size

    # Construct differentiation matrix.
    c = np.ones(n)
    D = sparse.spdiags([-c, c], [0, 1], n, n) / dt
    mask = np.ones((n, n))
    mask[-1, -1] = 0.0
    D = sparse.dia_matrix(D.multiply(mask))
    DT = D.transpose()

    # Since Au( 0 ) = 0, we need to adjust.
    x = x - x[0]

    # Initialization is naive derivative.
    u0 = np.concatenate(([0], np.diff(x)))

    u = u0
    # Precompute.
    ATd = AT(x)

    # Main loop.
    for ii in range(1, iterations + 1):
        # taking abs kernel
        # Diagonal matrix of weights, for linearizing E-L equation.
        Q = sparse.spdiags(1. / (np.sqrt((D * u)**2 + EPS)), 0, n, n)
        # Linearized diffusion matrix, also approximation of Hessian.
        L = DT * Q * D

        # Gradient of functional.
        g = AT(np.cumsum(u)) - ATd
        g = g + alpha * L * u
        # Always use the build preconditioner.
        c = np.cumsum(range(n, 0, -1))
        B = alpha * L + sparse.spdiags(c[::-1], 0, n, n)
        # droptol = 1.0e-2
        R = sparse.dia_matrix(np.linalg.cholesky(B.todense()))
        P = np.dot(R.transpose(), R)

        # Prepare to solve linear equation.

        linop = lambda v: (alpha * L * v + AT(np.cumsum(v)))
        linop = splin.LinearOperator((n, n), linop)

        s, info_i = sparse.linalg.cg(
            linop, -g, x0=None, rtol=CGTOL, maxiter=100, callback=None,
            M=P)

        # Update current solution
        u = u + s

    u = u / dt
    return u, slice(0, u.size)

def get_sg_coeffs(window_size, order):  # calculates them by manually solving the least squares problem


    # best make order odd
    if order <= 1:
        total = 2 * sum(np.arange(np.ceil(window_size / 2)) ** 2)
        return np.arange(np.ceil(window_size / 2)) / total
    poly_matrix = np.vander(np.arange(-np.floor(window_size / 2), np.floor(window_size / 2) + 1, 1), N=order,
                            increasing=True)
    coeffs = (
        np.linalg.lstsq(poly_matrix, np.eye(window_size))[0]
            # solve the lstsq problem with setting one variable to one each time
        [1]  # take the first derivatives
        [int(np.floor(window_size / 2)):]  # since they are antisymmetric, drop the first half
    )
    coeffs[0] = 0  # this is supposed to be 0, but usually ends up at 1e-16 or something like that
    return coeffs


def sg_derive(x, dt, coeffs):
    return derive(x, dt, method="central",
                            coeffs=coeffs)  # the derive function also applies the coefficients and then devides by dt, only in another way

def generate_coefficients(correct_values, std_devs, threshold, num_values, derivative_methods, derivative_arguments, dt=0.01):
    """
        generates the coefficients sindy gives for noise with std_dev for each of the values of std_dev.
        For each std_dev value, it generates noise num_values times, to then apply all the different given methods, each with all their arguments, to it.
        So, coefficients at the same iteration and std_dev for different methods are from the same noisy coefficients, allowing to compare them better
    """
    names = fixed_poly_degree_2_creator(correct_values) # some library test to get the number of terms
    coeffs = np.zeros((len(std_devs), num_values, sum(map(len, derivative_arguments)), len(names[0]), correct_values.shape[1]))

    for (i1, std_dev) in enumerate(std_devs):
        print(f"  Global cycle of {threshold}: {i1 + 1}/{len(std_devs)}")
        for i2 in range(num_values):
            print(f"    Local cycle: {i2 + 1}/{num_values}")
            noisy_values = add_noise(correct_values, std_dev)
            library = fixed_poly_degree_2_creator(noisy_values)
            i3 = 0
            for (method, arguments) in zip(derivative_methods, derivative_arguments):
                for args in arguments:
                    derivatives, s = derive_cols(noisy_values, dt, method, args)
                    current_coeffs = stlsq(library[s], derivatives, threshold)
                    coeffs[i1, i2, i3, :, :] = current_coeffs
                    i3 += 1


    return coeffs

if __name__ == "__main__":
    data = np.genfromtxt('kuleuven_bsc_project/lorenz_data.csv', delimiter=',',
                         names=["t", "x", "y", "z", "x_dot", "y_dot", "z_dot"],
                         skip_header=1)
    t = data["t"]
    dt = t[1] - t[0]
    x = data["x"]
    y = data["y"]
    z = data["z"]
    values = np.column_stack([x, y, z])[2600:4600] # also entails region with low derivative, and some with more chaotic behavior
    real_derivatives = np.column_stack([data["x_dot"], data["y_dot"], data["z_dot"]])[2600:4600]

    arguments = [ # do not edit anymore !!!
        [("central", 2), ("central", 8), ("backward", 2), ("backward", 6), ("forward", 2), ("forward", 6)],
        [(10, 10), (10, 1)],
        list(map(lambda t: (get_sg_coeffs(*t), ),[(3, 1), (5, 1), (7, 1), (5, 3), (7, 3), (13, 3), (7, 5), (11, 5), (15, 5), (23, 11)]))
    ]
    std_devs = np.logspace(-1.5, 1, 50)
    coeffs3 = generate_coefficients(values, std_devs, 0.3, 30, [derive, tvregdiff_derive, sg_derive], arguments, dt=t[1] - t[0], )
    np.save("coeffs3.npy", coeffs3)

    print("First round completed!")

    coeffs1 = generate_coefficients(values, std_devs, 0.1, 30, [derive, tvregdiff_derive, sg_derive], arguments, dt=t[1] - t[0], )
    np.save("coeffs1.npy", coeffs1)

    print("Done!")

    #print(coeffs)

    #test_std_devs =  np.logspace(-2, 2, 10)
    #test_coeffs = generate_coefficients(values, test_std_devs, threshold=0.1, num_values=5)
    #np.save("test_std_devs.npy", test_std_devs)
    #np.save("test_coeffs.npy", test_coeffs)

    #std_devs = np.logspace(-1.5, 1, 300)
    #coeffs = generate_coefficients(values, std_devs, threshold=0.1, num_values=20)
    #np.save("coeffs_log_-1.5to1_300_20_0.1.npy", coeffs)
    #np.save("std_devs_log_-1.5to1_300_20_0.1.npy", std_devs)




