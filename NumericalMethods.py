#region imports
import Gauss_Elim as GE
from math import sqrt, pi, exp
#endregion


def GPDF(args):
    """
    Gaussian / Normal probability density function.

    args: tuple (x, mu, sigma)

    returns: f(x)
    """
    x, mu, sig = args
    return (1.0 / (sig * sqrt(2.0 * pi))) * exp(-0.5 * ((x - mu) / sig) ** 2)


def Simpson(fn, args, N=1000):
    """
    Simpson's 1/3 rule numerical integration.

    fn: callback function to integrate
    args: tuple (mu, sigma, lhl, rhl)
    N: number of subintervals (must be even)

    returns: approximate integral from lhl to rhl of fn(x)
    """
    mu, sig, lhl, rhl = args

    # Simpson requires an even number of subintervals
    if N % 2 == 1:
        N += 1

    h = (rhl - lhl) / N

    # Endpoints
    x0 = lhl
    xN = rhl
    s = fn((x0, mu, sig)) + fn((xN, mu, sig))

    # Interior points
    for i in range(1, N):
        x = lhl + i * h
        fx = fn((x, mu, sig))

        if i % 2 == 1:
            s += 4.0 * fx
        else:
            s += 2.0 * fx

    area = (h / 3.0) * s
    return area


def Probability(PDF, args, c, GT=True):
    """
    Computes probability for a normal distribution using Simpson integration of the PDF.

    PDF: callback function, takes tuple (x, mu, sigma)
    args: (mu, sigma)
    c: limit value
    GT: True -> P(x > c), False -> P(x < c)

    Integration range: from (mu - 5*sigma) to c
    """
    mu, sig = args
    lhl = mu - 5.0 * sig

    # If c is left of lhl, probability x < c is ~0, x > c is ~1
    if c <= lhl:
        return 1.0 if GT else 0.0

    # Integrate from lhl to c
    p_less = Simpson(PDF, (mu, sig, lhl, c), N=1000)

    # Clamp just in case of tiny numerical overshoot
    if p_less < 0.0:
        p_less = 0.0
    if p_less > 1.0:
        p_less = 1.0

    if GT:
        return 1.0 - p_less
    else:
        return p_less


def Secant(fcn, x0, x1, maxiter=10, xtol=1e-5):
    """
    Secant method root finder.

    fcn: function f(x)
    x0, x1: initial guesses near the root
    maxiter: max number of iterations
    xtol: stop if |x_new - x_prev| < xtol

    returns: final root estimate (float)
    """
    x_prev = x0
    x_curr = x1

    for _ in range(maxiter):
        f_prev = fcn(x_prev)
        f_curr = fcn(x_curr)

        denom = (f_curr - f_prev)
        if abs(denom) < 1e-14:
            # Avoid divide-by-zero; return best current estimate
            return x_curr

        x_new = x_curr - f_curr * (x_curr - x_prev) / denom

        if abs(x_new - x_curr) < xtol:
            return x_new

        x_prev = x_curr
        x_curr = x_new

    return x_curr


def GaussSeidel(Aaug, x, Niter=15):
    """
    Gauss-Seidel method for solving Ax=b using the augmented matrix [A|b].

    Aaug: augmented matrix with N rows and N+1 columns
    x: initial guess vector (length N)
    Niter: number of iterations

    returns: updated x vector after Niter iterations
    """
    # Make diagonal dominant (row reordering)
    Aaug = GE.MakeDiagDom(Aaug)

    n = len(Aaug)
    ncols = len(Aaug[0])  # should be n+1

    for _ in range(Niter):
        for i in range(n):
            aii = Aaug[i][i]
            bi = Aaug[i][ncols - 1]

            # start RHS at b_i
            rhs = bi

            # subtract sum a_ij * x_j for j != i
            for j in range(n):
                if j != i:
                    rhs -= Aaug[i][j] * x[j]

            # update x_i using newest values (Gauss-Seidel behavior happens naturally)
            if aii != 0.0:
                x[i] = rhs / aii

    return x


def main():
    """
    Optional local testing. You don't need to run this for HW2.
    """
    pass


if __name__ == '__main__':
    main()
