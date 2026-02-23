from math import sqrt, pi, exp, gamma
from NumericalMethods import Simpson


def tPDF(args):
    """
    t-distribution probability density function.
    args: (u, m)  where m = degrees of freedom
    """
    u, m = args
    Km = gamma(0.5 * m + 0.5) / (sqrt(m * pi) * gamma(0.5 * m))
    return Km * (1.0 + u ** 2 / m) ** (-(m + 1) / 2.0)


def tDistribution(z, m, N=2000):
    """
    Computes F(z) = Km * integral from -inf to z of (1 + u^2/m)^(-(m+1)/2) du

    We approximate -inf as -500 (the tails are negligible far out).
    Uses Simpson's 1/3 rule adapted for t-PDF.
    """
    lhl = -500.0  # approximate -infinity

    if N % 2 == 1:
        N += 1

    h = (z - lhl) / N

    def f(u):
        return tPDF((u, m))

    # Simpson's rule directly (not using NumericalMethods.Simpson since it's hardcoded for GPDF args)
    s = f(lhl) + f(z)
    for i in range(1, N):
        u = lhl + i * h
        if i % 2 == 1:
            s += 4.0 * f(u)
        else:
            s += 2.0 * f(u)

    return (h / 3.0) * s


def main():
    print("=" * 50)
    print("  t-Distribution CDF Calculator  F(z)")
    print("=" * 50)

    m = int(input("Enter degrees of freedom (m): "))
    z = float(input("Enter value of z: "))

    Fz = tDistribution(z, m)

    print(f"\nDegrees of freedom : m = {m}")
    print(f"z                  : {z}")
    print(f"F(z)               : {Fz:.6f}")

    # Hint: compare to Table A9 - for 9 d.f., z=1.83 should give F(z) ≈ 0.95
    print("\n(Reference: for m=9, z=1.83 → F(z) ≈ 0.95)")


if __name__ == "__main__":
    main()
