from NumericalMethods import GPDF, Probability, Secant


def ProbabilityDouble(PDF, args, c):
    """
    Computes double-sided probability: P(mu-(c-mu) < x < mu+(c-mu) | mu, sigma)
    i.e., P(|x - mu| < |c - mu|)
    """
    mu, sig = args
    half = abs(c - mu)
    lo = mu - half
    hi = mu + half
    lhl = mu - 5.0 * sig

    # integrate from lhl to hi, subtract lhl to lo
    p_hi = Probability(PDF, args, hi, GT=False)
    p_lo = Probability(PDF, args, lo, GT=False)
    return p_hi - p_lo


def main():
    print("=" * 55)
    print("  Normal Distribution Probability / Inverse Calculator")
    print("=" * 55)

    # --- Get distribution parameters ---
    mu  = float(input("Enter mean (mu): "))
    sig = float(input("Enter standard deviation (sigma): "))

    # --- Ask for distribution type ---
    print("\nSelect probability type:")
    print("  1) Single-sided  P(x < c | mu, sigma)")
    print("  2) Single-sided  P(x > c | mu, sigma)")
    print("  3) Double-sided  P(mu-(c-mu) < x < mu+(c-mu) | mu, sigma)  [inner]")
    print("  4) Double-sided  P(mu-(c-mu) > x > mu+(c-mu) | mu, sigma)  [outer]")
    prob_type = int(input("Enter choice (1-4): "))

    # --- Ask for direction ---
    print("\nAre you:")
    print("  1) Specifying c and seeking P")
    print("  2) Specifying P and seeking c")
    direction = int(input("Enter choice (1 or 2): "))

    if direction == 1:
        # --- User gives c, we compute P ---
        c = float(input("\nEnter value of c: "))

        if prob_type == 1:
            P = Probability(GPDF, (mu, sig), c, GT=False)
            print(f"\nP(x < {c:.4f} | N({mu}, {sig})) = {P:.6f}")

        elif prob_type == 2:
            P = Probability(GPDF, (mu, sig), c, GT=True)
            print(f"\nP(x > {c:.4f} | N({mu}, {sig})) = {P:.6f}")

        elif prob_type == 3:
            P = ProbabilityDouble(GPDF, (mu, sig), c)
            half = abs(c - mu)
            print(f"\nP({mu - half:.4f} < x < {mu + half:.4f} | N({mu}, {sig})) = {P:.6f}")

        elif prob_type == 4:
            P = 1.0 - ProbabilityDouble(GPDF, (mu, sig), c)
            half = abs(c - mu)
            print(f"\nP(x < {mu - half:.4f} or x > {mu + half:.4f} | N({mu}, {sig})) = {P:.6f}")

        else:
            print("Invalid probability type.")

    else:
        # --- User gives P, we use Secant to find c ---
        P_target = float(input("\nEnter desired probability P (0 < P < 1): "))

        # Build the function f(c) = computed_P(c) - P_target = 0
        if prob_type == 1:
            def f(c):
                return Probability(GPDF, (mu, sig), c, GT=False) - P_target

        elif prob_type == 2:
            def f(c):
                return Probability(GPDF, (mu, sig), c, GT=True) - P_target

        elif prob_type == 3:
            def f(c):
                return ProbabilityDouble(GPDF, (mu, sig), c) - P_target

        elif prob_type == 4:
            def f(c):
                return (1.0 - ProbabilityDouble(GPDF, (mu, sig), c)) - P_target

        else:
            print("Invalid probability type.")
            return

        # Initial guesses for Secant: bracket around mu
        x0 = mu + 0.5 * sig
        x1 = mu + 1.5 * sig

        c_found = Secant(f, x0, x1, maxiter=50, xtol=1e-8)

        if prob_type == 1:
            print(f"\nFor P(x < c | N({mu}, {sig})) = {P_target:.6f}")
            print(f"  => c = {c_found:.6f}")

        elif prob_type == 2:
            print(f"\nFor P(x > c | N({mu}, {sig})) = {P_target:.6f}")
            print(f"  => c = {c_found:.6f}")

        elif prob_type == 3:
            half = abs(c_found - mu)
            print(f"\nFor P({mu - half:.4f} < x < {mu + half:.4f} | N({mu}, {sig})) = {P_target:.6f}")
            print(f"  => c = {c_found:.6f}  (half-width = {half:.6f})")

        elif prob_type == 4:
            half = abs(c_found - mu)
            print(f"\nFor P(outer tails | N({mu}, {sig})) = {P_target:.6f}")
            print(f"  => c = {c_found:.6f}  (half-width = {half:.6f})")


if __name__ == "__main__":
    main()
