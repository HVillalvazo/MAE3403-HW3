from math import sqrt
from copy import deepcopy


# ─────────────────────────────────────────────
#  Helper: check symmetric
# ─────────────────────────────────────────────
def is_symmetric(A):
    n = len(A)
    for i in range(n):
        for j in range(n):
            if abs(A[i][j] - A[j][i]) > 1e-10:
                return False
    return True


# ─────────────────────────────────────────────
#  Helper: check positive definite via
#  Sylvester's criterion (all leading minors > 0)
# ─────────────────────────────────────────────
def is_positive_definite(A):
    n = len(A)
    for k in range(1, n + 1):
        # extract k×k sub-matrix
        sub = [[A[i][j] for j in range(k)] for i in range(k)]
        if determinant(sub) <= 0:
            return False
    return True


def determinant(M):
    """Compute determinant by Gaussian elimination."""
    n = len(M)
    A = deepcopy(M)
    det = 1.0
    for col in range(n):
        # find pivot
        pivot_row = None
        for row in range(col, n):
            if abs(A[row][col]) > 1e-12:
                pivot_row = row
                break
        if pivot_row is None:
            return 0.0
        if pivot_row != col:
            A[col], A[pivot_row] = A[pivot_row], A[col]
            det *= -1.0
        det *= A[col][col]
        for row in range(col + 1, n):
            factor = A[row][col] / A[col][col]
            for j in range(col, n):
                A[row][j] -= factor * A[col][j]
    return det


# ─────────────────────────────────────────────
#  Cholesky factorization: A = L * L^T
# ─────────────────────────────────────────────
def cholesky(A):
    """Returns lower-triangular matrix L such that A = L * L^T."""
    n = len(A)
    L = [[0.0] * n for _ in range(n)]

    for j in range(n):
        # diagonal entry
        s = sum(L[j][s] ** 2 for s in range(j))
        val = A[j][j] - s
        if val < 0:
            raise ValueError("Matrix is not positive definite (sqrt of negative).")
        L[j][j] = sqrt(val)

        # entries below diagonal
        for p in range(j + 1, n):
            s = sum(L[j][s] * L[p][s] for s in range(j))
            L[p][j] = (A[p][j] - s) / L[j][j]

    return L


def forward_sub(L, b):
    """Solve L*y = b (forward substitution)."""
    n = len(b)
    y = [0.0] * n
    for i in range(n):
        s = sum(L[i][j] * y[j] for j in range(i))
        y[i] = (b[i] - s) / L[i][i]
    return y


def back_sub(U, y):
    """Solve U*x = y (back substitution)."""
    n = len(y)
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        s = sum(U[i][j] * x[j] for j in range(i + 1, n))
        x[i] = (y[i] - s) / U[i][i]
    return x


def solve_cholesky(A, b):
    """Solve Ax=b using Cholesky: A = L*L^T."""
    L = cholesky(A)
    # L^T
    n = len(L)
    LT = [[L[j][i] for j in range(n)] for i in range(n)]

    y = forward_sub(L, b)
    x = back_sub(LT, y)
    return x, L


# ─────────────────────────────────────────────
#  Doolittle LU factorization
# ─────────────────────────────────────────────
def doolittle(A):
    """Returns L, U such that A = L*U (Doolittle: diag of L = 1)."""
    n = len(A)
    L = [[0.0] * n for _ in range(n)]
    U = [[0.0] * n for _ in range(n)]

    for i in range(n):
        L[i][i] = 1.0
        # Upper triangular U
        for k in range(i, n):
            s = sum(L[i][p] * U[p][k] for p in range(i))
            U[i][k] = A[i][k] - s
        # Lower triangular L
        for k in range(i + 1, n):
            s = sum(L[k][p] * U[p][i] for p in range(i))
            if abs(U[i][i]) < 1e-12:
                raise ValueError("Zero pivot encountered in Doolittle.")
            L[k][i] = (A[k][i] - s) / U[i][i]

    return L, U


def solve_doolittle(A, b):
    """Solve Ax=b using Doolittle LU factorization."""
    L, U = doolittle(A)
    y = forward_sub(L, b)
    x = back_sub(U, y)
    return x, L, U


# ─────────────────────────────────────────────
#  Main solver
# ─────────────────────────────────────────────
def solve(A, b):
    """
    Checks if A is symmetric positive definite.
    If yes: use Cholesky.
    If no:  use Doolittle.
    Returns (x, method_name).
    """
    if is_symmetric(A) and is_positive_definite(A):
        x, _ = solve_cholesky(A, b)
        return x, "Cholesky"
    else:
        x, _, _ = solve_doolittle(A, b)
        return x, "Doolittle LU"


def print_solution(x, method):
    print(f"\nMethod used: {method}")
    print("Solution vector x:")
    for i, val in enumerate(x):
        print(f"  x{i + 1} = {val:12.6f}")


# ─────────────────────────────────────────────
#  Main — apply to the two HW3 systems
# ─────────────────────────────────────────────
def main():
    print("=" * 50)
    print("  hw3c: Cholesky / Doolittle Matrix Solver")
    print("=" * 50)

    # ── System 1 ──────────────────────────────
    # x1 -  x2 + 3x3 + 2x4 =  15
    # -x1 + 5x2 - 5x3 - 2x4 = -35
    # 3x1 - 5x2 + 19x3 + 3x4 = 94
    # 2x1 - 2x2 + 3x3 + 21x4 =  1
    A1 = [
        [ 1.0, -1.0,  3.0,  2.0],
        [-1.0,  5.0, -5.0, -2.0],
        [ 3.0, -5.0, 19.0,  3.0],
        [ 2.0, -2.0,  3.0, 21.0]
    ]
    b1 = [15.0, -35.0, 94.0, 1.0]

    print("\n─── System 1 ───────────────────────────────")
    print(" x1 -  x2 + 3x3 + 2x4 =  15")
    print("-x1 + 5x2 - 5x3 - 2x4 = -35")
    print("3x1 - 5x2 +19x3 + 3x4 =  94")
    print("2x1 - 2x2 + 3x3 +21x4 =   1")
    print(f"\n  Symmetric?        {is_symmetric(A1)}")
    print(f"  Positive Definite? {is_positive_definite(A1)}")

    x1, method1 = solve(A1, b1)
    print_solution(x1, method1)

    # ── System 2 ──────────────────────────────
    # 4x1 + 2x2 + 4x3         =  20
    # 2x1 + 2x2 + 3x3 + 2x4   =  36
    # 4x1 + 3x2 + 6x3 + 3x4   =  60
    #       2x2 + 3x3 + 9x4   = 122
    A2 = [
        [4.0, 2.0, 4.0, 0.0],
        [2.0, 2.0, 3.0, 2.0],
        [4.0, 3.0, 6.0, 3.0],
        [0.0, 2.0, 3.0, 9.0]
    ]
    b2 = [20.0, 36.0, 60.0, 122.0]

    print("\n─── System 2 ───────────────────────────────")
    print("4x1 + 2x2 + 4x3          =  20")
    print("2x1 + 2x2 + 3x3 + 2x4   =  36")
    print("4x1 + 3x2 + 6x3 + 3x4   =  60")
    print("      2x2 + 3x3 + 9x4   = 122")
    print(f"\n  Symmetric?         {is_symmetric(A2)}")
    print(f"  Positive Definite? {is_positive_definite(A2)}")

    x2, method2 = solve(A2, b2)
    print_solution(x2, method2)


if __name__ == "__main__":
    main()
