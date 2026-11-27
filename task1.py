import numpy as np


def my_svd(A):
    A = np.array(A, dtype=float)
    m, n = A.shape

    eigvals, V = np.linalg.eigh(A.T @ A)
    order = np.argsort(eigvals)[::-1]
    eigvals, V = eigvals[order], V[:, order]
    sigma = np.sqrt(np.clip(eigvals, 0, None))
    r = int(np.sum(sigma > 1e-6 * sigma[0]))

    U = A @ V[:, :r] / sigma[:r]
    if r < m:
        Q, _ = np.linalg.qr(np.hstack([U, np.eye(m)]))
        U = np.hstack([U, Q[:, r:m]])

    Sigma = np.zeros((m, n))
    Sigma[:r, :r] = np.diag(sigma[:r])
    return U, Sigma, V.T


def verify_svd(A, U, Sigma, Vt):
    m, n = np.shape(A)
    print(f"A {m}x{n}: "
          f"U @ Sigma @ V^T == A: {np.allclose(U @ Sigma @ Vt, A)}, "
          f"U orthogonal: {np.allclose(U.T @ U, np.eye(m))}, "
          f"V orthogonal: {np.allclose(Vt @ Vt.T, np.eye(n))}")


if __name__ == "__main__":
    np.set_printoptions(precision=4, suppress=True)

    A = np.array([[3, 2, 2],
                  [2, 3, -2]])
    U, Sigma, Vt = my_svd(A)
    print("A =\n", A)
    print("U =\n", U)
    print("Sigma =\n", Sigma)
    print("V^T =\n", Vt)
    print("U @ Sigma @ V^T =\n", U @ Sigma @ Vt)
    verify_svd(A, U, Sigma, Vt)

    rng = np.random.default_rng(0)
    for B in [rng.random((4, 3)), rng.random((3, 5)), rng.random((5, 5)), np.array([[1, 2], [2, 4], [3, 6]])]:
        verify_svd(B, *my_svd(B))
