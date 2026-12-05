import numpy as np

def cosine_sim_matrix(A, B, eps=1e-8):
    """A: (n, d), B: (m, d) -> (n, m) where S[i, j] = cos(A[i], B[j])."""
    ...
    a_norm =  A / (np.linalg.norm(A, axis=1, keepdims=True) + eps)
    b_norm = B/ (np.linalg.norm(B, axis=1, keepdims=True) + eps)
    return a_norm @ b_norm.T

def top_k(query, docs, k):
    """query: (d,), docs: (n, d) -> indices of the k most similar docs, best first."""
    ...
    scores = cosine_sim_matrix(query[None, :], docs)[0]
    return np.argsort(-scores)[:k]
# ---- tests ----
rng = np.random.default_rng(0)
A, B = rng.normal(size=(4, 8)), rng.normal(size=(5, 8))
S = cosine_sim_matrix(A, B)
assert S.shape == (4, 5)
expected = A[2] @ B[3] / (np.linalg.norm(A[2]) * np.linalg.norm(B[3]))
assert np.isclose(S[2, 3], expected)
assert np.allclose(np.diag(cosine_sim_matrix(A, A)), 1.0)
docs = np.array([[1, 0], [0, 1], [1, 1], [-1, 0]], dtype=float)
assert list(top_k(np.array([1.0, 0.1]), docs, 2)) == [0, 2]
print("✅ all tests passed")