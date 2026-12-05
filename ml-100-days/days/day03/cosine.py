import numpy as np

a = np.array([1.0, 2.0, 3.0])
b = np.array([2.0, 4.0, 6.0])

dot = a @ b                                   # 28.0  (same as np.dot)
cos = dot / (np.linalg.norm(a) * np.linalg.norm(b))
# np.linalg.norm(a) = sqrt(1^2 + 2^2 + 3^2)
print(cos)                                    # 1.0

docs = np.random.randn(10_000, 384)                            # 10k embeddings
q = np.random.randn(384)

docs_n = docs / np.linalg.norm(docs, axis=1, keepdims=True)    # (10000, 384), every row length 1
q_n = q / np.linalg.norm(q)
scores = docs_n @ q_n                                          # (10000,), all cosine sims at once
best = np.argsort(-scores)[:5]                                 # top-5, highest first
print(best)