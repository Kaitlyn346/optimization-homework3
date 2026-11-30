import numpy as np
import matplotlib.pyplot as plt

# r(w) = (w + 1, -2w^2 + w - 1),  r'(w) = (1, 1 - 4w),  r''(w) = (0, -4)
def r(w):  return np.array([w + 1, -2 * w**2 + w - 1])
def dr(w): return np.array([1.0, 1 - 4 * w])

def grad(w): return dr(w) @ r(w)                 # f'(w) = r'(w)^T r(w)
def gn_curv(w): return dr(w) @ dr(w)             # r'(w)^T r'(w)
def hess(w): return gn_curv(w) + r(w)[1] * (-4)  # f''(w), full curvature

methods = {
    "Gauss-Newton":   lambda w: w - grad(w) / gn_curv(w),
    r"LMM, $\lambda=2$": lambda w: w - grad(w) / (gn_curv(w) + 2),
    r"LMM, $\lambda=4$": lambda w: w - grad(w) / (gn_curv(w) + 4),
    "Newton":         lambda w: w - grad(w) / hess(w),
}

w0, K = 0.1, 8
plt.figure(figsize=(6, 4))
for name, T in methods.items():
    ws = [w0]
    for k in range(K):
        ws.append(T(ws[-1]))
    print(name, ["%.3e" % x for x in ws])
    plt.semilogy(range(K + 1), np.abs(ws), "o-", label=name)
plt.xlabel("iteration $k$")
plt.ylabel("$|w_k|$")
plt.legend()
plt.grid(True, which="both", alpha=0.3)
plt.tight_layout()
plt.savefig("p1d_plot.png", dpi=200)
