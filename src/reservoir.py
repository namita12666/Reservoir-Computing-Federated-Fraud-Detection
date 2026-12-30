"""Fixed leaky echo state network for ragged customer sequences."""

import numpy as np

class Reservoir:
    def __init__(self, n_in, n_res, rho, leak, input_scale, density, seed):
        r = np.random.default_rng(seed)
        W = r.uniform(-1, 1, (n_res, n_res)) * (r.random((n_res, n_res)) < density)
        ev = np.max(np.abs(np.linalg.eigvals(W)))
        self.W = (W * rho / max(ev, 1e-8)).astype(np.float32)
        self.Win = (r.uniform(-1, 1, (n_res, n_in)) * input_scale).astype(np.float32)
        self.b = (r.uniform(-1, 1, n_res) * input_scale).astype(np.float32)
        self.a, self.n_res = leak, n_res

    def run(self, U, cust, pos):
        order = np.argsort(pos, kind="stable")
        bounds = np.searchsorted(pos[order], np.arange(pos.max() + 2))
        state = np.zeros((cust.max() + 1, self.n_res), np.float32)
        S = np.empty((len(U), self.n_res), np.float32)
        WinT, WT = self.Win.T, self.W.T
        for k in range(pos.max() + 1):
            rows = order[bounds[k]:bounds[k + 1]]
            c = cust[rows]
            x = state[c]
            x_new = (1 - self.a) * x + self.a * np.tanh(U[rows] @ WinT + x @ WT + self.b)
            state[c] = x_new
            S[rows] = x_new
        return S

def compute_states(U_, tx_, cfg, n_res=None):
    res = Reservoir(U_.shape[1], n_res or cfg["n_res"], cfg["spectral_radius"], cfg["leak"],
                    cfg["input_scale"], cfg["density"], cfg["res_seed"])
    return res.run(U_, tx_.customer_id.values, tx_.pos.values)
