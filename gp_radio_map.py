#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
GP-based Radio Map Construction (Gaussian Process Regression)
------------------------------------------------------------
- Estimation kernels (standard, no ln2 inside the kernel):
    * exponential: k(r) = σ_f^2 * exp(- r / ℓ)
    * gaussian  : k(r) = σ_f^2 * exp(- 0.5 * (r / ℓ)^2)
- Mean function switchable: log-distance model or constant mean.
- Modes:
    * demo    : synthesize with exponential kernel exp(-r/ℓ).
                UI/CLI accepts correlation distance d_cor = ℓ / ln 2 [m],
                then converts to ℓ = (ln 2) * d_cor internally.
    * analyze : load CSVs, learn GP, output predictions (+ RMSE if GT exists).
- Hyperparameters are learned by maximizing the log marginal likelihood (L-BFGS-B)
  with multi-start.

CSV formats
  Train (required for analyze): x, y, prx_dbm
  Test  (optional for analyze): x, y[, prx_dbm]

Outputs
  - <prefix>_maps_2x2.png : 2×2 figure: Training / GP mean / Mean-only / Predictive std
  - <prefix>_grid.csv     : Grid predictions (pred_var, pred_std included)
  - <prefix>_pred.csv     : Test predictions (if test provided)
  - <prefix>_metrics.json : Learned params, NLL, RMSE (if available)
"""
from __future__ import annotations

import argparse
import dataclasses
from dataclasses import dataclass
from typing import Optional, Tuple, Dict

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.linalg import cho_solve, cholesky, LinAlgError

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ------------------------------- Utilities --------------------------------- #

def pairwise_distances(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    X2 = np.sum(X**2, axis=1)[:, None]
    Y2 = np.sum(Y**2, axis=1)[None, :]
    d2 = X2 + Y2 - 2.0 * (X @ Y.T)
    np.maximum(d2, 0.0, out=d2)
    return np.sqrt(d2)


def safe_cholesky(K: np.ndarray, jitter0: float = 1e-8, max_tries: int = 6):
    jitter = jitter0
    for _ in range(max_tries):
        try:
            L = cholesky(K + jitter * np.eye(K.shape[0]), lower=True, check_finite=False)
            return L, jitter
        except LinAlgError:
            jitter *= 10.0
    L = cholesky(K + jitter * np.eye(K.shape[0]), lower=True, check_finite=False)
    return L, jitter


# ------------------------------ Mean models -------------------------------- #

class MeanModel:
    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        raise NotImplementedError
    def mean(self, X: np.ndarray) -> np.ndarray:
        raise NotImplementedError
    def summary(self) -> Dict:
        return {}

class ConstantMean(MeanModel):
    def __init__(self):
        self.mu_: float = 0.0
    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        self.mu_ = float(np.mean(y))
    def mean(self, X: np.ndarray) -> np.ndarray:
        return np.full((X.shape[0],), self.mu_, dtype=float)
    def summary(self) -> Dict:
        return {"type": "constant_mean", "mu": self.mu_}

class LogDistanceMean(MeanModel):
    r"""m(x) = β0 - 10 * η * log10( ||x - x_tx|| + d0 )"""
    def __init__(self, tx: Optional[Tuple[float, float]] = None, d0: float = 1.0,
                 estimate_tx: bool = False, bounds: Optional[Tuple[Tuple[float, float], Tuple[float, float]]] = None,
                 random_starts: int = 3, seed: Optional[int] = None):
        self.tx = tx
        self.d0 = float(d0)
        self.estimate_tx = bool(estimate_tx)
        self.bounds = bounds
        self.random_starts = int(random_starts)
        self.rng = np.random.default_rng(seed)
        self.beta0_: float = 0.0
        self.eta_: float = 2.0
        self.tx_: Optional[Tuple[float, float]] = tx

    @staticmethod
    def _ols_eta_beta0(d: np.ndarray, prx: np.ndarray) -> Tuple[float, float]:
        A = np.vstack([-10.0 * np.log10(d), np.ones_like(prx)]).T
        sol, _, _, _ = np.linalg.lstsq(A, prx, rcond=None)
        eta_hat, beta0_hat = float(sol[0]), float(sol[1])
        return eta_hat, beta0_hat

    def _sse_given_tx(self, tx_x: float, tx_y: float, X: np.ndarray, y: np.ndarray) -> Tuple[float, float, float]:
        d = np.sqrt((X[:, 0] - tx_x) ** 2 + (X[:, 1] - tx_y) ** 2) + self.d0
        eta_hat, beta0_hat = self._ols_eta_beta0(d, y)
        y_hat = beta0_hat - 10.0 * eta_hat * np.log10(d)
        sse = float(np.sum((y - y_hat) ** 2))
        return sse, eta_hat, beta0_hat

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        if self.tx is not None and not self.estimate_tx:
            tx_x, tx_y = self.tx
            d = np.sqrt((X[:, 0] - tx_x) ** 2 + (X[:, 1] - tx_y) ** 2) + self.d0
            self.eta_, self.beta0_ = self._ols_eta_beta0(d, y)
            self.tx_ = (tx_x, tx_y)
            return

        if self.bounds is None:
            xmin, xmax = float(np.min(X[:, 0])), float(np.max(X[:, 0]))
            ymin, ymax = float(np.min(X[:, 1])), float(np.max(X[:, 1]))
            pad_x = 0.05 * (xmax - xmin + 1e-9)
            pad_y = 0.05 * (ymax - ymin + 1e-9)
            self.bounds = ((xmin - pad_x, xmax + pad_x), (ymin - pad_y, ymax + pad_y))

        starts = [np.array([np.mean(X[:, 0]), np.mean(X[:, 1])])]
        (bx0, bx1), (by0, by1) = self.bounds
        for _ in range(max(0, self.random_starts)):
            starts.append(np.array([self.rng.uniform(bx0, bx1), self.rng.uniform(by0, by1)]))

        best = None
        for s in starts:
            def obj(z):
                return self._sse_given_tx(z[0], z[1], X, y)[0]
            res = minimize(obj, s, method="Powell", bounds=[self.bounds[0], self.bounds[1]], options={"maxiter": 300})
            sse, eta_hat, beta0_hat = self._sse_given_tx(res.x[0], res.x[1], X, y)
            if best is None or sse < best[0]:
                best = (sse, res.x[0], res.x[1], eta_hat, beta0_hat)

        _, tx_x, tx_y, eta_hat, beta0_hat = best
        self.tx_ = (float(tx_x), float(tx_y))
        self.eta_ = float(eta_hat)
        self.beta0_ = float(beta0_hat)

    def mean(self, X: np.ndarray) -> np.ndarray:
        if self.tx_ is None:
            raise RuntimeError("LogDistanceMean not fitted (TX unknown).")
        tx_x, tx_y = self.tx_
        d = np.sqrt((X[:, 0] - tx_x) ** 2 + (X[:, 1] - tx_y) ** 2) + self.d0
        return self.beta0_ - 10.0 * self.eta_ * np.log10(d)

    def summary(self) -> Dict:
        return {"type": "log_distance", "beta0": self.beta0_, "eta": self.eta_,
                "tx": None if self.tx_ is None else [float(self.tx_[0]), float(self.tx_[1])], "d0": self.d0}


# ------------------------------- Kernels ----------------------------------- #
# Standard forms (no ln2).

def kernel_exponential(r: np.ndarray, sigma_f: float, ell: float) -> np.ndarray:
    return (sigma_f ** 2) * np.exp(-r / (ell + 1e-12))

def kernel_gaussian(r: np.ndarray, sigma_f: float, ell: float) -> np.ndarray:
    q = r / (ell + 1e-12)
    return (sigma_f ** 2) * np.exp(-0.5 * (q * q))

KERNELS = {
    "exponential": kernel_exponential,
    "gaussian": kernel_gaussian,
}


# --------------------------- Gaussian Process ------------------------------ #

@dataclass
class GPParams:
    ell: float
    sigma_f: float
    sigma_n: float
    jitter: float
    kernel_name: str

class GaussianProcess:
    def __init__(self, kernel_name: str = "exponential", restarts: int = 8, seed: Optional[int] = None,
                 jitter0: float = 1e-8):
        if kernel_name not in KERNELS:
            raise ValueError(f"Unknown kernel '{kernel_name}'. Choices: {list(KERNELS.keys())}")
        self.kernel_name = kernel_name
        self.kernel = KERNELS[kernel_name]
        self.restarts = int(restarts)
        self.rng = np.random.default_rng(seed)
        self.jitter0 = float(jitter0)

        self.params_: Optional[GPParams] = None
        self.X_: Optional[np.ndarray] = None
        self.yc_: Optional[np.ndarray] = None
        self.mean_model_: Optional[MeanModel] = None
        self.L_: Optional[np.ndarray] = None
        self.alpha_: Optional[np.ndarray] = None
        self.nlml_: Optional[float] = None  # negative log marginal likelihood

    def set_mean_model(self, mean_model: MeanModel):
        self.mean_model_ = mean_model

    def _dist_X(self, X: np.ndarray) -> np.ndarray:
        return pairwise_distances(X, X)

    def _build_cov(self, rXX: np.ndarray, ell: float, sigma_f: float) -> np.ndarray:
        return self.kernel(rXX, sigma_f, ell)

    def _nlml_and_grad(self, log_params: np.ndarray, yc: np.ndarray, rXX: np.ndarray):
        n = yc.shape[0]
        ell, sigma_f, sigma_n = np.exp(log_params)

        K = self._build_cov(rXX, ell, sigma_f)
        K[np.diag_indices_from(K)] += (sigma_n ** 2)

        L, _ = safe_cholesky(K, jitter0=self.jitter0)
        alpha = cho_solve((L, True), yc)
        nlml = 0.5 * (yc.T @ alpha) + np.sum(np.log(np.diag(L))) + 0.5 * n * np.log(2.0 * np.pi)

        # Gradients w.r.t. log-params (standard forms)
        Kinv = cho_solve((L, True), np.eye(n))
        Q = np.outer(alpha, alpha) - Kinv

        K_cov = self._build_cov(rXX, ell, sigma_f)
        dK_dlogsf = 2.0 * K_cov

        if self.kernel_name == "exponential":
            dK_dlogell = K_cov * (rXX / (ell + 1e-12))
        elif self.kernel_name == "gaussian":
            dK_dlogell = K_cov * ((rXX ** 2) / ((ell + 1e-12) ** 2))
        else:
            raise RuntimeError("Unsupported kernel in gradient.")

        dK_dlogsn = 2.0 * (sigma_n ** 2) * np.eye(n)

        g_logell = 0.5 * np.sum(Q * dK_dlogell)
        g_logsf  = 0.5 * np.sum(Q * dK_dlogsf)
        g_logsn  = 0.5 * np.sum(Q * dK_dlogsn)

        grad = np.array([g_logell, g_logsf, g_logsn], dtype=float)
        return float(nlml), grad

    def fit(self, X: np.ndarray, y: np.ndarray, mean_model: MeanModel) -> None:
        self.X_ = X.copy()
        self.mean_model_ = mean_model
               # fit mean and center
        self.mean_model_.fit(X, y)
        m = self.mean_model_.mean(X)
        yc = y - m
        self.yc_ = yc

        rXX = self._dist_X(X)
        median_d = np.median(rXX[rXX > 0.0]) if np.any(rXX > 0.0) else 1.0
        std_y = np.std(yc) if np.std(yc) > 1e-12 else 1.0

        def sample_init():
            log_ell0 = np.log(median_d + 1e-6) + self.rng.uniform(-1.0, 1.0) * np.log(10.0)
            log_sf0  = np.log(std_y + 1e-6) + self.rng.uniform(-0.5, 0.5) * np.log(10.0)
            log_sn0  = np.log(max(std_y * 0.1, 1e-3)) + self.rng.uniform(-0.5, 0.5) * np.log(10.0)
            return np.array([log_ell0, log_sf0, log_sn0], dtype=float)

        best = None
        for _ in range(max(1, self.restarts)):
            x0 = sample_init()
            res = minimize(lambda z: self._nlml_and_grad(z, yc, rXX),
                           x0, method="L-BFGS-B", jac=True, options={"maxiter": 200})
            if (best is None) or (res.fun < best[0]):
                best = (float(res.fun), res)

        log_ell, log_sf, log_sn = best[1].x
        ell, sigma_f, sigma_n = np.exp([log_ell, log_sf, log_sn])

        K = self._build_cov(rXX, ell, sigma_f)
        K[np.diag_indices_from(K)] += (sigma_n ** 2)
        L, jitter_used = safe_cholesky(K, jitter0=self.jitter0)
        alpha = cho_solve((L, True), yc)

        self.params_ = GPParams(ell=ell, sigma_f=sigma_f, sigma_n=sigma_n,
                                jitter=jitter_used, kernel_name=self.kernel_name)
        self.L_ = L
        self.alpha_ = alpha
        self.nlml_ = float(best[0])

    def predict(self, Xs: np.ndarray, return_var: bool = False):
        if self.params_ is None or self.X_ is None or self.alpha_ is None or self.mean_model_ is None:
            raise RuntimeError("Model not fitted.")
        ell, sigma_f, sigma_n = self.params_.ell, self.params_.sigma_f, self.params_.sigma_n

        r_X_Xs = pairwise_distances(self.X_, Xs)
        Kxs = self.kernel(r_X_Xs, sigma_f, ell)

        m_star = self.mean_model_.mean(Xs)
        mu = m_star + Kxs.T @ self.alpha_

        if not return_var:
            return mu, None

        v = np.linalg.solve(self.L_, Kxs)
        kss_diag = np.full((Xs.shape[0],), (sigma_f ** 2) + (sigma_n ** 2), dtype=float)
        var = kss_diag - np.sum(v**2, axis=0)
        np.maximum(var, 1e-12, out=var)
        return mu, var


# --------------------------- Visualization helpers ------------------------- #

def build_grid_from_points(X: np.ndarray, n_div: int = 60, pad_ratio: float = 0.05):
    xmin, xmax = float(np.min(X[:, 0])), float(np.max(X[:, 0]))
    ymin, ymax = float(np.min(X[:, 1])), float(np.max(X[:, 1]))
    dx, dy = xmax - xmin, ymax - ymin
    xmin -= pad_ratio * (dx + 1e-9); xmax += pad_ratio * (dx + 1e-9)
    ymin -= pad_ratio * (dy + 1e-9); ymax += pad_ratio * (dy + 1e-9)
    xs = np.linspace(xmin, xmax, n_div); ys = np.linspace(ymin, ymax, n_div)
    Xg, Yg = np.meshgrid(xs, ys)
    grid = np.column_stack([Xg.ravel(), Yg.ravel()])
    return grid, Xg, Yg


def plot_maps_2x2_with_training(X_train: np.ndarray, y_train: np.ndarray,
                                Xg: np.ndarray, Yg: np.ndarray,
                                mu_grid: np.ndarray, mean_grid: np.ndarray, std_grid: np.ndarray,
                                out_path: str,
                                kernel_name: str, mean_name: str):
    fig = plt.figure(figsize=(12, 10))
    axes = [fig.add_subplot(2,2,i+1) for i in range(4)]

    # Training
    ax = axes[0]
    sc = ax.scatter(X_train[:,0], X_train[:,1], s=40, c=y_train)
    ax.set_title("Training data"); ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]"); ax.set_aspect('equal'); ax.grid(False)
    cbar = plt.colorbar(sc, ax=ax); cbar.set_label("Prx [dBm]")

    # GP mean
    ax = axes[1]
    Z = mu_grid.reshape(Xg.shape)
    im = ax.pcolormesh(Xg, Yg, Z, shading='auto')
    ax.set_title(f"GP Mean ({kernel_name}, mean={mean_name})"); ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]"); ax.set_aspect('equal'); ax.grid(False)
    cbar = plt.colorbar(im, ax=ax); cbar.set_label("Estimated Prx [dBm]")

    # Mean-only
    ax = axes[2]
    Z = mean_grid.reshape(Xg.shape)
    im = ax.pcolormesh(Xg, Yg, Z, shading='auto')
    ax.set_title(f"Mean-only (mean={mean_name})"); ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]"); ax.set_aspect('equal'); ax.grid(False)
    cbar = plt.colorbar(im, ax=ax); cbar.set_label("Mean Function [dBm]")

    # Predictive std
    ax = axes[3]
    Z = std_grid.reshape(Xg.shape)
    im = ax.pcolormesh(Xg, Yg, Z, shading='auto')
    ax.set_title("Predictive std [dB]"); ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]"); ax.set_aspect('equal'); ax.grid(False)
    cbar = plt.colorbar(im, ax=ax); cbar.set_label("predictive std [dB]")

    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", dpi=150)
    plt.close(fig)


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


# ------------------------------- Demo mode --------------------------------- #

def synthesize_dataset(n: int, area_len: float,
                       ell_true: float, sigma_f_true: float, sigma_n_true: float,
                       tx: Tuple[float, float], eta: float, beta0: float,
                       seed: Optional[int] = None):
    """Use exponential kernel (standard exp(-r/ℓ)) for synthetic shadowing."""
    rng = np.random.default_rng(seed)
    X = rng.uniform(0.0, area_len, size=(n, 2))
    rXX = pairwise_distances(X, X)
    K = kernel_exponential(rXX, sigma_f_true, ell_true)
    K[np.diag_indices_from(K)] += (sigma_n_true ** 2)
    z = rng.multivariate_normal(mean=np.zeros(X.shape[0]), cov=K)

    d0 = 1.0
    d = np.sqrt((X[:, 0] - tx[0]) ** 2 + (X[:, 1] - tx[1]) ** 2) + d0
    m = beta0 - 10.0 * eta * np.log10(d)
    y = m + z
    return X, y


# ------------------------------ Analyze mode -------------------------------- #

def load_csv_xy_prx(path: str):
    df = pd.read_csv(path)
    if not {"x", "y"}.issubset(df.columns):
        raise ValueError(f"CSV must contain 'x' and 'y' columns: {path}")
    X = df[["x", "y"]].to_numpy(dtype=float)
    y = df["prx_dbm"].to_numpy(dtype=float) if "prx_dbm" in df.columns else None
    return X, y


# ---------------------------------- Main ----------------------------------- #

def main():
    ap = argparse.ArgumentParser(description="Gaussian-Process-based Radio Map Construction")
    ap.add_argument("--mode", choices=["demo", "analyze"], default="demo", help="Operation mode")
    ap.add_argument("--kernel", choices=list(KERNELS.keys()), default="exponential", help="Estimation kernel")
    ap.add_argument("--mean", choices=["logdistance", "mean"], default="logdistance", help="Mean model")
    ap.add_argument("--restarts", type=int, default=8, help="Multi-start times for hyperparameter optimization")

    # Demo config (UI/CLI specify d_cor = ℓ/ln 2 [m]; we convert to ℓ = (ln 2) * d_cor)
    ap.add_argument("--demo-n", type=int, default=50)
    ap.add_argument("--area", type=float, default=200.0)
    ap.add_argument("--tx-x", type=float, default=0.0)
    ap.add_argument("--tx-y", type=float, default=100.0)
    ap.add_argument("--eta", type=float, default=3.0)
    ap.add_argument("--beta0", type=float, default=30.0)
    ap.add_argument("--dcor", type=float, default=20.0, help="True correlation distance d_cor = ℓ/ln 2 [m]")
    ap.add_argument("--sigma-f", type=float, default=8.0)      # [dB]
    ap.add_argument("--sigma-n", type=float, default=0.5)      # [dB]

    # Analyze config
    ap.add_argument("--train-csv", type=str)
    ap.add_argument("--test-csv", type=str)

    # TX estimation options (for logdistance mean)
    ap.add_argument("--estimate-tx", action="store_true")
    ap.add_argument("--tx-random-starts", type=int, default=3)

    # Grid & output
    ap.add_argument("--grid", type=int, default=60)
    ap.add_argument("--out-prefix", type=str, default="gp_radiomap")
    ap.add_argument("--seed", type=int, default=1)

    args = ap.parse_args()

    # Prepare mean model
    if args.mean == "logdistance":
        tx_y_default = 0.5 * args.area if args.tx_y is None else args.tx_y
        tx_tuple = (float(args.tx_x), float(tx_y_default))
        if args.mode == "analyze" and (not args.estimate_tx) and (args.tx_y is None):
            raise SystemExit("mean=logdistance requires --tx-x and --tx-y in analyze mode unless --estimate-tx is set.")
        mean_model = LogDistanceMean(
            tx=None if args.estimate_tx else tx_tuple,
            d0=1.0, estimate_tx=bool(args.estimate_tx),
            random_starts=args.tx_random_starts, seed=args.seed
        )
    else:
        mean_model = ConstantMean()

    gp = GaussianProcess(kernel_name=args.kernel, restarts=args.restarts, seed=args.seed)

    if args.mode == "demo":
        ell_true = float(np.log(2.0) * args.dcor)  # convert d_cor [m] -> ℓ [m]
        tx = (args.tx_x, 0.5 * args.area) if args.tx_y is None else (args.tx_x, args.tx_y)
        Xtr, ytr = synthesize_dataset(args.demo_n, args.area,
                                      ell_true, args.sigma_f, args.sigma_n,
                                      tx, args.eta, args.beta0, args.seed)
        gp.fit(Xtr, ytr, mean_model=mean_model)

        grid, Xg, Yg = build_grid_from_points(Xtr, n_div=args.grid)
        mu_grid, var_grid = gp.predict(grid, return_var=True)
        mean_grid = gp.mean_model_.mean(grid)
        std_grid  = np.sqrt(np.maximum(var_grid, 0.0))

        maps_2x2_path = f"{args.out_prefix}_maps_2x2.png"
        plot_maps_2x2_with_training(Xtr, ytr, Xg, Yg, mu_grid, mean_grid, std_grid,
                                    maps_2x2_path, args.kernel, args.mean)

        grid_df = pd.DataFrame({"x": grid[:,0], "y": grid[:,1],
                                "pred_prx_dbm": mu_grid,
                                "pred_var": var_grid,
                                "pred_std": std_grid})
        grid_csv = f"{args.out_prefix}_grid.csv"
        grid_df.to_csv(grid_csv, index=False)

        metrics = {"mode": "demo", "kernel": args.kernel, "mean": args.mean,
                   "true_dcor_m": float(args.dcor), "true_ell_m": float(ell_true),
                   "gp_params": dataclasses.asdict(gp.params_), "mean_params": gp.mean_model_.summary(),
                   "nll": gp.nlml_}
        with open(f"{args.out_prefix}_metrics.json", "w", encoding="utf-8") as f:
            import json; json.dump(metrics, f, ensure_ascii=False, indent=2)

        print("Saved:")
        print("  -", maps_2x2_path)
        print("  -", grid_csv)
        print("  -", f"{args.out_prefix}_metrics.json")

    else:  # analyze
        if args.train_csv is None:
            raise SystemExit("--train-csv is required in analyze mode.")
        Xtr, ytr = load_csv_xy_prx(args.train_csv)
        if ytr is None:
            raise SystemExit("Training CSV must include 'prx_dbm'.")

        if isinstance(mean_model, LogDistanceMean) and mean_model.estimate_tx and mean_model.bounds is None:
            xmin, xmax = float(np.min(Xtr[:,0])), float(np.max(Xtr[:,0]))
            ymin, ymax = float(np.min(Xtr[:,1])), float(np.max(Xtr[:,1]))
            pad_x = 0.05 * (xmax - xmin + 1e-9); pad_y = 0.05 * (ymax - ymin + 1e-9)
            mean_model.bounds = ((xmin - pad_x, xmax + pad_x), (ymin - pad_y, ymax + pad_y))

        gp.fit(Xtr, ytr, mean_model=mean_model)

        grid, Xg, Yg = build_grid_from_points(Xtr, n_div=args.grid)
        mu_grid, var_grid = gp.predict(grid, return_var=True)
        mean_grid = gp.mean_model_.mean(grid)
        std_grid  = np.sqrt(np.maximum(var_grid, 0.0))

        maps_2x2_path = f"{args.out_prefix}_maps_2x2.png"
        plot_maps_2x2_with_training(Xtr, ytr, Xg, Yg, mu_grid, mean_grid, std_grid,
                                    maps_2x2_path, args.kernel, args.mean)

        grid_df = pd.DataFrame({"x": grid[:,0], "y": grid[:,1],
                                "pred_prx_dbm": mu_grid,
                                "pred_var": var_grid,
                                "pred_std": std_grid})
        grid_csv = f"{args.out_prefix}_grid.csv"
        grid_df.to_csv(grid_csv, index=False)

        pred_csv_path = None
        metrics: Dict = {"mode": "analyze", "kernel": args.kernel, "mean": args.mean,
                         "gp_params": dataclasses.asdict(gp.params_) if gp.params_ else None,
                         "mean_params": gp.mean_model_.summary() if gp.mean_model_ else None,
                         "nll": gp.nlml_}
        if args.test_csv:
            Xte, yte = load_csv_xy_prx(args.test_csv)
            mu_te, var_te = gp.predict(Xte, return_var=True)
            out_df = pd.DataFrame({"x": Xte[:,0], "y": Xte[:,1],
                                   "pred_prx_dbm": mu_te,
                                   "pred_var": var_te,
                                   "pred_std": np.sqrt(np.maximum(var_te, 0.0))})
            if yte is not None:
                out_df["prx_dbm_true"] = yte
                out_df["error_db"] = out_df["pred_prx_dbm"] - out_df["prx_dbm_true"]
                metrics["rmse"] = rmse(out_df["prx_dbm_true"].to_numpy(), out_df["pred_prx_dbm"].to_numpy())
            pred_csv_path = f"{args.out_prefix}_pred.csv"
            out_df.to_csv(pred_csv_path, index=False)

        with open(f"{args.out_prefix}_metrics.json", "w", encoding="utf-8") as f:
            import json; json.dump(metrics, f, ensure_ascii=False, indent=2)

        print("Saved:")
        print("  -", maps_2x2_path)
        print("  -", f"{args.out_prefix}_grid.csv")
        if pred_csv_path:
            print("  -", pred_csv_path)
        print("  -", f"{args.out_prefix}_metrics.json")


if __name__ == "__main__":
    main()
