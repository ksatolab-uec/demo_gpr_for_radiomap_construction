# -*- coding: utf-8 -*-
import json
from io import BytesIO
from dataclasses import asdict

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

import gp_radio_map as gp


st.set_page_config(page_title="GPR-based Radio Map (GPR)", layout="wide")
st.title("Gaussian Process Regression for Radio Map Construction")

with st.sidebar:
    st.markdown("### Run Mode")
    mode = st.radio("Mode", options=["Demo (Synthetic)", "Analyze (CSV)"], index=0)
    st.markdown("---")
    st.markdown("**Mean Function**")
    mean_choice = st.selectbox("Mean model", options=["logdistance", "mean"], index=0,
                               help="logdistance: log-distance path-loss model; mean: simple average of training y")
    st.markdown("**Kernel (Estimation, covariance)**")
    kernel_choice = st.selectbox("Kernel", options=list(gp.KERNELS.keys()), index=0,
                                 help="Estimation kernel (Demo generation uses exponential)")
    restarts = st.slider("Hyperparam Multi-starts", min_value=1, max_value=20, value=8, step=1,
                         help="Random initializations for L-BFGS-B (log marginal likelihood)")
    grid_res = st.slider("Map grid resolution (per axis)", min_value=20, max_value=150, value=60, step=5)
    seed = st.number_input("Random seed", min_value=0, max_value=10**6, value=1, step=1)

tabs = st.tabs(["1) Configure & Run", "2) Results & Download"])

if "result" not in st.session_state:
    st.session_state.result = None

def fig_to_buf(fig, fmt="png"):
    buf = BytesIO()
    fig.savefig(buf, format=fmt, dpi=150, bbox_inches="tight")
    buf.seek(0)
    return buf

# ---------- 2×2 Maps ----------
def make_maps_2x2_with_training(Xtr, ytr, Xg, Yg, mu_grid, mean_grid, std_grid, kernel_choice, mean_choice):
    fig = plt.figure(figsize=(12, 10))
    axes = [fig.add_subplot(2,2,i+1) for i in range(4)]

    # Training
    ax = axes[0]
    sc = ax.scatter(Xtr[:, 0], Xtr[:, 1], s=40, c=ytr)
    ax.set_title("Training data"); ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]"); ax.set_aspect('equal'); ax.grid(False)
    cbar = plt.colorbar(sc, ax=ax); cbar.set_label("Prx [dBm]")

    # GP mean
    ax = axes[1]
    Z = mu_grid.reshape(Xg.shape)
    im = ax.pcolormesh(Xg, Yg, Z, shading='auto')
    ax.set_title(f"GP Mean ({kernel_choice}, mean={mean_choice})"); ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]")
    ax.set_aspect('equal'); ax.grid(False)
    cbar = plt.colorbar(im, ax=ax); cbar.set_label("Estimated Prx [dBm]")

    # Mean-only
    ax = axes[2]
    Z = mean_grid.reshape(Xg.shape)
    im = ax.pcolormesh(Xg, Yg, Z, shading='auto')
    ax.set_title(f"Mean-only (mean={mean_choice})"); ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]")
    ax.set_aspect('equal'); ax.grid(False)
    cbar = plt.colorbar(im, ax=ax); cbar.set_label("Mean Function [dBm]")

    # Predictive std
    ax = axes[3]
    Z = std_grid.reshape(Xg.shape)
    im = ax.pcolormesh(Xg, Yg, Z, shading='auto')
    ax.set_title("Predictive std [dB]"); ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]")
    ax.set_aspect('equal'); ax.grid(False)
    cbar = plt.colorbar(im, ax=ax); cbar.set_label("predictive std [dB]")

    plt.tight_layout()
    return fig

# ---------- Characteristics ----------
def _r_max_from_training_bbox(Xtr):
    xmin, xmax = float(np.min(Xtr[:,0])), float(np.max(Xtr[:,0]))
    ymin, ymax = float(np.min(Xtr[:,1])), float(np.max(Xtr[:,1]))
    dx, dy = xmax - xmin, ymax - ymin
    return float(np.sqrt(dx*dx + dy*dy))

def make_kernel_curve_plot(kernel_name, r_max, est_sigma_f, est_ell, nll=None,
                           true_sigma_f=None, true_dcor_m=None):
    """
    Demo true kernel: exponential with standard form exp(-r/ℓ),
    where ℓ = (ln 2) * d_cor. For plotting we use ℓ_true computed from d_cor.
    """
    r = np.linspace(0.0, max(r_max, 1.0), 200)
    cov_est  = gp.KERNELS[kernel_name](r, est_sigma_f, est_ell)
    fig = plt.figure(figsize=(6.5, 4.5))
    ax = fig.add_subplot(1,1,1)
    ax.plot(r, cov_est, label="Estimated kernel", linewidth=2)
    if (true_sigma_f is not None) and (true_dcor_m is not None):
        ell_true = float(np.log(2.0) * true_dcor_m)
        cov_true = gp.KERNELS["exponential"](r, true_sigma_f, ell_true)
        ax.plot(r, cov_true, "--", label="True kernel (exp)")
    ax.set_title("Kernel characteristics: covariance vs distance r")
    ax.set_xlabel("r [m]"); ax.set_ylabel("C(r)")
    ax.grid(True, alpha=0.3); ax.legend()
    if nll is not None:
        ax.text(0.98, 0.02, f"NLL = {nll:.3f}", transform=ax.transAxes,
                ha="right", va="bottom", fontsize=10,
                bbox=dict(boxstyle="round", facecolor="white", alpha=0.7, lw=0.5))
    plt.tight_layout()
    return fig

def make_mean_curve_plot(d_max, mean_choice, est_summary,
                         true_beta0=None, true_eta=None, d0_true=1.0):
    d = np.linspace(0.0, max(d_max, 1.0), 200)
    # Estimated mean
    if mean_choice == "logdistance" and ("beta0" in est_summary) and ("eta" in est_summary):
        m_est = est_summary["beta0"] - 10.0 * est_summary["eta"] * np.log10(d + est_summary.get("d0", 1.0))
        est_label = "Estimated mean (log-distance)"
    else:
        mu = est_summary.get("mu", float("nan"))
        m_est = np.full_like(d, mu)
        est_label = "Estimated mean (constant)"
    fig = plt.figure(figsize=(6.5, 4.5))
    ax = fig.add_subplot(1,1,1)
    ax.plot(d, m_est, label=est_label, linewidth=2)
    # True mean (Demo)
    if (true_beta0 is not None) and (true_eta is not None):
        m_true = true_beta0 - 10.0 * true_eta * np.log10(d + d0_true)
        ax.plot(d, m_true, "--", label="True mean")
    ax.set_title("Mean characteristics: received power vs distance d")
    ax.set_xlabel("d [m]"); ax.set_ylabel("Prx [dBm]")
    ax.grid(True, alpha=0.3); ax.legend()
    plt.tight_layout()
    return fig

# ---------- Tab 1: Configure & Run ----------
with tabs[0]:
    st.header("1) Configure & Run")

    # Formulas via MathJax (no local LaTeX required)
    with st.expander("Show formulas (MathJax)"):
        st.markdown("**Data generation kernel (Demo)**")
        # st.latex(r"k_{\mathrm{true}}(r) = \sigma_f^2 \exp\!\left(- \frac{r}{\ell_{\mathrm{true}}}\right),\quad d_{\mathrm{cor}}=\frac{\ell_{\mathrm{true}}}{\ln 2},\ \ \ell_{\mathrm{true}}=(\ln 2)\,d_{\mathrm{cor}}")
        st.latex(r"k_{\mathrm{true}}(r) = \sigma_f^2 \exp\!\left(- \frac{r}{\ell_{\mathrm{true}}}\right),\quad d_{\mathrm{cor}}=\frac{\ell_{\mathrm{true}}}{\ln 2}")
        st.markdown("**Estimation kernel (Selected)**")
        if kernel_choice == "exponential":
            st.latex(r"k(r) = \sigma_f^2 \exp\!\left(-\frac{r}{\ell}\right)")
        else:
            st.latex(r"k(r) = \sigma_f^2 \exp\!\left(-\tfrac{1}{2}\left(\frac{r}{\ell}\right)^2\right)")
        st.markdown("**Mean function**")
        if mean_choice == "logdistance":
            st.latex(r"m(d) = \beta_0 - 10\,\eta \log_{10}(d + d_0)")
        else:
            st.latex(r"m(x) = \mu")

    if mean_choice == "logdistance":
        st.subheader("Mean: Log-distance settings")
        colA, colB, colC = st.columns([1,1,1])
        with colA:
            estimate_tx = st.checkbox("Estimate TX position from training data", value=False)
        with colB:
            tx_x = st.number_input("TX x [m]", value=0.0, step=1.0, format="%.3f")
        with colC:
            tx_y = st.number_input("TX y [m]", value=100.0, step=1.0, format="%.3f")
        tx_random_starts = st.slider("TX estimation: multi-starts", 0, 20, 3)
    else:
        estimate_tx = False
        tx_random_starts = 0
        tx_x, tx_y = None, None

    if mode.startswith("Demo"):
        st.subheader("Synthetic data (Demo) parameters")
        col1, col2, col3 = st.columns(3)
        with col1:
            demo_n = st.slider("Training sample size N", 10, 1000, 50, step=10)
            area = st.number_input("Square area length [m]", value=200.0, step=10.0)
        with col2:
            dcor_true = st.number_input("True correlation distance d_cor [m]", value=20.0, step=0.1, format="%.3f")
            sigma_f_true = st.number_input("True σ_f (shadowing [dB])", value=8.0, step=0.1)
        with col3:
            sigma_n_true = st.number_input("True σ_n (meas. noise [dB])", value=0.5, step=0.1)
            eta_true = st.number_input("True path-loss exponent η", value=3.0, step=0.1)
            beta0_true = st.number_input("True β0 [dB]", value=30.0, step=0.1)

        run_btn = st.button("▶ Run Demo", use_container_width=True)

        if run_btn:
            mean_model = (gp.LogDistanceMean(tx=None if estimate_tx else (float(tx_x), float(tx_y)),
                                             d0=1.0, estimate_tx=bool(estimate_tx),
                                             random_starts=int(tx_random_starts), seed=int(seed))
                          if mean_choice == "logdistance" else gp.ConstantMean())

            tx_demo = (0.0, 0.5 * area) if (tx_y is None) else (float(tx_x), float(tx_y))
            ell_true = float(np.log(2.0) * dcor_true)  # d_cor [m] -> ℓ [m]
            Xtr, ytr = gp.synthesize_dataset(
                n=int(demo_n), area_len=float(area),
                ell_true=ell_true, sigma_f_true=float(sigma_f_true), sigma_n_true=float(sigma_n_true),
                tx=tx_demo, eta=float(eta_true), beta0=float(beta0_true), seed=int(seed)
            )

            model = gp.GaussianProcess(kernel_name=kernel_choice, restarts=int(restarts), seed=int(seed))
            model.fit(Xtr, ytr, mean_model=mean_model)

            grid, Xg, Yg = gp.build_grid_from_points(Xtr, n_div=int(grid_res))
            mu_grid, var_grid = model.predict(grid, return_var=True)
            mean_grid = model.mean_model_.mean(grid)
            std_grid  = np.sqrt(np.maximum(var_grid, 0.0))

            fig_maps = make_maps_2x2_with_training(Xtr, ytr, Xg, Yg, mu_grid, mean_grid, std_grid,
                                                   kernel_choice, mean_choice)

            # Characteristics (true kernel exponential; compute using ℓ_true)
            r_max = _r_max_from_training_bbox(Xtr)
            fig_kernel = make_kernel_curve_plot(kernel_choice, r_max,
                                                est_sigma_f=model.params_.sigma_f, est_ell=model.params_.ell,
                                                nll=model.nlml_,
                                                true_sigma_f=float(sigma_f_true), true_dcor_m=float(dcor_true))
            fig_mean = make_mean_curve_plot(r_max, mean_choice, model.mean_model_.summary(),
                                            true_beta0=float(beta0_true), true_eta=float(eta_true), d0_true=1.0)

            st.session_state.result = {
                "figure_maps": fig_to_buf(fig_maps),
                "figure_kernel": fig_to_buf(fig_kernel),
                "figure_mean": fig_to_buf(fig_mean),
                "grid_csv": pd.DataFrame({"x": grid[:,0], "y": grid[:,1], "pred_prx_dbm": mu_grid,
                                          "pred_var": var_grid, "pred_std": std_grid}).to_csv(index=False).encode("utf-8"),
                "metrics_json": json.dumps({
                    "mode": "demo", "kernel": kernel_choice, "mean": mean_choice,
                    "true_dcor_m": float(dcor_true), "true_ell_m": float(ell_true),
                    "gp_params": asdict(model.params_), "mean_params": model.mean_model_.summary(),
                    "nll": model.nlml_
                }, ensure_ascii=False, indent=2).encode("utf-8"),
                "pred_csv": None, "df_pred_head": None, "rmse": None
            }
            st.success("Demo finished. See the 'Results & Download' tab.")

    else:  # Analyze
        st.subheader("Analysis (CSV) settings")
        st.markdown("**Training CSV (required)** → columns: `x, y, prx_dbm`")
        train_file = st.file_uploader("Upload training CSV", type=["csv"], key="train_csv")
        st.markdown("**Test CSV (optional)** → columns: `x, y[, prx_dbm]` (RMSE computed if ground-truth available)")
        test_file = st.file_uploader("Upload test CSV", type=["csv"], key="test_csv")

        run_btn = st.button("▶ Run Analysis", use_container_width=True)

        if run_btn:
            if not train_file:
                st.error("Training CSV is required.")
            else:
                df_tr = pd.read_csv(train_file)
                if not {"x","y","prx_dbm"}.issubset(df_tr.columns):
                    st.error("Training CSV must have columns: x, y, prx_dbm.")
                else:
                    Xtr = df_tr[["x","y"]].to_numpy(dtype=float)
                    ytr = df_tr["prx_dbm"].to_numpy(dtype=float)

                    if mean_choice == "logdistance":
                        mean_model = gp.LogDistanceMean(tx=None if estimate_tx else (float(tx_x), float(tx_y)),
                                                        d0=1.0, estimate_tx=bool(estimate_tx),
                                                        random_starts=int(tx_random_starts), seed=int(seed))
                        if mean_model.estimate_tx and mean_model.bounds is None:
                            xmin, xmax = float(np.min(Xtr[:,0])), float(np.max(Xtr[:,0]))
                            ymin, ymax = float(np.min(Xtr[:,1])), float(np.max(Xtr[:,1]))
                            pad_x = 0.05 * (xmax - xmin + 1e-9); pad_y = 0.05 * (ymax - ymin + 1e-9)
                            mean_model.bounds = ((xmin - pad_x, xmax + pad_x), (ymin - pad_y, ymax + pad_y))
                    else:
                        mean_model = gp.ConstantMean()

                    model = gp.GaussianProcess(kernel_name=kernel_choice, restarts=int(restarts), seed=int(seed))
                    model.fit(Xtr, ytr, mean_model=mean_model)

                    grid, Xg, Yg = gp.build_grid_from_points(Xtr, n_div=int(grid_res))
                    mu_grid, var_grid = model.predict(grid, return_var=True)
                    mean_grid = model.mean_model_.mean(grid)
                    std_grid  = np.sqrt(np.maximum(var_grid, 0.0))

                    fig_maps = make_maps_2x2_with_training(Xtr, ytr, Xg, Yg, mu_grid, mean_grid, std_grid,
                                                           kernel_choice, mean_choice)

                    # Characteristics (no ground-truth in Analyze)
                    r_max = _r_max_from_training_bbox(Xtr)
                    fig_kernel = make_kernel_curve_plot(kernel_choice, r_max,
                                                        est_sigma_f=model.params_.sigma_f, est_ell=model.params_.ell,
                                                        nll=model.nlml_, true_sigma_f=None, true_dcor_m=None)
                    fig_mean = make_mean_curve_plot(r_max, mean_choice, model.mean_model_.summary(),
                                                    true_beta0=None, true_eta=None, d0_true=1.0)

                    pred_csv_bytes = None
                    df_pred_head = None
                    rmse_val = None
                    if test_file is not None:
                        df_te = pd.read_csv(test_file)
                        if not {"x","y"}.issubset(df_te.columns):
                            st.warning("Test CSV must have columns: x, y[, prx_dbm]. RMSE will not be computed.")
                        else:
                            Xte = df_te[["x","y"]].to_numpy(dtype=float)
                            mu_te, var_te = model.predict(Xte, return_var=True)
                            out_df = pd.DataFrame({"x": Xte[:,0], "y": Xte[:,1], "pred_prx_dbm": mu_te,
                                                   "pred_var": var_te, "pred_std": np.sqrt(np.maximum(var_te, 0.0))})
                            if "prx_dbm" in df_te.columns:
                                out_df["prx_dbm_true"] = df_te["prx_dbm"].to_numpy(dtype=float)
                                out_df["error_db"] = out_df["pred_prx_dbm"] - out_df["prx_dbm_true"]
                                rmse_val = gp.rmse(out_df["prx_dbm_true"].to_numpy(), out_df["pred_prx_dbm"].to_numpy())
                            pred_csv_bytes = out_df.to_csv(index=False).encode("utf-8")
                            df_pred_head = out_df.head(20)

                    st.session_state.result = {
                        "figure_maps": fig_to_buf(fig_maps),
                        "figure_kernel": fig_to_buf(fig_kernel),
                        "figure_mean": fig_to_buf(fig_mean),
                        "grid_csv": pd.DataFrame({"x": grid[:,0], "y": grid[:,1], "pred_prx_dbm": mu_grid,
                                                  "pred_var": var_grid, "pred_std": std_grid}).to_csv(index=False).encode("utf-8"),
                        "metrics_json": json.dumps({
                            "mode": "analyze", "kernel": kernel_choice, "mean": mean_choice,
                            "gp_params": asdict(model.params_) if model.params_ else None,
                            "mean_params": model.mean_model_.summary() if model.mean_model_ else None,
                            "nll": model.nlml_,
                            "rmse": None if rmse_val is None else float(rmse_val),
                        }, ensure_ascii=False, indent=2).encode("utf-8"),
                        "pred_csv": pred_csv_bytes, "df_pred_head": df_pred_head, "rmse": rmse_val
                    }
                    st.success("Analysis finished. See the 'Results & Download' tab.")

# ---------- Tab 2: Results & Download ----------
with tabs[1]:
    st.header("2) Results & Download")
    res = st.session_state.result
    if not res:
        st.info("Please run from the first tab.")
    else:
        st.subheader("Composite heatmaps (2×2)")
        st.image(res["figure_maps"])
        st.download_button("Download heatmaps (PNG)", data=res["figure_maps"],
                           file_name="maps_2x2.png", mime="image/png", use_container_width=True)

        st.markdown("---")
        st.subheader("Model characteristics")
        colA, colB = st.columns(2)
        with colA:
            st.markdown("**(a) Kernel: distance vs covariance**")
            st.image(res["figure_kernel"])
            st.download_button("Download kernel figure (PNG)", data=res["figure_kernel"],
                               file_name="kernel_characteristics.png", mime="image/png", use_container_width=True)
        with colB:
            st.markdown("**(b) Mean: distance vs Prx (dBm)**")
            st.image(res["figure_mean"])
            st.download_button("Download mean figure (PNG)", data=res["figure_mean"],
                               file_name="mean_characteristics.png", mime="image/png", use_container_width=True)

        st.markdown("---")
        st.subheader("Downloads")
        col1, col2 = st.columns([1,1])
        with col1:
            st.download_button("Download grid predictions (CSV)", data=res["grid_csv"], file_name="grid_pred.csv", mime="text/csv", use_container_width=True)
            st.download_button("Download metrics (JSON)", data=res["metrics_json"], file_name="metrics.json", mime="application/json", use_container_width=True)
        with col2:
            if res["pred_csv"] is not None:
                st.download_button("Download test predictions (CSV)", data=res["pred_csv"], file_name="test_pred.csv", mime="text/csv", use_container_width=True)
            if res.get("rmse") is not None:
                st.metric("RMSE [dB]", f"{res['rmse']:.3f}")
        if res.get("df_pred_head") is not None:
            st.subheader("Preview: test predictions (head 20)")
            st.dataframe(res["df_pred_head"])
