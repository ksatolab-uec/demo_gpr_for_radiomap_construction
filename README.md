# Gaussian Process Regression for Radio Map Construction

Demo for **radio map construction** using **Gaussian Process Regression (GPR)** with switchable kernels and mean models.  
Supports both **GUI (Streamlit)** and **CLI** modes, synthetic **demo** and **CSV-based analysis**.

![](./example.png)
---

## Contents

- **`app.py`** — Streamlit GUI:
  - Run synthetic **Demo** (data generated with exponential kernel).
  - Run **Analyze** on your CSVs (train/test).
- **`gp_radio_map.py`** — Core library & CLI:
  - Gaussian process with kernels (**exponential**, **gaussian**), mean models (**log-distance**, **constant**).
  - Hyperparameters learned via **log-marginal-likelihood** (L-BFGS-B) with **multi-start**.

---

## Requirements

- Python **3.9+**
- Packages:
  ```bash
  pip install streamlit numpy pandas scipy matplotlib
  ```

## How to Use (GUI Mode)
1. Place `app.py` and `gp_radio_map.py` in the same folder.

2. Launch:
```bash
streamlit run app.py
```
3. In the sidebar:
* Mode: Demo (Synthetic) or Analyze (CSV).
* Mean model: logdistance (log-distance path-loss) or mean (constant).
* Kernel: exponential or gaussian (estimation kernel).

4. Hyperparam Multi-starts, Map grid resolution, Random seed.

* Demo tab options:
* Shadowing scale $σ_f$ [dB], noise $σ_n$ [dB], path-loss $\eta$, intercept $\beta_0$, area & sample size.
* Mean settings (TX estimate toggle or fixed TX ($x$, $y$)).

5. Analyze tab:
* Upload Training CSV: `x, y, prx_dbm`.
* Upload Test CSV (optional):
  * With ground truth: `x, y, prx_dbm` → RMSE computed.
  * Without ground truth: `x, y` → predictions only.

6. Results & Download:
* Composite heatmaps PNG, kernel & mean figures PNG.
* Downloads: grid predictions CSV, test predictions CSV (if any), metrics JSON, RMSE display.


## How to Use (CLI Mode) - `gp_radio_map.py`
This code demonstrates a simulation-based radio map construction without any options.
```bash
python gp_radio_map.py
```

### CSV formats
* Training (required for analyze)
`x, y, prx_dbm`
* Test (optional)
  * With ground truth: `x, y, prx_dbm`
  * Without ground truth: `x, y`

### Demo Example (no CSV needed)
```bash
python gp_radio_map.py \
  --mode demo \
  --kernel exponential \
  --mean logdistance \
  --restarts 8 \
  --grid 80 \
  --seed 1 \
  --area 200 \
  --demo-n 200 \
  --dcor 20.0 \
  --sigma-f 8.0 \
  --sigma-n 0.5 \
  --eta 3.0 \
  --beta0 30.0 \
  --tx-x 0.0 --tx-y 100.0 \
  --out-prefix demo_run
```

### Analyze (CSV) Examples
Constant mean, Gaussian kernel:
```bash
python gp_radio_map.py \
  --mode analyze \
  --kernel gaussian \
  --mean mean \
  --restarts 10 \
  --grid 60 \
  --train-csv train.csv \
  --test-csv test.csv \
  --out-prefix analyze_mean_gauss
```

Log-distance mean with Tx location estimation:
```bash
python gp_radio_map.py \
  --mode analyze \
  --kernel exponential \
  --mean logdistance \
  --estimate-tx \
  --tx-random-starts 5 \
  --restarts 8 \
  --grid 80 \
  --train-csv train.csv \
  --out-prefix analyze_logdist_esttx
```

Log-distance mean with fixed TX (if not using --estimate-tx, you must provide Tx location):
```bash
python gp_radio_map.py \
  --mode analyze \
  --kernel exponential \
  --mean logdistance \
  --tx-x 0.0 --tx-y 100.0 \
  --restarts 8 \
  --grid 80 \
  --train-csv train.csv \
  --test-csv test.csv \
  --out-prefix analyze_logdist_fixedtx
```

## Notes
* Kernels (estimation):
  * Exponential: $k(r)=σ_f^2·\exp(-r/ℓ)$
  * Gaussian: $k(r)=σ_f^2 \exp(-0.5·(r/ℓ)^2)$
  * Demo data are generated with the exponential kernel.

* Correlation distance uses $d_\mathrm{cor} = ℓ / \mathrm{ln} 2$ (meters). The code converts it to $ℓ = (\mathrm{ln} 2) * d_\mathrm{cor}$.

* Predictive uncertainty is reported as predictive std (and variance in CSV), and visualized as Predictive std heatmap.
