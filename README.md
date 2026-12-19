# Algoritm
import time

import numpy as np

from scipy.linalg import cho_factor, cho_solve, svd

from scipy.stats import rankdata

 

 

def generate_smartgrid_data(H=40, T=730, seed=42):

    rng = np.random.default_rng(seed)

    t = np.arange(T, dtype=np.float64)

    dow = (t % 7).astype(int)

    is_wknd = (dow >= 5).astype(np.float64)

 

    seasonal = -10.5 * np.cos(2.0 * np.pi * (t - 15.0) / 365.0)

    ar_t = np.zeros(T, dtype=np.float64)

    for i in range(1, T):

        ar_t[i] = 0.65 * ar_t[i - 1] + rng.normal(0.0, 2.2)

    t_med = 11.5 + seasonal + ar_t

    diurnal = np.clip(

        7.5 + 3.0 * np.sin(2.0 * np.pi * (t - 100.0) / 365.0) + rng.normal(0.0, 1.8, T),

        2.5,

        16.0,

    )

    t_min = t_med - 0.5 * diurnal + rng.normal(0.0, 0.35, T)

    t_max = t_med + 0.5 * diurnal + rng.normal(0.0, 0.35, T)

    wind = np.clip(rng.gamma(2.5, 1.4, T), 0.3, 14.0)

    rh = np.clip(68.0 - 0.8 * seasonal + rng.normal(0.0, 11.0, T), 25.0, 98.0)

    solar = np.clip(

        165.0 + 115.0 * np.sin(2.0 * np.pi * (t - 80.0) / 365.0) + rng.normal(0.0, 35.0, T),

        15.0,

        360.0,

    )

    e_vapor = (rh / 100.0) * 6.105 * np.exp(17.27 * t_med / (237.7 + t_med))

    t_ap = t_med + 0.33 * e_vapor - 0.70 * wind - 4.0 + rng.normal(0.0, 0.25, T)

 

    hdd15 = np.maximum(0.0, 15.0 - t_med)

    hdd18 = np.maximum(0.0, 18.0 - t_med)

    hdd20 = np.maximum(0.0, 20.0 - t_med)

    hdd_ap18 = np.maximum(0.0, 18.0 - t_ap)

    cdd22 = np.maximum(0.0, t_med - 22.0)

    cdd25 = np.maximum(0.0, t_med - 25.0)

 

    quad_t = (t_med - 12.0) ** 2

    hdd_wind = hdd18 * wind

    t_rh = t_med * (rh / 100.0)

    hdd_wknd = hdd18 * is_wknd

 

    cols = [

        t_med, t_min, t_max, t_ap, wind, rh, solar,

        hdd15, hdd18, hdd20, hdd_ap18, cdd22, cdd25,

        quad_t, hdd_wind, t_rh, hdd_wknd,

        is_wknd,

    ]

    for k in range(1, 6):

        cols.append(np.sin(2.0 * np.pi * k * t / 365.0))

        cols.append(np.cos(2.0 * np.pi * k * t / 365.0))

    for k in range(1, 3):

        cols.append(np.sin(2.0 * np.pi * k * t / 7.0))

        cols.append(np.cos(2.0 * np.pi * k * t / 7.0))

 

    X_raw = np.column_stack(cols)

 

    area = rng.uniform(45.0, 165.0, H)

    occupants = rng.integers(1, 6, H)

    has_elec_heat = rng.random(H) < 0.65

    has_ac = rng.random(H) < 0.55

    sigma_h = 0.85 + 0.003 * area

 

    mu_h = 4.2 + 0.045 * area + 1.1 * occupants

    heat_coef = has_elec_heat * rng.uniform(0.35, 0.85, H) + (~has_elec_heat) * rng.uniform(0.05, 0.20, H)

    cool_coef = has_ac * rng.uniform(0.40, 1.05, H) + (~has_ac) * rng.uniform(0.02, 0.12, H)

    wind_coef = rng.uniform(0.008, 0.028, H)

    solar_coef = rng.uniform(-0.006, -0.001, H)

    wknd_coef = rng.uniform(0.6, 2.4, H)

    seas_sin_coef = rng.uniform(-0.8, 0.8, H)

    seas_cos_coef = rng.uniform(-0.8, 0.8, H)

 

    Y_norm = np.zeros((T, H), dtype=np.float64)

    for h in range(H):

        Y_norm[:, h] = (

            mu_h[h]

            + heat_coef[h] * hdd18

            + cool_coef[h] * cdd22

            + wind_coef[h] * hdd_wind

            + solar_coef[h] * solar

            + wknd_coef[h] * is_wknd

            + seas_sin_coef[h] * np.sin(2.0 * np.pi * t / 365.0)

            + seas_cos_coef[h] * np.cos(2.0 * np.pi * t / 365.0)

            + rng.normal(0.0, sigma_h[h], T)

        )

    Y_norm = np.maximum(Y_norm, 2.0)

 

    r_nr = np.clip(0.14 + 0.015 * rng.normal(0.0, 1.0, (T, H)) + 0.0015 * hdd18[:, None], 0.05, 0.55)

    c_cv = np.clip(0.48 + 0.045 * rng.normal(0.0, 1.0, (T, H)) + 0.01 * is_wknd[:, None], 0.18, 1.15)

    p_pr = np.clip(2.15 + 0.16 * rng.normal(0.0, 1.0, (T, H)) + 0.03 * is_wknd[:, None], 1.25, 4.80)

 

    Y = Y_norm.copy()

    labels = np.zeros((T, H), dtype=int)

    anom_types = np.zeros((T, H), dtype=int)

 

    for h in range(H):

        day = 5

        while day < T - 5:

            if rng.random() < 0.016:

                atype = int(rng.choice([1, 2, 3], p=[0.39, 0.31, 0.30]))

                dur = int(rng.integers(1, 5))

                end_day = min(day + dur, T)

                for d in range(day, end_day):

                    labels[d, h] = 1

                    anom_types[d, h] = atype

                    if atype == 1:

                        Y[d, h] += rng.uniform(2.6, 5.4)

                        r_nr[d, h] += rng.uniform(0.045, 0.095)

                        c_cv[d, h] -= rng.uniform(0.08, 0.16)

                        p_pr[d, h] -= rng.uniform(0.22, 0.45)

                    elif atype == 2:

                        Y[d, h] += rng.uniform(1.8, 4.2)

                        c_cv[d, h] += rng.uniform(0.11, 0.22)

                        p_pr[d, h] += rng.uniform(0.38, 0.78)

                    else:

                        Y[d, h] += rng.uniform(2.8, 6.2) + 0.12 * (hdd18[d] + cdd22[d])

                        r_nr[d, h] += rng.uniform(0.025, 0.060)

                day = end_day + int(rng.integers(6, 18))

            else:

                day += 1

 

    r_nr = np.clip(r_nr, 0.03, 0.80)

    c_cv = np.clip(c_cv, 0.08, 1.80)

    p_pr = np.clip(p_pr, 1.05, 6.50)

 

    return {

        "X_raw": X_raw,

        "Y": Y,

        "Y_norm": Y_norm,

        "labels": labels,

        "anom_types": anom_types,

        "r_nr": r_nr,

        "c_cv": c_cv,

        "p_pr": p_pr,

        "t_med": t_med,

        "hdd18": hdd18,

        "cdd22": cdd22,

        "sigma_h": sigma_h,

        "area": area,

        "occupants": occupants,

        "has_elec_heat": has_elec_heat,

        "has_ac": has_ac,

    }

 

 

def robust_stats(arr_tr):

    med = np.median(arr_tr, axis=0)

    mad = np.median(np.abs(arr_tr - med), axis=0)

    scale = np.maximum(1.4826 * mad, 1e-6)

    return med, scale

 

 

def solve_ridge_cholesky(X, Y, lam):

    d = X.shape[1]

    reg = np.full(d, lam, dtype=np.float64)

    reg[0] = 0.0

    A = X.T @ X + np.diag(reg)

    c, low = cho_factor(A, lower=True, check_finite=False)

    W = cho_solve((c, low), X.T @ Y, check_finite=False)

    L = np.tril(c)

    rec_err = float(np.linalg.norm(A - L @ L.T, "fro") / np.linalg.norm(A, "fro"))

    return W, A, rec_err

 

 

def fit_multi_ridge_cv(X_raw_tr, Y_tr, lam_grid, k_folds=5):

    mu1 = X_raw_tr.mean(axis=0)

    sig1 = X_raw_tr.std(axis=0)

    sig1 = np.where(sig1 < 1e-12, 1.0, sig1)

    X_std = (X_raw_tr - mu1) / sig1

    X1 = np.column_stack([np.ones(len(X_std), dtype=np.float64), X_std])

 

    n = len(X1)

    fold_size = n // k_folds

    cv_rmses = []

    for lam in lam_grid:

        errs = []

        for f in range(k_folds):

            val_start = f * fold_size

            val_end = (f + 1) * fold_size if f < k_folds - 1 else n

            mask_val = np.zeros(n, dtype=bool)

            mask_val[val_start:val_end] = True

            W_f, _, _ = solve_ridge_cholesky(X1[~mask_val], Y_tr[~mask_val], float(lam))

            pred = X1[mask_val] @ W_f

            errs.append(float(np.sqrt(np.mean((Y_tr[mask_val] - pred) ** 2))))

        cv_rmses.append(float(np.mean(errs)))

 

    best_idx = int(np.argmin(cv_rmses))

    best_lam = float(lam_grid[best_idx])

    t0 = time.perf_counter()

    W_star, A_star, rec_err = solve_ridge_cholesky(X1, Y_tr, best_lam)

    fit_ms = (time.perf_counter() - t0) * 1000.0

 

    E_tr = Y_tr - X1 @ W_star

    m_e, s_e = robust_stats(E_tr)

 

    return {

        "mu1": mu1,

        "sig1": sig1,

        "X1_tr": X1,

        "X_std_tr": X_std,

        "lam_star": best_lam,

        "cv_rmse": cv_rmses[best_idx],

        "W_star": W_star,

        "A_star": A_star,

        "rec_err": rec_err,

        "fit_ms": fit_ms,

        "m_e": m_e,

        "s_e": s_e,

    }

 

 

def causal_ma(arr, window):

    T = arr.shape[0]

    out = np.zeros_like(arr, dtype=np.float64)

    for t in range(T):

        start = max(0, t - window + 1)

        out[t] = arr[start:t + 1].mean(axis=0)

    return out

 

 

def build_stage2_features(z_res, z_nr, z_cv, z_pr, hdd18, cdd22):

    z_pos = np.maximum(0.0, z_res)

    z_ma3 = causal_ma(z_res, 3)

    z_ma7 = causal_ma(z_res, 7)

    z_lag1 = np.zeros_like(z_res, dtype=np.float64)

    z_lag1[1:] = z_res[:-1]

    z_nr_ma3 = causal_ma(z_nr, 3)

    z_cv_abs = np.abs(z_cv)

    z_pr_abs = np.abs(z_pr)

    therm_scale = ((hdd18 + cdd22) / 10.0)[:, None]

    z_therm = z_res * therm_scale

 

    return np.stack([

        z_res, z_pos, z_ma3, z_ma7, z_lag1,

        z_nr, z_nr_ma3, z_cv, z_cv_abs,

        z_pr, z_pr_abs, z_therm,

    ], axis=-1)

 

 

def stable_loss_grad(w, X, y, lam):

    u = X @ w

    u_clip = np.clip(u, -35.0, 35.0)

    p = 1.0 / (1.0 + np.exp(-u_clip))

    nll = np.sum(np.maximum(u, 0.0) - y * u + np.log1p(np.exp(-np.abs(u))))

    reg_term = 0.5 * lam * np.sum(w[1:] ** 2)

    loss = float(nll + reg_term)

    grad = X.T @ (p - y)

    grad[1:] += lam * w[1:]

    return loss, grad, p

 

 

def fit_logistic_irls(X, y, lam=1.0, tol=1e-10, c1=1e-4, beta=0.5, max_iter=30):

    d = X.shape[1]

    p_bar = float(np.clip(np.mean(y), 1e-6, 1.0 - 1e-6))

    w = np.zeros(d, dtype=np.float64)

    w[0] = np.log(p_bar / (1.0 - p_bar))

    reg_vec = np.full(d, lam, dtype=np.float64)

    reg_vec[0] = 0.0

    Gamma = np.diag(reg_vec)

 

    history = []

    rec_err_last = 0.0

    H_last = None

    t0 = time.perf_counter()

    for k in range(max_iter):

        loss, g, p = stable_loss_grad(w, X, y, lam)

        g_norm = float(np.linalg.norm(g))

        d_weights = np.maximum(p * (1.0 - p), 1e-12)

        H = (X * d_weights[:, None]).T @ X + Gamma

        cond_H = float(np.linalg.cond(H))

        H_last = H

 

        if g_norm < tol:

            history.append((k, loss, g_norm, cond_H, np.nan))

            break

 

        try:

            c, low = cho_factor(H, lower=True, check_finite=False)

        except np.linalg.LinAlgError:

            c, low = cho_factor(H + 1e-10 * np.eye(d), lower=True, check_finite=False)

        L = np.tril(c)

        rec_err_last = float(np.linalg.norm(H - L @ L.T, "fro") / np.linalg.norm(H, "fro"))

        dw = cho_solve((c, low), -g, check_finite=False)

 

        alpha = 1.0

        g_dot_dw = float(g @ dw)

        while alpha > 1e-8:

            loss_new, _, _ = stable_loss_grad(w + alpha * dw, X, y, lam)

            if loss_new <= loss + c1 * alpha * g_dot_dw:

                break

            alpha *= beta

        history.append((k, loss, g_norm, cond_H, alpha))

        w = w + alpha * dw

 

    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    return w, history, elapsed_ms, rec_err_last, H_last

 

 

def fit_logistic_gd(X, y, lam=1.0, max_iter=150):

    d = X.shape[1]

    p_bar = float(np.clip(np.mean(y), 1e-6, 1.0 - 1e-6))

    w = np.zeros(d, dtype=np.float64)

    w[0] = np.log(p_bar / (1.0 - p_bar))

 

    sv_max = float(np.linalg.svd(X, compute_uv=False)[0])

    L_lip = 0.25 * (sv_max ** 2) + lam

    eta = 1.0 / L_lip

 

    t0 = time.perf_counter()

    for _ in range(max_iter):

        _, g, _ = stable_loss_grad(w, X, y, lam)

        w = w - eta * g

    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    loss_f, g_f, _ = stable_loss_grad(w, X, y, lam)

    return w, float(loss_f), float(np.linalg.norm(g_f)), eta, elapsed_ms

 

 

def check_grad_fd(w, X, y, lam, eps=1e-6):

    _, g_ana, _ = stable_loss_grad(w, X, y, lam)

    g_fd = np.zeros_like(w, dtype=np.float64)

    for j in range(len(w)):

        wj_p = w.copy()

        wj_m = w.copy()

        wj_p[j] += eps

        wj_m[j] -= eps

        lp, _, _ = stable_loss_grad(wj_p, X, y, lam)

        lm, _, _ = stable_loss_grad(wj_m, X, y, lam)

        g_fd[j] = (lp - lm) / (2.0 * eps)

    return float(np.linalg.norm(g_ana - g_fd) / np.linalg.norm(g_ana))

 

 

def predict_proba(X, w):

    u = np.clip(X @ w, -35.0, 35.0)

    return 1.0 / (1.0 + np.exp(-u))

 

 

def hybrid_bayes_alert(X_raw_win, Y_win, r_nr_win, c_cv_win, p_pr_win, hdd18_win, cdd22_win, params, c_fp=4.0, c_fn=36.0):

    X1 = np.column_stack([np.ones(len(X_raw_win), dtype=np.float64), (X_raw_win - params["mu1"]) / params["sig1"]])

    Y_hat = X1 @ params["W_star"]

    E = Y_win - Y_hat

    z_res = (E - params["m_e"]) / params["s_e"]

    z_nr = (r_nr_win - params["m_nr"]) / params["s_nr"]

    z_cv = (c_cv_win - params["m_cv"]) / params["s_cv"]

    z_pr = (p_pr_win - params["m_pr"]) / params["s_pr"]

    feats = build_stage2_features(z_res, z_nr, z_cv, z_pr, hdd18_win, cdd22_win)

    X2_raw = feats.reshape(-1, 12)

    X2 = np.column_stack([np.ones(len(X2_raw), dtype=np.float64), (X2_raw - params["mu2"]) / params["sig2"]])

    probs = predict_proba(X2, params["w_star"]).reshape(Y_win.shape)

    tau_star = c_fp / (c_fp + c_fn)

    alerts = (probs >= tau_star).astype(int)

    return probs, alerts, Y_hat, z_res, z_nr

 

 

def roc_auc_score_np(y_true, y_score):

    y_true = np.asarray(y_true, dtype=int)

    pos = y_true == 1

    n_pos = int(pos.sum())

    n_neg = len(y_true) - n_pos

    if n_pos == 0 or n_neg == 0:

        return 0.5

    ranks = rankdata(y_score)

    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))

 

 

def pr_auc_score_np(y_true, y_score):

    y_true = np.asarray(y_true, dtype=int)

    y_score = np.asarray(y_score, dtype=np.float64)

    n_pos = int(y_true.sum())

    if n_pos == 0:

        return 0.0

    order = np.argsort(-y_score, kind="mergesort")

    y_sorted = y_true[order]

    s_sorted = y_score[order]

    distinct = np.where(np.diff(s_sorted) != 0)[0]

    thresh_idxs = np.r_[distinct, y_sorted.size - 1]

    tps = np.cumsum(y_sorted)[thresh_idxs]

    fps = (1 + thresh_idxs) - tps

    prec = tps / (tps + fps)

    rec = tps / n_pos

    rec_prev = np.r_[0.0, rec[:-1]]

    return float(np.sum((rec - rec_prev) * prec))

 

 

def eval_metrics(y_true, scores, y_pred, c_fp=4.0, c_fn=36.0, is_prob=True):

    y_true = np.asarray(y_true, dtype=int)

    y_pred = np.asarray(y_pred, dtype=int)

    fp = int(np.sum((y_pred == 1) & (y_true == 0)))

    fn = int(np.sum((y_pred == 0) & (y_true == 1)))

    tp = int(np.sum((y_pred == 1) & (y_true == 1)))

    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0

    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0

    f1 = 2.0 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0

    cost = c_fp * fp + c_fn * fn

    out = {

        "ROC": roc_auc_score_np(y_true, scores),

        "PR": pr_auc_score_np(y_true, scores),

        "Prec": prec,

        "Recall": rec,

        "F1": f1,

        "FP": fp,

        "FN": fn,

        "Cost": cost,

    }

    if is_prob:

        p = np.clip(scores, 1e-12, 1.0 - 1e-12)

        out["Brier"] = float(np.mean((p - y_true) ** 2))

        out["LogLoss"] = float(-np.mean(y_true * np.log(p) + (1 - y_true) * np.log(1 - p)))

    return out

 

 

def main():

    data = generate_smartgrid_data(H=40, T=730, seed=42)

    X_raw, Y, Y_norm = data["X_raw"], data["Y"], data["Y_norm"]

    labels, anom_types = data["labels"], data["anom_types"]

    r_nr, c_cv, p_pr = data["r_nr"], data["c_cv"], data["p_pr"]

    hdd18, cdd22, t_med = data["hdd18"], data["cdd22"], data["t_med"]

 

    T_tr_end = 480

    T_val_end = 605

    C_FP, C_FN = 4.0, 36.0

    tau_bayes = C_FP / (C_FP + C_FN)

 

    print(f"Panel: N={Y.size}, anomalii={labels.sum()} ({100.0 * labels.mean():.2f}%)")

    print(f"Normal mean={Y[labels == 0].mean():.2f}, std={Y[labels == 0].std():.2f}, Anom mean={Y[labels == 1].mean():.2f}")

    print(f"Antrenare={labels[:T_tr_end].sum()}, Validare={labels[T_tr_end:T_val_end].sum()}, Test={labels[T_val_end:].sum()}")

 

    X_raw_tr, Y_tr = X_raw[:T_tr_end], Y[:T_tr_end]

    lam_grid = np.logspace(-2.0, 3.5, 28)

    s1 = fit_multi_ridge_cv(X_raw_tr, Y_tr, lam_grid, k_folds=5)

 

    X1_all = np.column_stack([np.ones(len(X_raw), dtype=np.float64), (X_raw - s1["mu1"]) / s1["sig1"]])

    sv = svd(s1["X_std_tr"], compute_uv=False)

    W_ols, A_ols, _ = solve_ridge_cholesky(s1["X1_tr"], Y_tr, 0.0)

    cond_ols = float(np.linalg.cond(A_ols))

    cond_ridge = float(np.linalg.cond(s1["A_star"]))

 

    pred_ols_te = X1_all[T_val_end:] @ W_ols

    pred_ridge_te = X1_all[T_val_end:] @ s1["W_star"]

    Y_te = Y[T_val_end:]

    norm_mask_te = labels[T_val_end:] == 0

 

    rmse_ols_norm = float(np.sqrt(np.mean((Y_te[norm_mask_te] - pred_ols_te[norm_mask_te]) ** 2)))

    rmse_ridge_norm = float(np.sqrt(np.mean((Y_te[norm_mask_te] - pred_ridge_te[norm_mask_te]) ** 2)))

    rmse_ols_all = float(np.sqrt(np.mean((Y_te - pred_ols_te) ** 2)))

    rmse_ridge_all = float(np.sqrt(np.mean((Y_te - pred_ridge_te) ** 2)))

    mae_ridge_norm = float(np.mean(np.abs(Y_te[norm_mask_te] - pred_ridge_te[norm_mask_te])))

    ss_res = np.sum((Y_te[norm_mask_te] - pred_ridge_te[norm_mask_te]) ** 2)

    ss_tot = np.sum((Y_te[norm_mask_te] - Y_te[norm_mask_te].mean()) ** 2)

    r2_ridge_norm = float(1.0 - ss_res / ss_tot)

    noise_floor = float(np.sqrt(np.mean(data["sigma_h"] ** 2)))

 

    print(f"SVD: sigma1={sv[0]:.2f}, sigma32={sv[-1]:.4f}, raport={sv[0] / sv[-1]:.1f}")

    print(f"Ridge: lam*={s1['lam_star']:.2f}, CV_RMSE={s1['cv_rmse']:.4f}, fit_ms={s1['fit_ms']:.2f}, rec_err={s1['rec_err']:.2e}")

    print(f"Cond OLS={cond_ols:.1f}, Cond Ridge={cond_ridge:.1f}, factor={cond_ols / cond_ridge:.1f}x")

    print(f"||W_ols||_F={np.linalg.norm(W_ols[1:], 'fro'):.2f}, ||W_ridge||_F={np.linalg.norm(s1['W_star'][1:], 'fro'):.2f}")

    print(f"Test RMSE norm OLS={rmse_ols_norm:.4f}, Ridge={rmse_ridge_norm:.4f} (prag zgomot={noise_floor:.4f})")

    print(f"Test RMSE tot OLS={rmse_ols_all:.4f}, Ridge={rmse_ridge_all:.4f}, MAE={mae_ridge_norm:.4f}, R2={r2_ridge_norm:.4f}")

 

    E_all_ridge = Y - X1_all @ s1["W_star"]

    z_res = (E_all_ridge - s1["m_e"]) / s1["s_e"]

 

    E_tr_ols = Y_tr - s1["X1_tr"] @ W_ols

    m_e_ols, s_e_ols = robust_stats(E_tr_ols)

    z_res_ols = (Y - X1_all @ W_ols - m_e_ols) / s_e_ols

 

    m_nr, s_nr = robust_stats(r_nr[:T_tr_end])

    m_cv, s_cv = robust_stats(c_cv[:T_tr_end])

    m_pr, s_pr = robust_stats(p_pr[:T_tr_end])

    z_nr = (r_nr - m_nr) / s_nr

    z_cv = (c_cv - m_cv) / s_cv

    z_pr = (p_pr - m_pr) / s_pr

 

    feats_all = build_stage2_features(z_res, z_nr, z_cv, z_pr, hdd18, cdd22)

    X2_raw_tr = feats_all[:T_tr_end].reshape(-1, 12)

    X2_raw_val = feats_all[T_tr_end:T_val_end].reshape(-1, 12)

    X2_raw_te = feats_all[T_val_end:].reshape(-1, 12)

 

    mu2 = X2_raw_tr.mean(axis=0)

    sig2 = np.where(X2_raw_tr.std(axis=0) < 1e-12, 1.0, X2_raw_tr.std(axis=0))

    X2_tr = np.column_stack([np.ones(len(X2_raw_tr), dtype=np.float64), (X2_raw_tr - mu2) / sig2])

    X2_val = np.column_stack([np.ones(len(X2_raw_val), dtype=np.float64), (X2_raw_val - mu2) / sig2])

    X2_te = np.column_stack([np.ones(len(X2_raw_te), dtype=np.float64), (X2_raw_te - mu2) / sig2])

 

    y_tr = labels[:T_tr_end].ravel()

    y_val = labels[T_tr_end:T_val_end].ravel()

    y_te = labels[T_val_end:].ravel()

 

    lam_L = 1.0

    w_irls, hist, irls_ms, H_rec_err, H_final = fit_logistic_irls(X2_tr, y_tr, lam=lam_L)

    w_gd, gd_loss, gd_gnorm, gd_eta, gd_ms = fit_logistic_gd(X2_tr, y_tr, lam=lam_L, max_iter=150)

    grad_rel_err = check_grad_fd(np.zeros(13, dtype=np.float64), X2_tr, y_tr, lam=lam_L)

    h_eigs = np.linalg.eigvalsh(H_final)

 

    print(f"\nIRLS: iteratii={len(hist) - 1}, ms={irls_ms:.2f}, L*={hist[-1][1]:.6f}, ||g||={hist[-1][2]:.2e}, H_rec={H_rec_err:.2e}")

    for k, lv, gn, ch, al in hist:

        al_str = f"{al:.2f}" if not np.isnan(al) else "-"

        print(f"  k={k:2d} L={lv:11.6f} ||g||={gn:.2e} K2(H)={ch:6.2f} alpha={al_str}")

    print(f"Valori proprii H: [{h_eigs[0]:.2f}, {h_eigs[-1]:.2f}], eroarea gradient FD={grad_rel_err:.2e}")

    print(f"GD(150): ms={gd_ms:.2f}, L={gd_loss:.2f}, ||g||={gd_gnorm:.2e}, eta={gd_eta:.2e}")

 

    print("\nSensibilitate lambda_L (validare):")

    for lmb in [0.01, 0.10, 0.50, 1.00, 5.00, 10.00, 50.00]:

        wl, _, _, _, _ = fit_logistic_irls(X2_tr, y_tr, lam=lmb)

        pv = predict_proba(X2_val, wl)

        mv = eval_metrics(y_val, pv, (pv >= tau_bayes).astype(int), C_FP, C_FN, True)

        print(f"  lam={lmb:5.2f} LogLoss={mv['LogLoss']:.5f} Brier={mv['Brier']:.5f} PR={mv['PR']:.4f}")

 

    m_y, s_y = robust_stats(Y_tr)

    z_raw = (Y - m_y) / s_y

    feats_noridge = build_stage2_features(z_raw, z_nr, z_cv, z_pr, hdd18, cdd22)

    X2nr_tr_raw = feats_noridge[:T_tr_end].reshape(-1, 12)

    X2nr_te_raw = feats_noridge[T_val_end:].reshape(-1, 12)

    mu2nr = X2nr_tr_raw.mean(axis=0)

    sig2nr = np.where(X2nr_tr_raw.std(axis=0) < 1e-12, 1.0, X2nr_tr_raw.std(axis=0))

    X2nr_tr = np.column_stack([np.ones(len(X2nr_tr_raw), dtype=np.float64), (X2nr_tr_raw - mu2nr) / sig2nr])

    X2nr_te = np.column_stack([np.ones(len(X2nr_te_raw), dtype=np.float64), (X2nr_te_raw - mu2nr) / sig2nr])

    w_noridge, _, _, _, _ = fit_logistic_irls(X2nr_tr, y_tr, lam=lam_L)

 

    params = {

        "mu1": s1["mu1"],

        "sig1": s1["sig1"],

        "W_star": s1["W_star"],

        "m_e": s1["m_e"],

        "s_e": s1["s_e"],

        "m_nr": m_nr,

        "s_nr": s_nr,

        "m_cv": m_cv,

        "s_cv": s_cv,

        "m_pr": m_pr,

        "s_pr": s_pr,

        "mu2": mu2,

        "sig2": sig2,

        "w_star": w_irls,

    }

 

    hist_start = T_val_end - 7

    t_inf0 = time.perf_counter()

    p_win, alerts_win, yhat_win, zres_win, znr_win = hybrid_bayes_alert(

        X_raw[hist_start:],

        Y[hist_start:],

        r_nr[hist_start:],

        c_cv[hist_start:],

        p_pr[hist_start:],

        hdd18[hist_start:],

        cdd22[hist_start:],

        params,

        C_FP,

        C_FN,

    )

    inf_ms = (time.perf_counter() - t_inf0) * 1000.0

    p_irls_te = p_win[7:].ravel()

    pred_irls_10 = alerts_win[7:].ravel()

 

    p96 = float(np.percentile(Y_tr, 96))

    y_te_raw = Y_te.ravel()

    z_ols_te = z_res_ols[T_val_end:].ravel()

    z_ridge_te = z_res[T_val_end:].ravel()

    p_gd_te = predict_proba(X2_te, w_gd)

    p_noridge_te = predict_proba(X2nr_te, w_noridge)

 

    methods = [

        ("Fara sistem", np.zeros_like(y_te, dtype=np.float64), np.zeros_like(y_te), False),

        (f"Prag P96>{p96:.2f}", y_te_raw, (y_te_raw > p96).astype(int), False),

        ("Reziduu OLS z>2.2", z_ols_te, (z_ols_te > 2.2).astype(int), False),

        ("Reziduu Ridge z>2.2", z_ridge_te, (z_ridge_te > 2.2).astype(int), False),

        ("Log fara Ridge 0.10", p_noridge_te, (p_noridge_te >= tau_bayes).astype(int), True),

        ("Hibrid GD t=0.50", p_gd_te, (p_gd_te >= 0.50).astype(int), True),

        ("Hibrid IRLS t=0.50", p_irls_te, (p_irls_te >= 0.50).astype(int), True),

        ("Hibrid IRLS t=0.10", p_irls_te, pred_irls_10, True),

    ]

    print(f"\nEvaluare Test (inferenta={inf_ms:.3f} ms):")

    bayes_cost = 0.0

    nosys_cost = 0.0

    for name, sc, yp, ip in methods:

        m = eval_metrics(y_te, sc, yp, C_FP, C_FN, ip)

        if name == "Fara sistem":

            nosys_cost = m["Cost"]

        if name == "Hibrid IRLS t=0.10":

            bayes_cost = m["Cost"]

        extra = f" Brier={m['Brier']:.5f} LL={m['LogLoss']:.5f}" if ip else ""

        print(f"  {name:20s} ROC={m['ROC']:.4f} PR={m['PR']:.4f} P={m['Prec']:.4f} R={m['Recall']:.4f} F1={m['F1']:.4f} FP={m['FP']:3d} FN={m['FN']:3d} Cost={m['Cost']:6.0f}{extra}")

 

    at_te = anom_types[T_val_end:].ravel()

    pred_ridge_z = (z_ridge_te > 2.2).astype(int)

    pred_irls_50 = (p_irls_te >= 0.50).astype(int)

    print("\nRecall pe tip anomalie (Test):")

    for tp in [1, 2, 3]:

        mask = at_te == tp

        n_tp = int(mask.sum())

        ex_mean = float((Y_te - Y_norm[T_val_end:]).ravel()[mask].mean())

        print(f"  Tip {tp}: n={n_tp}, exces={ex_mean:.2f}, Ridge={pred_ridge_z[mask].sum()}/{n_tp}, IRLS50={pred_irls_50[mask].sum()}/{n_tp}, Bayes={pred_irls_10[mask].sum()}/{n_tp}")

 

    p_irls_val = predict_proba(X2_val, w_irls)

    taus = np.linspace(0.01, 0.90, 891)

    val_costs = [C_FP * np.sum((p_irls_val >= tt) & (y_val == 0)) + C_FN * np.sum((p_irls_val < tt) & (y_val == 1)) for tt in taus]

    te_costs = [C_FP * np.sum((p_irls_te >= tt) & (y_te == 0)) + C_FN * np.sum((p_irls_te < tt) & (y_te == 1)) for tt in taus]

    print(f"\nPrag optim empiric Validare={taus[int(np.argmin(val_costs))]:.3f} (cost={min(val_costs):.0f}), Test={taus[int(np.argmin(te_costs))]:.3f} (cost={min(te_costs):.0f})")

 

    feat_names = ["z_ht", "z_ht+", "MA3", "MA7", "z_lag1", "z_nr", "z_nr_MA3", "z_cv", "|z_cv|", "z_pr", "|z_pr|", "z_therm"]

    order = np.argsort(-np.abs(w_irls[1:]))

    print(f"\nCoeficienti (intercept={w_irls[0]:.4f}):")

    for rank, idx in enumerate(order, 1):

        print(f"  {rank:2d}. {feat_names[idx]:10s}: {w_irls[1 + idx]:+.4f}")

 

    h_idx = 23

    anom_days_h = np.where(labels[T_val_end:, h_idx] == 1)[0]

    cold_day_h = int(np.argmin(t_med[T_val_end:]))

    sample_days = sorted(set(list(anom_days_h[:4]) + [cold_day_h]))

    print(f"\nStudiu de caz Gospodaria #{h_idx + 1} (S={data['area'][h_idx]:.0f} m2, ocup={data['occupants'][h_idx]}):")

    for d_rel in sample_days:

        d_abs = T_val_end + d_rel + 1

        yhat = yhat_win[7 + d_rel, h_idx]

        yobs = Y_te[d_rel, h_idx]

        zr = zres_win[7 + d_rel, h_idx]

        zn = znr_win[7 + d_rel, h_idx]

        prb = p_win[7 + d_rel, h_idx]

        st = int(anom_types[T_val_end + d_rel, h_idx])

        dec = "Alerta" if prb >= tau_bayes else "Normal"

        print(f"  Zi {d_abs:3d}: T={t_med[T_val_end + d_rel]:5.1f} y={yobs:5.2f} yhat={yhat:5.2f} z_res={zr:5.2f} z_nr={zn:5.2f} p={prb:.4f} tip={st} dec={dec}")

 

    test_days = Y_te.shape[0]

    ann_factor = 365.0 / test_days

    print("\nImpact operational anualizat:")

    for n_h in [40, 1000, 10000]:

        scale = (n_h / 40.0) * ann_factor

        c_no = nosys_cost * scale

        c_hy = bayes_cost * scale

        sav = c_no - c_hy

        inf_per_day = (inf_ms / Y_te.size) * n_h

        print(f"  {n_h:5d} gospodarii: Fara={c_no:10.0f} EUR, Hibrid={c_hy:8.0f} EUR, Economie={sav:10.0f} EUR, inf/zi={inf_per_day:.3f} ms")

 

 

if __name__ == "__main__":

    main()

