import pandas as pd
import numpy as np
from data_loader import df_model
from scipy.optimize import least_squares
from typing import Optional
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

def fit_statistical_model(df,
                         anchor_mode="benchmark",  # "benchmark" or "model"
                         # Benchmark anchoring parameters
                         anchor_benchmark=None,
                         anchor_difficulty=None,
                         anchor_slope=1.0,
                         # Model anchoring parameters
                         anchor_model1=None,
                         anchor_model1_capability=None,
                         anchor_model2=None,
                         anchor_model2_capability=None,
                         # Other parameters
                         slope_init=1.0,
                         regularization_strength=0.1,  # NEW: Add L2 regularization
                         df_model=df_model,
                         random_state: Optional[object] = None):
    """
    Fit a statistical model with two anchoring modes and L2 regularization.

    1. 'benchmark' mode: Anchor on a specific benchmark's difficulty and slope
       - anchor_benchmark: name of the benchmark to anchor
       - anchor_difficulty: fixed difficulty value for the anchor benchmark
       - anchor_slope: fixed slope value for the anchor benchmark

    2. 'model' mode: Anchor on two specific models' capabilities
       - anchor_model1: name of the first model to anchor
       - anchor_model1_capability: fixed capability value for the first model
       - anchor_model2: name of the second model to anchor
       - anchor_model2_capability: fixed capability value for the second model

    regularization_strength: L2 regularization strength (0 = no regularization, typical: 0.01-0.5)
    random_state: Optional seed (int) or numpy.random.Generator for reproducible initialization
    """
    
    # ------------------------------------------------------------
    # 1)  Mappings & data arrays
    # ------------------------------------------------------------
    # Check for invalid data
    if df["performance"].isna().any():
        raise ValueError("Performance data contains NaN values")
    if not np.all(np.isfinite(df["performance"].values)):
        raise ValueError("Performance data contains infinite values")
    if (df["performance"] < 0).any() or (df["performance"] > 1).any():
        print(f"Warning: Performance scores outside [0,1] range. Min: {df['performance'].min()}, Max: {df['performance'].max()}")
        # Clip to valid range
        df = df.copy()
        df["performance"] = df["performance"].clip(0.001, 0.999)
    
    valid_model_ids   = df["model_id"].unique()
    benchmark_ids     = df["benchmark_id"].unique()
    
    model_id_to_idx   = {m_id: i for i, m_id in enumerate(valid_model_ids)}
    bench_id_to_idx   = {b_id: i for i, b_id in enumerate(benchmark_ids)}
    
    num_models        = len(valid_model_ids)
    num_benchmarks    = len(benchmark_ids)
    
    model_idx_data    = np.array([model_id_to_idx[m] for m in df["model_id"]])
    bench_idx_data    = np.array([bench_id_to_idx[b] for b in df["benchmark_id"]])
    observed_scores   = df["performance"].values
    
    # ------------------------------------------------------------
    # 2)  Set up anchoring based on mode
    # ------------------------------------------------------------
    if anchor_mode == "benchmark":
        # Original benchmark anchoring logic
        if anchor_benchmark is None or anchor_difficulty is None:
            raise ValueError("For benchmark mode, must provide anchor_benchmark and anchor_difficulty")
            
        try:
            anchor_bench_id = df.loc[
                df["benchmark"] == anchor_benchmark, "benchmark_id"
            ].iloc[0]
        except IndexError:
            raise ValueError(f"Benchmark named '{anchor_benchmark}' not found in df")
        
        anchor_bench_idx = bench_id_to_idx[anchor_bench_id]
        anchor_model_indices = None
        
    elif anchor_mode == "model":
        # New model anchoring logic
        if any(x is None for x in [anchor_model1, anchor_model1_capability, 
                                   anchor_model2, anchor_model2_capability]):
            raise ValueError("For model mode, must provide all model anchoring parameters")
        
        # Find model IDs for the anchor models
        try:
            anchor_model1_id = df.loc[df["model"] == anchor_model1, "model_id"].iloc[0]
            anchor_model2_id = df.loc[df["model"] == anchor_model2, "model_id"].iloc[0]
        except IndexError as e:
            raise ValueError(f"One of the anchor models not found in df") from e
        
        anchor_model1_idx = model_id_to_idx[anchor_model1_id]
        anchor_model2_idx = model_id_to_idx[anchor_model2_id]
        
        if anchor_model1_idx == anchor_model2_idx:
            raise ValueError("Must specify two different models for anchoring")
        
        # Store indices in order (smaller first) for consistent parameter arrangement
        anchor_model_indices = tuple(sorted([anchor_model1_idx, anchor_model2_idx]))
        anchor_bench_idx = None
        
    else:
        raise ValueError(f"anchor_mode must be 'benchmark' or 'model', got '{anchor_mode}'")
    
    # ------------------------------------------------------------
    # 3)  Helpers
    # ------------------------------------------------------------
    def logistic(x: np.ndarray) -> np.ndarray:
        # Clip to prevent overflow
        x_clipped = np.clip(x, -500, 500)
        return 1.0 / (1.0 + np.exp(-x_clipped))
    
    def split_params(params: np.ndarray):
        """
        Break the flat parameter vector into C, D and α based on anchor mode.
        """
        if anchor_mode == "benchmark":
            # Original logic: all C and D are free, one α is fixed
            C = params[:num_models]
            D = params[num_models : num_models + num_benchmarks]
            alpha_free = params[num_models + num_benchmarks :]
            alpha = np.insert(alpha_free, anchor_bench_idx, anchor_slope)
            
        elif anchor_mode == "model":
            # New logic: two C values are fixed, all D and α are free
            C_free = params[:num_models - 2]
            D = params[num_models - 2 : num_models - 2 + num_benchmarks]
            alpha = params[num_models - 2 + num_benchmarks :]
            
            # Reconstruct full C vector with fixed values
            C = np.zeros(num_models)
            free_idx = 0
            for i in range(num_models):
                if i == anchor_model_indices[0]:
                    # Use the appropriate capability based on original order
                    if anchor_model1_idx < anchor_model2_idx:
                        C[i] = anchor_model1_capability
                    else:
                        C[i] = anchor_model2_capability
                elif i == anchor_model_indices[1]:
                    # Use the appropriate capability based on original order
                    if anchor_model1_idx < anchor_model2_idx:
                        C[i] = anchor_model2_capability
                    else:
                        C[i] = anchor_model1_capability
                else:
                    C[i] = C_free[free_idx]
                    free_idx += 1
        
        return C, D, alpha
    
    def residuals(params, model_idx, bench_idx, y):
        C, D, alpha = split_params(params)
        preds = logistic(alpha[bench_idx] * (C[model_idx] - D[bench_idx]))
        residuals = preds - y
        
        # Add L2 regularization
        if regularization_strength > 0:
            # Calculate regularization penalty on free parameters only
            if anchor_mode == "benchmark":
                # All C and D are free, one α is fixed
                # Add small epsilon to prevent division by zero
                reg_term = regularization_strength * (
                    np.sum(C**2) + 
                    np.sum(D**2) + 
                    np.sum(alpha[alpha != anchor_slope]**2)
                ) / (num_models + num_benchmarks + num_benchmarks - 1)
            else:  # model mode
                # Two C values are fixed, all D and α are free
                free_C_mask = np.ones(num_models, dtype=bool)
                free_C_mask[list(anchor_model_indices)] = False
                reg_term = regularization_strength * (
                    np.sum(C[free_C_mask]**2) + 
                    np.sum(D**2) + 
                    np.sum(alpha**2)
                ) / (num_models - 2 + num_benchmarks + num_benchmarks)
            
            # Add regularization as additional residuals (simpler approach)
            # Just append a single regularization term scaled appropriately
            reg_penalty = np.sqrt(reg_term) if reg_term > 0 else 0
            return np.append(residuals, reg_penalty)
        
        return residuals
    
    # ------------------------------------------------------------
    # 4)  Initial guesses (small random values to avoid numerical issues)
    # ------------------------------------------------------------
    # Use a local RNG to avoid mutating global numpy RNG state.
    # To preserve legacy behavior for notebooks that don't pass a seed,
    # replicate the old np.random.seed(42); np.random.randn(...) draws
    # by using a dedicated RandomState(42).
    legacy_rng = None
    rng = None
    if random_state is None:
        legacy_rng = np.random.RandomState(42)
    elif isinstance(random_state, (int, np.integer)):
        rng = np.random.default_rng(int(random_state))
    elif isinstance(random_state, np.random.Generator):
        rng = random_state
    else:
        rng = np.random.default_rng()
    
    if anchor_mode == "benchmark":
        # Original: C and D free, one α fixed
        if legacy_rng is not None:
            initial_C = legacy_rng.randn(num_models) * 0.1
            initial_D = legacy_rng.randn(num_benchmarks) * 0.1
        else:
            initial_C = rng.normal(0.0, 0.1, size=num_models)
            initial_D = rng.normal(0.0, 0.1, size=num_benchmarks)
        initial_alpha = np.full(num_benchmarks - 1, slope_init)
        initial_theta = np.concatenate([initial_C, initial_D, initial_alpha])
        
    elif anchor_mode == "model":
        # New: two C fixed, all D and α free
        if legacy_rng is not None:
            initial_C_free = legacy_rng.randn(num_models - 2) * 0.1
            initial_D      = legacy_rng.randn(num_benchmarks) * 0.1
        else:
            initial_C_free = rng.normal(0.0, 0.1, size=num_models - 2)
            initial_D      = rng.normal(0.0, 0.1, size=num_benchmarks)
        initial_alpha  = np.full(num_benchmarks, slope_init)
        initial_theta  = np.concatenate([initial_C_free, initial_D, initial_alpha])
    
    # ------------------------------------------------------------
    # 5)  Set bounds to prevent extreme values
    # ------------------------------------------------------------
    if anchor_mode == "benchmark":
        # Bounds: C in [-10, 10], D in [-10, 10], alpha in [0.1, 10]
        lower_bounds = np.concatenate([
            np.full(num_models, -10),
            np.full(num_benchmarks, -10),
            np.full(num_benchmarks - 1, 0.1)
        ])
        upper_bounds = np.concatenate([
            np.full(num_models, 10),
            np.full(num_benchmarks, 10),
            np.full(num_benchmarks - 1, 10)
        ])
    else:  # model mode
        lower_bounds = np.concatenate([
            np.full(num_models - 2, -10),
            np.full(num_benchmarks, -10),
            np.full(num_benchmarks, 0.1)
        ])
        upper_bounds = np.concatenate([
            np.full(num_models - 2, 10),
            np.full(num_benchmarks, 10),
            np.full(num_benchmarks, 10)
        ])
    
    # ------------------------------------------------------------
    # 6)  Fit with bounds
    # ------------------------------------------------------------
    result = least_squares(
        residuals,
        initial_theta,
        args=(model_idx_data, bench_idx_data, observed_scores),
        bounds=(lower_bounds, upper_bounds),  # Add bounds to prevent extreme values
        method="trf",
        verbose=1
    )
    
    # ------------------------------------------------------------
    # 7)  Recover full parameter vectors
    # ------------------------------------------------------------
    theta_hat = result.x
    
    if anchor_mode == "benchmark":
        # Original extraction logic
        C_hat          = theta_hat[:num_models]
        D_hat          = theta_hat[num_models : num_models + num_benchmarks]
        alpha_free_hat = theta_hat[num_models + num_benchmarks :]
        alpha_hat      = np.insert(alpha_free_hat, anchor_bench_idx, anchor_slope)
        
        # Shift to match anchor difficulty
        shift = D_hat[anchor_bench_idx] - anchor_difficulty
        C_hat -= shift
        D_hat -= shift
        
    elif anchor_mode == "model":
        # New extraction logic
        C_hat, D_hat, alpha_hat = split_params(theta_hat)
        # No shifting needed - model capabilities are already anchored
    
    # ------------------------------------------------------------
    # 8)  Pack tidy DataFrames for inspection / downstream use
    # ------------------------------------------------------------
    # ---- Model capabilities ----
    id_to_name = df.drop_duplicates("model_id").set_index("model_id")["model"].to_dict()
    
    model_cap_df = (
        pd.DataFrame(
            {
                "model_id": valid_model_ids,
                "estimated_capability": C_hat,
            }
        )
        .assign(model=lambda d: d["model_id"].map(id_to_name))
    )
    
    # Add anchoring information
    if anchor_mode == "model":
        model_cap_df["is_anchor"] = model_cap_df["model"].isin([anchor_model1, anchor_model2])
    else:
        model_cap_df["is_anchor"] = False
    
    if df_model is not None:
        model_cap_df = model_cap_df.merge(df_model, on="model", how="left")

    model_capabilities_df = model_cap_df.sort_values(
        "estimated_capability", ascending=False
    )
    
    # ---- Benchmark parameters ----
    benchmark_params_df = (
        pd.DataFrame(
            {
                "benchmark_id": benchmark_ids,
                "estimated_difficulty": D_hat,
                "estimated_slope": alpha_hat,
            }
        )
        .assign(benchmark_name=lambda d: d["benchmark_id"].map(dict(zip(
            df["benchmark_id"], df["benchmark"]
        ))))
        .sort_values("estimated_difficulty")
    )
    
    # Add anchoring information
    if anchor_mode == "benchmark":
        benchmark_params_df["is_anchor"] = benchmark_params_df["benchmark_name"] == anchor_benchmark
    else:
        benchmark_params_df["is_anchor"] = False
    
    bench_dates = (
        df
        .drop_duplicates("benchmark_id")[["benchmark_id", "benchmark_release_date"]]
    )
    benchmark_params_df = (
        benchmark_params_df
        .merge(bench_dates, on="benchmark_id", how="left")
    )
    
    return df, model_capabilities_df, benchmark_params_df


# ==========================================================================
# Multi-Dimensional Capability Model (PCA-extended)
# ==========================================================================
# Model: Performance_ij = logistic( Σ_d  α_dj * (C_di - D_dj) )
# where d indexes latent capability dimensions discovered by PCA.
# ==========================================================================

def build_performance_matrix(scores_df, min_models=12, min_benchmarks=8,
                             exclude_humans=True):
    """
    Build a (models × benchmarks) performance matrix from scores_df,
    filter for coverage, and impute missing values.

    Returns
    -------
    perf_imputed : pd.DataFrame   (models × benchmarks), fully populated
    perf_raw     : pd.DataFrame   (same shape, with NaNs for unobserved)
    """
    HUMAN_GROUPS = {
        "Human_Domain Expert", "Human_Committee of Domain Experts",
        "Human_Skilled Generalist", "Human_Committee of Skilled Generalists",
        "Human_Average Human", "Human_Committee of Average Humans",
        "Human_Top Performer", "Human_High School Competitor",
        "Human_High School Top Performer",
    }
    df = scores_df.copy()
    if exclude_humans:
        df = df[~df["model"].isin(HUMAN_GROUPS)]

    perf_matrix = df.pivot_table(
        index="model", columns="benchmark",
        values="performance", aggfunc="max"
    )

    # Filter for coverage
    valid_benchmarks = perf_matrix.columns[
        perf_matrix.notna().sum(axis=0) >= min_models
    ]
    perf_matrix = perf_matrix[valid_benchmarks]

    # Apply min_benchmarks filter only to AI models; keep human baselines regardless
    HUMAN_PREFIX = "Human_"
    is_human = perf_matrix.index.str.startswith(HUMAN_PREFIX)
    ai_valid = perf_matrix.index[
        (~is_human) & (perf_matrix.notna().sum(axis=1) >= min_benchmarks)
    ]
    human_valid = perf_matrix.index[is_human]
    valid_models = ai_valid.append(human_valid)
    perf_matrix = perf_matrix.loc[valid_models]

    perf_raw = perf_matrix.copy()

    # Impute missing values
    from sklearn.experimental import enable_iterative_imputer  # noqa
    from sklearn.impute import IterativeImputer

    imputer = IterativeImputer(max_iter=30, random_state=42,
                                min_value=0, max_value=1)
    values = imputer.fit_transform(perf_matrix)
    perf_imputed = pd.DataFrame(values, index=perf_matrix.index,
                                 columns=perf_matrix.columns).clip(0, 1)

    return perf_imputed, perf_raw


def run_pca_analysis(perf_imputed, n_components=None):
    """
    Run PCA on the standardized performance matrix.

    Parameters
    ----------
    perf_imputed : pd.DataFrame  (models × benchmarks)
    n_components : int or None   (None = full PCA, then use Kaiser to pick)

    Returns
    -------
    pca          : fitted PCA object
    pca_scores   : np.ndarray (n_models, n_components)
    scaler       : fitted StandardScaler
    k            : int, recommended number of components
    """
    scaler = StandardScaler()
    perf_scaled = scaler.fit_transform(perf_imputed)

    pca = PCA(n_components=n_components, random_state=42)
    pca_scores = pca.fit_transform(perf_scaled)

    # Kaiser criterion
    k = max(int(np.sum(pca.explained_variance_ > 1.0)), 2)
    k = min(k, 5)

    return pca, pca_scores, scaler, k


def fit_multidimensional_model(df, n_dims=3,
                                regularization_strength=0.1,
                                pca_init=None,
                                max_nfev=5000,
                                df_model=df_model):
    """
    Fit a multi-dimensional sigmoid capability model:

        Performance_ij = logistic( Σ_d  α_dj * (C_di - D_dj) )

    where:
        - C_di = model i's capability on dimension d
        - D_dj = benchmark j's difficulty on dimension d
        - α_dj = benchmark j's discrimination on dimension d

    Parameters
    ----------
    df : pd.DataFrame
        Must have columns: model_id, benchmark_id, model, benchmark, performance
    n_dims : int
        Number of latent capability dimensions
    regularization_strength : float
        L2 regularization strength
    pca_init : dict or None
        If provided, use PCA results to warm-start:
        {'C': array(n_models, n_dims), 'D': array(n_bench, n_dims),
         'alpha': array(n_bench, n_dims)}
    max_nfev : int
        Maximum number of function evaluations
    df_model : pd.DataFrame
        Model metadata for dates etc.

    Returns
    -------
    results : dict with keys:
        'model_capabilities'    : pd.DataFrame (model, C_dim1..C_dimk, date)
        'benchmark_params'      : pd.DataFrame (benchmark, D_dim1..D_dimk, α_dim1..α_dimk)
        'C_hat'                 : np.ndarray (n_models, n_dims)
        'D_hat'                 : np.ndarray (n_benchmarks, n_dims)
        'alpha_hat'             : np.ndarray (n_benchmarks, n_dims)
        'scipy_result'          : scipy OptimizeResult
        'r2'                    : float
        'rmse'                  : float
    """
    # Validate
    df = df.copy()
    df["performance"] = pd.to_numeric(df["performance"], errors="coerce")
    df = df.dropna(subset=["performance"])
    df["performance"] = df["performance"].clip(0.001, 0.999)

    valid_model_ids = df["model_id"].unique()
    benchmark_ids = df["benchmark_id"].unique()

    model_id_to_idx = {m: i for i, m in enumerate(valid_model_ids)}
    bench_id_to_idx = {b: i for i, b in enumerate(benchmark_ids)}

    num_models = len(valid_model_ids)
    num_benchmarks = len(benchmark_ids)
    n_obs = len(df)

    model_idx_data = np.array([model_id_to_idx[m] for m in df["model_id"]])
    bench_idx_data = np.array([bench_id_to_idx[b] for b in df["benchmark_id"]])
    observed = df["performance"].values

    print(f"Multi-D fit: {num_models} models × {num_benchmarks} benchmarks, "
          f"{n_dims} dims, {n_obs} observations")

    # Helpers
    def logistic(x):
        return 1.0 / (1.0 + np.exp(-np.clip(x, -500, 500)))

    # Parameter layout
    n_C = num_models * n_dims
    n_D = num_benchmarks * n_dims
    n_alpha = num_benchmarks * n_dims
    n_total = n_C + n_D + n_alpha

    def split_params(params):
        C = params[:n_C].reshape(num_models, n_dims)
        D = params[n_C:n_C + n_D].reshape(num_benchmarks, n_dims)
        alpha = params[n_C + n_D:].reshape(num_benchmarks, n_dims)
        return C, D, alpha

    def residuals(params):
        C, D, alpha = split_params(params)
        diff = C[model_idx_data] - D[bench_idx_data]      # (n_obs, n_dims)
        weighted = alpha[bench_idx_data] * diff             # (n_obs, n_dims)
        logit = weighted.sum(axis=1)                        # (n_obs,)
        preds = logistic(logit)
        res = preds - observed

        if regularization_strength > 0:
            reg = regularization_strength * (
                np.sum(C ** 2) + np.sum(D ** 2) + np.sum((alpha - 1.0) ** 2)
            ) / n_total
            return np.append(res, np.sqrt(max(reg, 0)))
        return res

    # Initialize
    rng = np.random.default_rng(42)

    if pca_init is not None:
        print("  Using PCA warm-start initialization")
        init_C = pca_init["C"][:num_models, :n_dims].flatten()
        init_D = pca_init["D"][:num_benchmarks, :n_dims].flatten()
        init_alpha = np.clip(
            pca_init["alpha"][:num_benchmarks, :n_dims], 0.1, 5.0
        ).flatten()
    else:
        init_C = rng.normal(0, 0.1, n_C)
        init_D = rng.normal(0, 0.1, n_D)
        init_alpha = np.ones(n_alpha)

    init_theta = np.concatenate([init_C, init_D, init_alpha])

    # Bounds
    lower = np.concatenate([
        np.full(n_C, -10), np.full(n_D, -10), np.full(n_alpha, 0.01)
    ])
    upper = np.concatenate([
        np.full(n_C, 10), np.full(n_D, 10), np.full(n_alpha, 10)
    ])

    # Fit
    result = least_squares(
        residuals, init_theta,
        bounds=(lower, upper),
        method="trf", verbose=1,
        max_nfev=max_nfev
    )

    C_hat, D_hat, alpha_hat = split_params(result.x)

    # Evaluate fit quality
    diff = C_hat[model_idx_data] - D_hat[bench_idx_data]
    weighted = alpha_hat[bench_idx_data] * diff
    preds = logistic(weighted.sum(axis=1))
    rmse = np.sqrt(np.mean((preds - observed) ** 2))
    ss_res = np.sum((preds - observed) ** 2)
    ss_tot = np.sum((observed - observed.mean()) ** 2)
    r2 = 1.0 - ss_res / ss_tot

    print(f"  Fit quality: R²={r2:.4f}, RMSE={rmse:.4f}")

    # Pack output DataFrames
    id_to_name = (df.drop_duplicates("model_id")
                    .set_index("model_id")["model"].to_dict())

    cap_data = {"model_id": valid_model_ids}
    for d in range(n_dims):
        cap_data[f"C_dim{d + 1}"] = C_hat[:, d]
    model_cap_df = pd.DataFrame(cap_data)
    model_cap_df["model"] = model_cap_df["model_id"].map(id_to_name)

    if df_model is not None:
        model_cap_df = model_cap_df.merge(df_model, on="model", how="left")

    bench_id_to_name = dict(zip(df["benchmark_id"], df["benchmark"]))
    bench_data = {"benchmark_id": benchmark_ids}
    for d in range(n_dims):
        bench_data[f"D_dim{d + 1}"] = D_hat[:, d]
        bench_data[f"alpha_dim{d + 1}"] = alpha_hat[:, d]
    bench_df = pd.DataFrame(bench_data)
    bench_df["benchmark"] = bench_df["benchmark_id"].map(bench_id_to_name)

    return {
        "model_capabilities": model_cap_df,
        "benchmark_params": bench_df,
        "C_hat": C_hat,
        "D_hat": D_hat,
        "alpha_hat": alpha_hat,
        "scipy_result": result,
        "r2": r2,
        "rmse": rmse,
        "n_dims": n_dims,
    }


def prepare_pca_initialization(perf_imputed, pca, pca_scores, scaler,
                                model_names, benchmark_names, n_dims):
    """
    Convert PCA results into initial values for the multi-dimensional
    sigmoid model. Used as pca_init argument to fit_multidimensional_model().

    Parameters
    ----------
    perf_imputed  : pd.DataFrame  (models × benchmarks)
    pca           : fitted PCA object
    pca_scores    : np.ndarray    (n_models, n_components)
    scaler        : fitted StandardScaler
    model_names   : list of model names
    benchmark_names : list of benchmark names
    n_dims        : int

    Returns
    -------
    dict with 'C', 'D', 'alpha' arrays
    """
    C_init = pca_scores[:, :n_dims]
    loadings = pca.components_[:n_dims].T  # (n_benchmarks, n_dims)

    # Difficulty: negative of mean-shifted loadings
    D_init = -loadings * 0.5

    # Alpha: absolute loadings as discrimination
    alpha_init = np.abs(loadings)
    alpha_init = np.clip(alpha_init, 0.1, 5.0)

    return {"C": C_init, "D": D_init, "alpha": alpha_init}


# def fit_statistical_model(df,
#                          anchor_mode="benchmark",  # "benchmark" or "model"
#                          # Benchmark anchoring parameters
#                          anchor_benchmark=None,
#                          anchor_difficulty=None, 
#                          anchor_slope=1.0,
#                          # Model anchoring parameters
#                          anchor_model1=None,
#                          anchor_model1_capability=None,
#                          anchor_model2=None,
#                          anchor_model2_capability=None,
#                          # Other parameters
#                          slope_init=1.0, # MODIFIED: Changed default from 0.05 to 1.0
#                          df_model=df_model): # Assuming df_model is provided or defined elsewhere
#     """
#     Fit a statistical model with two anchoring modes:
    
#     1. 'benchmark' mode: Anchor on a specific benchmark's difficulty and slope
#        - anchor_benchmark: name of the benchmark to anchor
#        - anchor_difficulty: fixed difficulty value for the anchor benchmark
#        - anchor_slope: fixed slope value for the anchor benchmark
    
#     2. 'model' mode: Anchor on two specific models' capabilities
#        - anchor_model1: name of the first model to anchor
#        - anchor_model1_capability: fixed capability value for the first model
#        - anchor_model2: name of the second model to anchor
#        - anchor_model2_capability: fixed capability value for the second model
#     """
    
#     # ------------------------------------------------------------
#     # 1)  Mappings & data arrays
#     # ------------------------------------------------------------
#     valid_model_ids   = df["model_id"].unique()
#     benchmark_ids     = df["benchmark_id"].unique()
    
#     model_id_to_idx   = {m_id: i for i, m_id in enumerate(valid_model_ids)}
#     bench_id_to_idx   = {b_id: i for i, b_id in enumerate(benchmark_ids)}
    
#     num_models        = len(valid_model_ids)
#     num_benchmarks    = len(benchmark_ids)
    
#     model_idx_data    = np.array([model_id_to_idx[m] for m in df["model_id"]])
#     bench_idx_data    = np.array([bench_id_to_idx[b] for b in df["benchmark_id"]])
#     observed_scores   = df["performance"].values
    
#     # ------------------------------------------------------------
#     # 2)  Set up anchoring based on mode
#     # ------------------------------------------------------------
#     if anchor_mode == "benchmark":
#         # Original benchmark anchoring logic
#         if anchor_benchmark is None or anchor_difficulty is None:
#             raise ValueError("For benchmark mode, must provide anchor_benchmark and anchor_difficulty")
            
#         try:
#             anchor_bench_id = df.loc[
#                 df["benchmark"] == anchor_benchmark, "benchmark_id"
#             ].iloc[0]
#         except IndexError:
#             raise ValueError(f"Benchmark named '{anchor_benchmark}' not found in df")
        
#         anchor_bench_idx = bench_id_to_idx[anchor_bench_id]
#         anchor_model_indices = None
        
#     elif anchor_mode == "model":
#         # New model anchoring logic
#         if any(x is None for x in [anchor_model1, anchor_model1_capability, 
#                                    anchor_model2, anchor_model2_capability]):
#             raise ValueError("For model mode, must provide all model anchoring parameters")
        
#         # Find model IDs for the anchor models
#         try:
#             anchor_model1_id = df.loc[df["model"] == anchor_model1, "model_id"].iloc[0]
#             anchor_model2_id = df.loc[df["model"] == anchor_model2, "model_id"].iloc[0]
#         except IndexError as e:
#             raise ValueError(f"One of the anchor models not found in df") from e
        
#         anchor_model1_idx = model_id_to_idx[anchor_model1_id]
#         anchor_model2_idx = model_id_to_idx[anchor_model2_id]
        
#         if anchor_model1_idx == anchor_model2_idx:
#             raise ValueError("Must specify two different models for anchoring")
        
#         # Store indices in order (smaller first) for consistent parameter arrangement
#         anchor_model_indices = tuple(sorted([anchor_model1_idx, anchor_model2_idx]))
#         anchor_bench_idx = None
        
#     else:
#         raise ValueError(f"anchor_mode must be 'benchmark' or 'model', got '{anchor_mode}'")
    
#     # ------------------------------------------------------------
#     # 3)  Helpers
#     # ------------------------------------------------------------
#     def logistic(x: np.ndarray) -> np.ndarray:
#         return 1.0 / (1.0 + np.exp(-x))
    
#     def split_params(params: np.ndarray):
#         """
#         Break the flat parameter vector into C, D and α based on anchor mode.
#         """
#         if anchor_mode == "benchmark":
#             # Original logic: all C and D are free, one α is fixed
#             C = params[:num_models]
#             D = params[num_models : num_models + num_benchmarks]
#             alpha_free = params[num_models + num_benchmarks :]
#             alpha = np.insert(alpha_free, anchor_bench_idx, anchor_slope)
            
#         elif anchor_mode == "model":
#             # New logic: two C values are fixed, all D and α are free
#             C_free = params[:num_models - 2]
#             D = params[num_models - 2 : num_models - 2 + num_benchmarks]
#             alpha = params[num_models - 2 + num_benchmarks :]
            
#             # Reconstruct full C vector with fixed values
#             C = np.zeros(num_models)
#             free_idx = 0
#             for i in range(num_models):
#                 if i == anchor_model_indices[0]:
#                     # Use the appropriate capability based on original order
#                     if anchor_model1_idx < anchor_model2_idx:
#                         C[i] = anchor_model1_capability
#                     else:
#                         C[i] = anchor_model2_capability
#                 elif i == anchor_model_indices[1]:
#                     # Use the appropriate capability based on original order
#                     if anchor_model1_idx < anchor_model2_idx:
#                         C[i] = anchor_model2_capability
#                     else:
#                         C[i] = anchor_model1_capability
#                 else:
#                     C[i] = C_free[free_idx]
#                     free_idx += 1
        
#         return C, D, alpha
    
#     def residuals(params, model_idx, bench_idx, y):
#         C, D, alpha = split_params(params)
#         preds = logistic(alpha[bench_idx] * (C[model_idx] - D[bench_idx]))
#         return preds - y
    
#     # ------------------------------------------------------------
#     # 4)  Initial guesses
#     # ------------------------------------------------------------
#     if anchor_mode == "benchmark":
#         # Original: C and D free, one α fixed
#         initial_C     = np.zeros(num_models)
#         initial_D     = np.zeros(num_benchmarks)
#         initial_alpha = np.full(num_benchmarks - 1, slope_init) # Will now use 1.0 by default
#         initial_theta = np.concatenate([initial_C, initial_D, initial_alpha])
        
#     elif anchor_mode == "model":
#         # New: two C fixed, all D and α free
#         initial_C_free = np.zeros(num_models - 2)
#         initial_D      = np.zeros(num_benchmarks)
#         initial_alpha  = np.full(num_benchmarks, slope_init) # Will now use 1.0 by default
#         initial_theta  = np.concatenate([initial_C_free, initial_D, initial_alpha])
    
#     # ------------------------------------------------------------
#     # 5)  Fit
#     # ------------------------------------------------------------
#     result = least_squares(
#         residuals,
#         initial_theta,
#         args=(model_idx_data, bench_idx_data, observed_scores),
#         method="trf",
#         verbose=1
#     )
    
#     # ------------------------------------------------------------
#     # 6)  Recover full parameter vectors
#     # ------------------------------------------------------------
#     theta_hat = result.x
    
#     if anchor_mode == "benchmark":
#         # Original extraction logic
#         C_hat          = theta_hat[:num_models]
#         D_hat          = theta_hat[num_models : num_models + num_benchmarks]
#         alpha_free_hat = theta_hat[num_models + num_benchmarks :]
#         alpha_hat      = np.insert(alpha_free_hat, anchor_bench_idx, anchor_slope)
        
#         # Shift to match anchor difficulty
#         shift = D_hat[anchor_bench_idx] - anchor_difficulty
#         C_hat -= shift
#         D_hat -= shift
        
#     elif anchor_mode == "model":
#         # New extraction logic
#         C_hat, D_hat, alpha_hat = split_params(theta_hat)
#         # No shifting needed - model capabilities are already anchored
    
#     # ------------------------------------------------------------
#     # 7)  Pack tidy DataFrames for inspection / downstream use
#     # ------------------------------------------------------------
#     # ---- Model capabilities ----
#     id_to_name = df.drop_duplicates("model_id").set_index("model_id")["model"].to_dict()
    
#     model_cap_df = (
#         pd.DataFrame(
#             {
#                 "model_id": valid_model_ids,
#                 "estimated_capability": C_hat,
#             }
#         )
#         .assign(model=lambda d: d["model_id"].map(id_to_name))
#     )
    
#     # Add anchoring information
#     if anchor_mode == "model":
#         model_cap_df["is_anchor"] = model_cap_df["model"].isin([anchor_model1, anchor_model2])
#     else:
#         model_cap_df["is_anchor"] = False
    
#     if df_model is not None:
#         model_cap_df = model_cap_df.merge(df_model, on="model", how="left")

#     model_capabilities_df = model_cap_df.sort_values(
#         "estimated_capability", ascending=False
#     )
    
#     # ---- Benchmark parameters ----
#     benchmark_params_df = (
#         pd.DataFrame(
#             {
#                 "benchmark_id": benchmark_ids,
#                 "estimated_difficulty": D_hat,
#                 "estimated_slope": alpha_hat,
#             }
#         )
#         .assign(benchmark_name=lambda d: d["benchmark_id"].map(dict(zip(
#             df["benchmark_id"], df["benchmark"]
#         ))))
#         .sort_values("estimated_difficulty")
#     )
    
#     # Add anchoring information
#     if anchor_mode == "benchmark":
#         benchmark_params_df["is_anchor"] = benchmark_params_df["benchmark_name"] == anchor_benchmark
#     else:
#         benchmark_params_df["is_anchor"] = False
    
#     bench_dates = (
#         df
#         .drop_duplicates("benchmark_id")[["benchmark_id", "benchmark_release_date"]]
#     )
#     benchmark_params_df = (
#         benchmark_params_df
#         .merge(bench_dates, on="benchmark_id", how="left")
#     )
    
#     return df, model_capabilities_df, benchmark_params_df

# def fit_statistical_model(df, anchor_benchmark, anchor_difficulty, anchor_slope, slope_init=0.05, df_model=df_model):
#   # ------------------------------------------------------------
#   # 1)  Mappings & data arrays
#   # ------------------------------------------------------------
# #   print("hello world")
#   valid_model_ids   = df["model_id"].unique()
#   benchmark_ids     = df["benchmark_id"].unique()

#   model_id_to_idx   = {m_id: i for i, m_id in enumerate(valid_model_ids)}
#   bench_id_to_idx   = {b_id: i for i, b_id in enumerate(benchmark_ids)}

#   num_models        = len(valid_model_ids)
#   num_benchmarks    = len(benchmark_ids)

#   model_idx_data    = np.array([model_id_to_idx[m] for m in df["model_id"]])
#   bench_idx_data    = np.array([bench_id_to_idx[b] for b in df["benchmark_id"]])
#   observed_scores   = df["performance"].values

#   # ------------------------------------------------------------
#   # 2)  Anchor benchmark
#   # ------------------------------------------------------------
#   try:
#       anchor_bench_id = df.loc[
#           df["benchmark"] == anchor_benchmark, "benchmark_id"
#       ].iloc[0]
#   except IndexError:
#       raise ValueError(f"Benchmark named “{anchor_benchmark}” not found in df")

#   anchor_idx = bench_id_to_idx[anchor_bench_id]      # 0-based position

#   # ------------------------------------------------------------
#   # 3)  Helpers
#   # ------------------------------------------------------------
#   def logistic(x: np.ndarray) -> np.ndarray:
#       return 1.0 / (1.0 + np.exp(-x))


#   def split_params(params: np.ndarray):
#       """
#       Break the flat parameter vector into C, D and full-length α,
#       with α_anchor hard-set to 1.
#       """
#       C = params[:num_models]
#       D = params[num_models : num_models + num_benchmarks]
#       alpha_free = params[num_models + num_benchmarks :]          # length = num_benchmarks − 1
#     #   alpha = np.insert(alpha_free, anchor_idx, 1.0)              # put the fixed 1 back in
#       alpha = np.insert(alpha_free, anchor_idx, anchor_slope)
#       return C, D, alpha


#   def residuals(params, model_idx, bench_idx, y):
#       C, D, alpha = split_params(params)
#       preds = logistic(alpha[bench_idx] * (C[model_idx] - D[bench_idx]))
#       return preds - y

#   # ------------------------------------------------------------
#   # 4)  Initial guesses  (note α vector is *one element shorter*)
#   # ------------------------------------------------------------
#   initial_C     = np.zeros(num_models)
#   initial_D     = np.zeros(num_benchmarks)
#   initial_alpha = np.full(num_benchmarks - 1, slope_init)
#   initial_theta = np.concatenate([initial_C, initial_D, initial_alpha])

#   # ------------------------------------------------------------
#   # 5)  Fit
#   # ------------------------------------------------------------
#   result = least_squares(
#       residuals,
#       initial_theta,
#       args=(model_idx_data, bench_idx_data, observed_scores),
#       method="trf",      # default; listed here for clarity
#       verbose=1
#   )

#   # ------------------------------------------------------------
#   # 6)  Recover full parameter vectors
#   # ------------------------------------------------------------
#   theta_hat      = result.x
#   C_hat          = theta_hat[:num_models]
#   D_hat          = theta_hat[num_models : num_models + num_benchmarks]
#   alpha_free_hat = theta_hat[num_models + num_benchmarks :]
#   alpha_hat      = np.insert(alpha_free_hat, anchor_idx, 1.0)
#   shift = D_hat[anchor_idx] - anchor_difficulty
#   C_hat -= shift
#   D_hat -= shift

#   # ------------------------------------------------------------
#   # 7)  Pack tidy DataFrames for inspection / downstream use
#   # ------------------------------------------------------------
#   # ---- Model capabilities ----
#   id_to_name = df.drop_duplicates("model_id").set_index("model_id")["model"].to_dict()

#   model_cap_df = (
#       pd.DataFrame(
#           {
#               "model_id": valid_model_ids,
#               "estimated_capability": C_hat,
#           }
#       )
#       .assign(model=lambda d: d["model_id"].map(id_to_name))
#   )
#   model_cap_df = model_cap_df.merge(df_model, on="model", how="left")
#   model_capabilities_df = model_cap_df.sort_values(
#       "estimated_capability", ascending=False
#   )

#   # ---- Benchmark parameters ----
#   benchmark_params_df = (
#       pd.DataFrame(
#           {
#               "benchmark_id": benchmark_ids,
#               "estimated_difficulty": D_hat,
#               "estimated_slope": alpha_hat,
#           }
#       )
#       .assign(benchmark_name=lambda d: d["benchmark_id"].map(dict(zip(
#           df["benchmark_id"], df["benchmark"]
#       ))))
#       .sort_values("estimated_difficulty")
#   )
#   bench_dates = (
#     df
#     .drop_duplicates("benchmark_id")[["benchmark_id", "benchmark_release_date"]]
#   )
#   benchmark_params_df = (
#     benchmark_params_df
#     .merge(bench_dates, on="benchmark_id", how="left")
#   )

# #   print(benchmark_params_df)
# #   print(bench_dates)

#   return df, model_capabilities_df, benchmark_params_df