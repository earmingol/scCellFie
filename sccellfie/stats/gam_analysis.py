import math
import warnings
import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.preprocessing import LabelEncoder
from statsmodels.stats.multitest import multipletests
from tqdm import tqdm

from sccellfie.expression.aggregation import agg_expression_cells
from sccellfie.preprocessing.matrix_utils import get_matrix_gene_expression


def generate_pseudobulks(adata, cell_type_key, n_pseudobulks=5, cells_per_bulk=1000,
                         layer=None, use_raw=False, genes=None, agg_func='trimean',
                         continuous_key=None, random_seed=None, sample_key=None, min_cells=10,
                         n_position_bins=None):
    """
    Generates pseudo-bulk samples from single-cell data. Each pseudo-bulk
    represents a group of cells from the same cell type.

    Parameters
    ----------
    adata : AnnData
        An AnnData object containing the single-cell expression data.

    cell_type_key : str
        The key in adata.obs that contains the cell type annotations.

    n_pseudobulks : int, optional (default: 5)
        The number of pseudo-bulk samples to generate for each cell type.
        Less will be generated if there are fewer cells than
        the n_pseudobulks * cells_per_bulk.

    cells_per_bulk : int, optional (default: 1000)
        The number of cells to include in each pseudo-bulk sample. Less
        will be used if there are fewer cells in the cell type.

    layer : str, optional (default: None)
        The name of the layer in adata to use for aggregation. If None,
        the main expression matrix adata.X is used.

    use_raw : bool, optional (default: False)
        Whether to use the data in adata.raw.X (True) or in adata.X (False).

    genes : list, optional (default: None)
        List of gene names to include in the pseudo-bulk samples. If None,
        all genes are included.

    agg_func : str, optional (default: 'trimean')
        The aggregation function to apply. Options are 'mean', 'median',
        '25p' (25th percentile), '75p' (75th percentile), 'trimean' (0.5*Q2 + 0.25(Q1+Q3)),
        and 'topmean' (computed among the top `top_percent`% of values).

    continuous_key : str, optional (default: None)
        The key in adata.obs that contains continuous values to include in the
        pseudo-bulk samples. If None, continuous values are not included. This
        is useful for trajectory analysis or other continuous annotations.

    random_seed : int, optional (default: None)
        Random seed for reproducible pseudo-bulk generation.

    sample_key : str, optional (default: None)
        The key in adata.obs with the sample/donor of each cell. If provided,
        one pseudo-bulk is generated per (cell type, sample) pair instead of
        random groups that pool cells from different samples, so pseudo-bulks
        are not pseudo-replicates of the same donor. ´n_pseudobulks´ is ignored
        and ´cells_per_bulk´ caps the number of cells per pseudo-bulk.

    min_cells : int, optional (default: 10)
        Only used with ´sample_key´. (Cell type, sample) pairs with fewer cells
        are skipped.

    n_position_bins : int, optional (default: None)
        Only used with ´continuous_key´. Cells are split into this many quantile
        bins of ´continuous_key´ (computed over all cells), and pseudo-bulks are
        built within each (cell type, bin) — or (cell type, sample, bin) with
        ´sample_key´ — so variation along a continuous trajectory is not averaged
        away (e.g. a trajectory within a single cell type). The bin is stored in
        the obs column 'position_bin'. If None, cells are not binned.

    Returns
    -------
    adata_pseudobulk : AnnData
        An AnnData object containing the pseudo-bulk samples. The expression
        values are aggregated across the cells in each pseudo-bulk. The obs
        DataFrame contains the cell type annotations, the sample (if ´sample_key´
        is provided) and the continuous values if provided.

    pseudobulk_ids : pandas.Series
        Pseudo-bulk assigned to each cell (NaN for cells not used).
    """
    # Generate pseudo-bulk assignments
    pseudobulk_ids = pd.Series(index=adata.obs.index, dtype=str)

    # Store continuous values for each pseudo-bulk if needed
    continuous_values = {}
    valid_pseudobulks = []  # Keep track of valid pseudobulks

    # Get available cells for each cell type
    available_cells = {ct: set(adata.obs.index[adata.obs[cell_type_key] == ct])
                       for ct in adata.obs[cell_type_key].unique()}

    # Create RNG instance for reproducibility
    rng = np.random.RandomState(random_seed)

    bins = None
    if n_position_bins is not None:
        if continuous_key is None:
            raise ValueError("`n_position_bins` requires `continuous_key`.")
        # Global quantile bins, so a trajectory inside one cell type keeps several positions
        bins = pd.qcut(adata.obs[continuous_key], q=n_position_bins, labels=False, duplicates='drop')
        available_cells = {(ct, b): set(idx) for (ct, b), idx in
                           adata.obs.groupby([adata.obs[cell_type_key], bins], observed=True).groups.items()}
    else:
        available_cells = {(ct, None): cells for ct, cells in available_cells.items()}

    sample_values = {}
    bin_values = {}
    if sample_key is not None:
        # One pseudo-bulk per (cell type, sample[, bin]): pooling samples makes pseudo-bulks pseudo-replicates
        keys = [adata.obs[cell_type_key], adata.obs[sample_key]] + ([bins] if bins is not None else [])
        groups = adata.obs.groupby(keys, observed=True).groups
        for key, idx in groups.items():
            cell_type, sample = key[0], key[1]
            if len(idx) < min_cells:
                continue
            idx = sorted(idx)
            if len(idx) > cells_per_bulk:
                idx = rng.choice(idx, size=cells_per_bulk, replace=False)
            bulk_id = f"{cell_type}_bulk_{sample}"
            if bins is not None:
                bulk_id += f"_bin{int(key[2])}"
                bin_values[bulk_id] = int(key[2])
            valid_pseudobulks.append(bulk_id)
            pseudobulk_ids.loc[idx] = bulk_id
            sample_values[bulk_id] = sample
            if continuous_key is not None:
                continuous_values[bulk_id] = adata.obs.loc[idx, continuous_key].mean()
        if not valid_pseudobulks:
            raise ValueError(f"No (cell type, sample) pair has at least {min_cells} cells.")

    for (cell_type, b), ct_cells in (available_cells.items() if sample_key is None else []):

        if len(ct_cells) < cells_per_bulk:
            print(f"Warning: Cell type {cell_type} has fewer than {cells_per_bulk} cells.")
            possible_pseudobulks = 1 # Only generate one pseudobulk for this cell type
        else:
            possible_pseudobulks = min(math.ceil(len(ct_cells) / cells_per_bulk), n_pseudobulks) # Respect the maximum allowed pseudobulks

        for i in range(possible_pseudobulks):
            bulk_id = f"{cell_type}_bulk_{i + 1}" if b is None else f"{cell_type}_bulk_bin{int(b)}_{i + 1}"
            valid_pseudobulks.append(bulk_id)
            if b is not None:
                bin_values[bulk_id] = int(b)

            # Select cells for this pseudo-bulk
            selected_cells = rng.choice(  # Using rng instead of np.random
                sorted(ct_cells),  # set order varies across Python runs (hash seed); sort so random_seed is reproducible
                size=min(cells_per_bulk, len(ct_cells)),  # Ensure we don't try to select more cells than available
                replace=False #len(ct_indices) < cells_per_bulk
            )

            pseudobulk_ids.loc[selected_cells] = bulk_id
            ct_cells.difference_update(selected_cells) # Remove selected cells from available cells for next pseudobulks

            # If continuous key is provided, calculate mean for these cells
            if continuous_key is not None:
                continuous_values[bulk_id] = adata.obs.loc[selected_cells, continuous_key].mean()

    # Create pseudo-bulk data
    assigned = ~pseudobulk_ids.isna()
    pseudobulk_data = agg_expression_cells(
        adata[assigned.values],  # Only use cells that were assigned to pseudobulks
        groupby=pseudobulk_ids[assigned],  # passed directly so the caller's obs is not modified
        layer=layer,
        gene_symbols=genes,
        agg_func=agg_func,
        use_raw=use_raw
    )

    # Extract cell types from pseudo-bulk IDs
    bulk_cell_types = pd.Series(index=pseudobulk_data.index, dtype=str)
    for idx in pseudobulk_data.index:
        bulk_cell_types[idx] = idx.split('_bulk_')[0]

    # Create the obs DataFrame for the pseudo-bulk AnnData
    obs_df = pd.DataFrame({cell_type_key: bulk_cell_types}, index=pseudobulk_data.index)
    if sample_key is not None:
        obs_df[sample_key] = pd.Series(sample_values)

    # Add continuous values if they were calculated
    if continuous_key is not None:
        obs_df[continuous_key] = pd.Series(continuous_values)
    if bins is not None:
        obs_df['position_bin'] = pd.Series(bin_values)

    # Create pseudo-bulk AnnData
    from anndata import AnnData
    adata_pseudobulk = AnnData(
        X=pseudobulk_data.values,
        obs=obs_df,
        var=pd.DataFrame(index=pseudobulk_data.columns)
    )

    return adata_pseudobulk, pseudobulk_ids


def fit_gam_model(adata, cell_type_key, cell_type_order=None, continuous_key=None, genes=None,
                  layer=None, use_raw=False, n_splines=10, spline_order=3, lam=0.6, normalize=False, use_pseudobulk=False, n_pseudobulks=5,
                  cells_per_bulk=1000, pseudobulk_agg='trimean', sample_key=None, min_cells=10,
                  n_position_bins=None, random_seed=None, **kwargs):
    """
    Fits Generalized Additive Models (GAMs) to single-cell data for each gene.

    Parameters
    ----------
    adata : AnnData
        An AnnData object containing the single-cell expression data.

    cell_type_key : str
        The key in adata.obs that contains the cell type annotations.

    cell_type_order : list, optional (default: None)
        The order in which to process cell types. If None, cell types are
        processed in alphabetical order. This is useful when you have a
        known biological order for the cell types.

    continuous_key : str, optional (default: None)
        The key in adata.obs that contains continuous values to include in the
        GAM models. If None, continuous values are not included. This is useful
        for trajectory analysis or other continuous annotations. The GAM uses the
        rank of these values as position, so fitted trends are on a rank scale.

    genes : list, optional (default: None)
        List of gene names to include in the GAM models. If None, all genes are included.

    layer : str, optional (default: None)
        The name of the layer in adata to use for aggregation. If None,
        the main expression matrix adata.X is used.

    use_raw : bool, optional (default: False)
        Whether to use the data in adata.raw.X (True) or in adata.X (False).

    n_splines : int, optional (default: 10)
        Number of splines to use for the feature function in the GAM. Must be non-negative.

    spline_order : int, optional (default: 3)
        Order of spline to use for the feature function in the GAM. Must be non-negative.

    lam : float, optional (default: 0.6)
        Strength of smoothing penalty in the GAM. Must be a positive float.
        Larger values enforce stronger smoothing.

    normalize : bool, optional (default: False)
        Whether to normalize the expression values for each gene. This normalization
        is of the type min-max scaling, where the minimum and maximum values are 0 and 1.

    use_pseudobulk : bool, optional (default: False)
        Whether to use pseudobulk samples for the GAM analysis. If True, the GAM models
        are fitted to the aggregated expression values for each cell type. This is useful
        for reducing the biased on the statistical power due to having many single cells.

    n_pseudobulks : int, optional (default: 5)
        The number of pseudo-bulk samples to generate for each cell type.

    cells_per_bulk : int, optional (default: 1000)
        The number of cells to include in each pseudo-bulk sample.

    pseudobulk_agg : str, optional (default: 'trimean')
        The aggregation function to apply when generating the pseudo-bulk samples.
        Options are 'mean', 'median', '25p' (25th percentile), '75p' (75th percentile),
        'trimean' (0.5*Q2 + 0.25(Q1+Q3)), and 'topmean' (computed among the top `top_percent`% of values).

    sample_key : str, optional (default: None)
        The key in adata.obs with the sample/donor of each cell. If provided, the GAM
        includes a sample factor term, y ~ s(position) + f(sample), and the reported
        p-value is that of the smooth term adjusted for sample differences. With
        ´use_pseudobulk=True´, pseudo-bulks are also built per (cell type, sample)
        (see ´generate_pseudobulks´). Requires samples observed at more than one
        position (cell type or continuous value); otherwise the trend cannot be
        separated from sample effects and a ValueError is raised. Samples missing at
        some positions are supported; a warning is emitted if samples split into groups
        that never share a position (cell types), or whose position ranges never overlap
        (´continuous_key´).

    min_cells : int, optional (default: 10)
        Only used with ´sample_key´ and ´use_pseudobulk=True´. Minimum cells per
        (cell type, sample) pseudo-bulk.

    n_position_bins : int, optional (default: None)
        Only used with ´continuous_key´ and ´use_pseudobulk=True´. Pseudo-bulks are
        built within quantile bins of ´continuous_key´ (see ´generate_pseudobulks´),
        so a continuous trajectory is not averaged away, e.g. within one cell type.

    random_seed : int, optional (default: None)
        Random seed for reproducible pseudo-bulk generation.

    kwargs : dict, optional
        Additional keyword arguments to pass to the GAM model. You can find more about it
        in the pygam documentation: https://pygam.readthedocs.io/en/latest/api/gam.html.

    Returns
    -------
    result : dict
        A dictionary with:

        - 'models': fitted pygam GAM per gene.
        - 'scores': DataFrame of fit statistics per gene. 'p_value' is that of the
          trend (smooth term). 'explained_deviance', 'mcfadden_r2', 'scale', etc.
          describe the whole model, which includes the sample term when ´sample_key´
          is given. 'trend_explained_deviance' is the fraction of deviance explained
          by the trend alone: equal to 'explained_deviance' without ´sample_key´ and,
          with it, 1 - deviance(trend + sample) / deviance(sample only), i.e. the
          variation explained by the trend beyond sample differences (partial R²
          for Gaussian models). 'explained_deviance_sample' is the explained
          deviance of the sample-only model.
        - 'pseudobulk_assignments': pseudo-bulk of each cell (with ´use_pseudobulk´).
        - 'cell_type_encoder': LabelEncoder of cell types (alphabetical encoding only).
        - 'sample_key' and 'sample_encoder' (LabelEncoder of samples) with ´sample_key´.

    Notes
    -----
    With ´sample_key´, models take two inputs, [position, sample code]. To plot the
    sample-adjusted trend rather than the prediction for one sample, use the smooth
    term's partial dependence::

        gam = result['models'][feature]
        XX = gam.generate_X_grid(term=0)
        trend = gam.partial_dependence(term=0, X=XX)  # XX[:, 0] is the position
    """
    try:
        # This is a temporary fix for pygam to support newer versions of scipy
        import scipy.sparse
        def to_array(self):
            return self.toarray()
        scipy.sparse.spmatrix.A = property(to_array)

        from pygam import GAM, s, f
    except ImportError:
        raise ImportError(
            "The pygam package is required for GAM analysis. "
            "Please install it using:\n"
            "pip install pygam\n"
            "or\n"
            "conda install -c conda-forge pygam"
        )

    if use_pseudobulk:
        adata_use, pseudobulk_ids = generate_pseudobulks(
            adata,
            cell_type_key=cell_type_key,
            n_pseudobulks=n_pseudobulks,
            cells_per_bulk=cells_per_bulk,
            layer=layer,
            use_raw=use_raw,
            genes=genes,
            agg_func=pseudobulk_agg,
            continuous_key=continuous_key,
            sample_key=sample_key,
            min_cells=min_cells,
            n_position_bins=n_position_bins,
            random_seed=random_seed
        )
    else:
        adata_use = adata

    # Get the expression matrix
    if use_pseudobulk:
        # Pseudobulk X already holds the aggregated `layer`/raw values; it has no layers or raw
        matrix = adata_use.X
        var_names = adata_use.var_names
    elif use_raw and adata_use.raw is not None:
        matrix = adata_use.raw.X
        var_names = adata_use.raw.var_names
    else:
        var_names = adata_use.var_names
        if layer is not None:
            matrix = adata_use.layers[layer]
        else:
            matrix = adata_use.X

    # Filter and order cell types
    preserve_order = False
    obs_use = adata_use.obs
    if cell_type_order is not None:
        cell_filter = adata_use.obs[cell_type_key].isin(cell_type_order)
        cell_filter = np.asarray(cell_filter, dtype=bool)
        matrix = matrix[cell_filter, :]
        obs_use = adata_use.obs[cell_filter]  # keep continuous values aligned with the filtered matrix
        cell_types_series = adata_use.obs[cell_type_key][cell_filter]
        cell_type_order = pd.Categorical(cell_types_series, categories=cell_type_order, ordered=True)
        preserve_order = True
    else:
        cell_types_series = adata_use.obs[cell_type_key]
        cell_type_order = cell_types_series

    # Initialize le here so it's always defined
    le = None
    if continuous_key is not None:
        X = obs_use[continuous_key].rank(method='min').astype(int).values.reshape(-1, 1)
    elif preserve_order:
        X = cell_type_order.codes.reshape(-1, 1)
    else:
        # Encode cell types alphabetically
        le = LabelEncoder()
        X = le.fit_transform(cell_type_order).reshape(-1, 1)

    terms = s(0, n_splines=n_splines, basis='ps', spline_order=spline_order, lam=lam)
    sample_le = None
    if sample_key is not None:
        if obs_use[sample_key].isna().any():
            raise ValueError(f"`{sample_key}` contains missing values; drop or label those cells first.")
        sample_le = LabelEncoder()
        samples = sample_le.fit_transform(obs_use[sample_key].to_numpy())
        if pd.Series(X[:, 0]).groupby(samples).nunique().max() < 2:
            raise ValueError(f"Each `{sample_key}` is observed at a single position, so the trend cannot be "
                             "separated from sample effects. Fit without `sample_key`"
                             + (" or use `n_position_bins`." if continuous_key is not None else "."))
        # Groups of samples that never overlap: shifts between groups are confounded with samples
        if continuous_key is not None:
            # Continuous positions rarely coincide exactly: samples overlap if their position ranges overlap
            ranges = pd.DataFrame({'p': X[:, 0], 's': samples}).groupby('s')['p'].agg(['min', 'max']).sort_values('min')
            n_comp, reach = 0, -np.inf
            for lo, hi in ranges.itertuples(index=False):
                n_comp += lo > reach
                reach = max(reach, hi)
        else:
            # Ordered categories: sample-position bipartite graph
            pos_codes = pd.factorize(X[:, 0])[0]
            n_s, n_p = samples.max() + 1, pos_codes.max() + 1
            graph = coo_matrix((np.ones(len(samples)), (samples, n_s + pos_codes)), shape=(n_s + n_p,) * 2)
            n_comp = connected_components(graph, directed=False)[0]
        if n_comp > 1:
            warnings.warn(f"Samples form {n_comp} groups observed at non-overlapping positions; changes between "
                          f"those groups are attributed to samples and only bridged by the spline's smoothness.")
        X = np.column_stack([X[:, 0], samples])
        # Unpenalized (lam~0): pygam's default penalty shrinks sample offsets towards 0, leaking them into the
        # trend when samples cover different positions (e.g. staggered time points)
        terms = terms + f(1, lam=1e-6)  # p_values[0] stays the smooth term

    # Prepare gene list
    if genes is None:
        genes = var_names.tolist()
    else:
        genes = [g for g in genes if g in var_names]

    # Fit models
    models = {}
    scores = {}

    for gene in tqdm(genes, desc='Fitting GAMs for each var in adata'):
        try:
            y = get_matrix_gene_expression(matrix, var_names, gene, normalize=normalize)
            gam = GAM(terms, **kwargs)
            gam.fit(X, y)

            models[gene] = gam
            if sample_key is not None:
                # Sample-only model: how much the trend explains beyond sample differences
                gam0 = GAM(f(0, lam=1e-6), **kwargs).fit(samples.reshape(-1, 1), y)
                # statistics_['deviance'] is scaled per model; explained deviances share the null deviance, so
                # 1 - dev1/dev0 = (ed1 - ed0) / (1 - ed0)  (= 1 - RSS1/RSS0 for Gaussian models)
                ed1 = gam.statistics_['pseudo_r2']['explained_deviance']
                ed0 = gam0.statistics_['pseudo_r2']['explained_deviance']
                trend_ed = (ed1 - ed0) / (1 - ed0) if ed0 < 1 else np.nan
            else:
                trend_ed = gam.statistics_['pseudo_r2']['explained_deviance']
            scores[gene] = {
                'n_samples': gam.statistics_['n_samples'],
                'edof': gam.statistics_['edof'],
                'scale': gam.statistics_['scale'],
                'AIC': gam.statistics_['AIC'],
                'loglikelihood': gam.statistics_['loglikelihood'],
                'deviance': gam.statistics_['deviance'],
                'p_value': gam.statistics_['p_values'][0],
                'explained_deviance': gam.statistics_['pseudo_r2']['explained_deviance'],
                'mcfadden_r2': gam.statistics_['pseudo_r2']['McFadden'],
                'mcfadden_r2_adj': gam.statistics_['pseudo_r2']['McFadden_adj'],
                'trend_explained_deviance': trend_ed
            }
            if sample_key is not None:
                scores[gene]['explained_deviance_sample'] = gam0.statistics_['pseudo_r2']['explained_deviance']

        except Exception as e:
            print(f"Failed to fit GAM for gene {gene}:")
            print(f"Error: {str(e)}")
            continue

    if not models:
        raise ValueError("No successful GAM fits. Check your data and parameters.")

    result = {
        'models': models,
        'scores': pd.DataFrame(scores).T,
        'pseudobulk_assignments': None,
        'cell_type_encoder': None
    }

    if sample_key is not None:
        result['sample_key'] = sample_key
        result['sample_encoder'] = sample_le

    if use_pseudobulk:
        result['pseudobulk_assignments'] = pseudobulk_ids
    elif le is not None:
        result['cell_type_encoder'] = le

    return result


def analyze_gam_results(gam_results, significance_threshold=0.05, fdr_level=0.05):
    """
    Analyzes GAM model results with FDR correction using statsmodels.

    Parameters
    ----------
    gam_results : dict
        A dictionary containing the results of the GAM analysis. It should
        contain the 'scores' key with a DataFrame of model scores for each gene.

    significance_threshold : float, optional (default: 0.05)
        The significance threshold to consider a gene as significant.

    fdr_level : float, optional (default: 0.05)
        The False Discovery Rate (FDR) level to correct for multiple testing.

    Returns
    -------
    results_df : pandas.DataFrame
        A DataFrame containing the model scores for each gene, along with the
        adjusted p-values and significance based on the significance threshold
        and FDR level.
    """
    # Create initial results dataframe
    results_df = gam_results['scores'].copy()
    results_df['gene'] = results_df.index
    results_df['significant'] = results_df['p_value'] < significance_threshold

    # Keep only non NaN values
    nan_results = results_df.loc[results_df.isna().any(axis=1)]
    results_df = results_df.dropna()

    # Calculate FDR using statsmodels
    _, adj_pvals, _, _ = multipletests(
        results_df['p_value'],
        alpha=fdr_level,
        method='fdr_bh'  # Benjamini-Hochberg FDR
    )
    # Add adjusted p-values and significance
    results_df['adj_p_value'] = adj_pvals
    nan_results['adj_p_value'] = np.nan

    # Add back NaN results
    results_df = pd.concat([results_df, nan_results], axis=0)
    results_df['significant_fdr'] = results_df['adj_p_value'] < fdr_level

    # Rank by the variation explained by the trend itself (beyond sample effects in sample-aware models);
    # results from older versions lack the column
    sort_col = 'trend_explained_deviance' if 'trend_explained_deviance' in results_df else 'explained_deviance'
    return results_df.sort_values(sort_col, ascending=False)