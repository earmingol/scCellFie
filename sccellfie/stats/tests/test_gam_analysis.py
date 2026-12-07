import pytest
import numpy as np
import pandas as pd
from anndata import AnnData

from sccellfie.datasets.toy_inputs import create_controlled_adata, create_random_adata
from sccellfie.stats.gam_analysis import generate_pseudobulks, fit_gam_model, analyze_gam_results


def test_generate_pseudobulks():
    """Test pseudobulk generation functionality."""
    # Use random test data with more cells
    adata = create_random_adata(n_obs=100, n_vars=10, n_clusters=2)  # Use 2 clusters for simplicity
    n_pseudobulks = 2
    cells_per_bulk = 20

    # Generate pseudobulks
    adata_pseudobulk, pseudobulk_ids = generate_pseudobulks(
        adata,
        cell_type_key='cluster',
        n_pseudobulks=n_pseudobulks,
        cells_per_bulk=cells_per_bulk
    )

    # Basic checks
    assert isinstance(adata_pseudobulk, AnnData)
    assert isinstance(pseudobulk_ids, pd.Series)

    # Check number of pseudobulks (should be less than or equal to expected)
    max_expected_pseudobulks = n_pseudobulks * len(adata.obs['cluster'].unique())
    assert len(adata_pseudobulk) <= max_expected_pseudobulks

    # Check that assigned cells have valid pseudobulk IDs
    assert not pseudobulk_ids[~pseudobulk_ids.isna()].empty


def test_fit_gam_model():
    """Test GAM model fitting functionality."""
    # Create test data
    adata = create_random_adata(n_obs=50, n_vars=10, n_clusters=3)
    adata.obs['continuous_var'] = np.random.random(adata.n_obs)

    # Test with discrete categories
    gam_results = fit_gam_model(
        adata,
        cell_type_key='cluster',
        n_splines=5
    )

    # Basic checks
    assert 'models' in gam_results
    assert 'scores' in gam_results
    assert isinstance(gam_results['scores'], pd.DataFrame)
    assert len(gam_results['models']) == adata.n_vars

    # Test with continuous variable
    gam_results_continuous = fit_gam_model(
        adata,
        cell_type_key='cluster',
        continuous_key='continuous_var',
        n_splines=5
    )

    assert 'models' in gam_results_continuous
    assert len(gam_results_continuous['models']) == adata.n_vars


def test_gam_with_ordered_categories():
    """Test GAM model fitting with specific categorical order."""
    # Create test data with more observations
    adata = create_random_adata(n_obs=50, n_vars=10, n_clusters=2)

    # Define specific order for categories
    cell_type_order = ['cluster2', 'cluster1']  # Reverse the natural alphabetical order

    # Fit GAM with ordered categories
    gam_results = fit_gam_model(
        adata,
        cell_type_key='cluster',
        cell_type_order=cell_type_order,
        n_splines=5
    )

    # Verify results
    assert 'models' in gam_results
    assert 'scores' in gam_results
    assert len(gam_results['models']) == adata.n_vars

    # Verify order preservation
    first_gene = list(gam_results['models'].keys())[0]
    test_points = np.linspace(0, 1, len(cell_type_order)).reshape(-1, 1)
    predictions = gam_results['models'][first_gene].predict(test_points)
    assert len(predictions) == len(cell_type_order)


def test_analyze_gam_results():
    """Test GAM results analysis functionality."""
    # Create test data
    adata = create_random_adata(n_obs=50, n_vars=10, n_clusters=3)

    # Fit GAM models
    gam_results = fit_gam_model(
        adata,
        cell_type_key='cluster',
        n_splines=5
    )

    # Analyze results
    results_df = analyze_gam_results(
        gam_results,
        significance_threshold=0.05,
        fdr_level=0.05
    )

    # Check results
    assert isinstance(results_df, pd.DataFrame)
    assert 'adj_p_value' in results_df.columns
    assert 'significant_fdr' in results_df.columns
    assert len(results_df) == adata.n_vars


def test_pseudobulk_with_continuous():
    """Test pseudobulk generation with continuous variable aggregation."""
    # Create test data with continuous variable
    adata = create_controlled_adata()
    adata.obs['continuous_var'] = [1.0, 2.0, 3.0, 4.0]  # Add continuous variable

    # Generate pseudobulks
    adata_pseudobulk, pseudobulk_ids = generate_pseudobulks(
        adata,
        cell_type_key='group',
        n_pseudobulks=2,
        cells_per_bulk=2,
        continuous_key='continuous_var'
    )

    # Check continuous variable aggregation
    assert 'continuous_var' in adata_pseudobulk.obs.columns
    assert not adata_pseudobulk.obs['continuous_var'].isna().any()


@pytest.mark.parametrize("use_pseudobulk", [True, False])
def test_gam_model_with_options(use_pseudobulk):
    """Test GAM model fitting with different options."""
    # Create test data with more observations
    adata = create_random_adata(n_obs=100, n_vars=10, n_clusters=3)

    # Test with pseudobulk option
    gam_results = fit_gam_model(
        adata,
        cell_type_key='cluster',
        use_pseudobulk=use_pseudobulk,
        n_pseudobulks=3 if use_pseudobulk else None,
        cells_per_bulk=20 if use_pseudobulk else None
    )

    assert 'models' in gam_results
    assert 'scores' in gam_results
    if use_pseudobulk:
        assert 'pseudobulk_assignments' in gam_results
    else:
        assert 'cell_type_encoder' in gam_results

def test_generate_pseudobulks_does_not_modify_obs():
    adata = create_random_adata(n_obs=100, n_vars=10, n_clusters=2)
    cols = list(adata.obs.columns)
    generate_pseudobulks(adata, cell_type_key='cluster', n_pseudobulks=2, cells_per_bulk=20, random_seed=0)
    assert list(adata.obs.columns) == cols


def test_fit_gam_continuous_with_cell_type_order():
    pytest.importorskip("pygam")
    adata = create_random_adata(n_obs=100, n_vars=3, n_clusters=3)
    adata.obs['time'] = np.arange(adata.n_obs, dtype=float)
    order = sorted(adata.obs['cluster'].unique())[:2]  # filter out one cell type
    res = fit_gam_model(adata, cell_type_key='cluster', cell_type_order=order, continuous_key='time')
    assert len(res['models']) == adata.n_vars


def test_fit_gam_pseudobulk_with_layer():
    pytest.importorskip("pygam")
    adata = create_random_adata(n_obs=100, n_vars=3, n_clusters=2)
    adata.layers['l'] = adata.X.copy()
    res = fit_gam_model(adata, cell_type_key='cluster', use_pseudobulk=True, n_pseudobulks=3,
                        cells_per_bulk=10, layer='l')
    assert len(res['models']) == adata.n_vars


def _donor_confounded_adata(n_genes=30, n_true=5, n_cells=2000, seed=0):
    # No trend across ordered cell types except the first n_true genes, but donors with higher
    # baselines contribute more cells to later cell types (composition confounder).
    rng = np.random.default_rng(seed)
    n_donors, k = 6, 4
    donor_offset = np.sort(rng.normal(0, 1, n_donors))
    w = np.exp(np.outer(np.arange(k) - (k - 1) / 2, np.linspace(-1, 1, n_donors)))
    w /= w.sum(1, keepdims=True)
    ct = rng.integers(0, k, n_cells)
    donor = np.array([rng.choice(n_donors, p=w[c]) for c in ct])
    Y = donor_offset[donor][:, None] + rng.normal(0, 1, (n_cells, n_genes))
    Y[:, :n_true] += 0.6 * ct[:, None]
    obs = pd.DataFrame({'cell_type': np.array(list('ABCD'))[ct], 'donor': [f'd{d}' for d in donor]},
                       index=[f'c{i}' for i in range(n_cells)])
    return AnnData(Y - Y.min() + 0.1, obs=obs, var=pd.DataFrame(index=[f'g{i}' for i in range(n_genes)]))


def test_generate_pseudobulks_per_sample():
    adata = _donor_confounded_adata(n_genes=3)
    pb, ids = generate_pseudobulks(adata, 'cell_type', sample_key='donor', cells_per_bulk=50,
                                   min_cells=20, agg_func='mean', random_seed=0)
    counts = adata.obs.groupby(['cell_type', 'donor']).size()
    assert pb.n_obs == (counts >= 20).sum()
    for bulk_id, row in pb.obs.iterrows():
        cells = ids.index[ids == bulk_id]
        assert (adata.obs.loc[cells, 'cell_type'] == row['cell_type']).all()
        assert (adata.obs.loc[cells, 'donor'] == row['donor']).all()  # one donor per pseudobulk
        assert len(cells) == min(50, counts[(row['cell_type'], row['donor'])])


def test_fit_gam_sample_key_removes_donor_confounding():
    adata = _donor_confounded_adata()
    order = list('ABCD')
    null, true = adata.var_names[5:], adata.var_names[:5]
    kw = dict(cell_type_order=order, use_pseudobulk=True, pseudobulk_agg='mean', n_splines=4)
    p_pooled = fit_gam_model(adata, 'cell_type', n_pseudobulks=5, cells_per_bulk=100, **kw)['scores']['p_value']
    p_donor = fit_gam_model(adata, 'cell_type', sample_key='donor', **kw)['scores']['p_value']
    assert (p_pooled[null].astype(float) < 0.05).mean() > 0.5  # pooled pseudobulks pick up donor differences
    assert (p_donor[null].astype(float) < 0.05).mean() <= 0.1
    assert (p_donor[true].astype(float) < 0.05).all()


def test_fit_gam_sample_key_fully_confounded_raises():
    adata = _donor_confounded_adata(n_genes=3)
    adata.obs['donor'] = adata.obs['cell_type'].map({'A': 'd0', 'B': 'd1', 'C': 'd2', 'D': 'd3'})
    with pytest.raises(ValueError, match="single position"):
        fit_gam_model(adata, 'cell_type', cell_type_order=list('ABCD'), sample_key='donor')


def _staggered_adata(present, n_genes=20, n_true=5, seed=0):
    # Donors observed at different subsets of ordered positions; later donors have higher baselines
    rng = np.random.default_rng(seed)
    n_donors, n_pos = present.shape
    off = np.sort(rng.normal(0, 1, n_donors))
    d_, i_ = np.array([(d, i) for d in range(n_donors) for i in range(n_pos) if present[d, i] for _ in range(40)]).T
    Y = off[d_][:, None] + rng.normal(0, 1, (len(d_), n_genes))
    Y[:, :n_true] += 0.4 * i_[:, None]
    obs = pd.DataFrame({'pos': np.array(list('ABCDEF'))[i_], 'donor': [f'd{x}' for x in d_]},
                       index=[f'c{k}' for k in range(len(d_))])
    return AnnData(Y - Y.min() + 0.1, obs=obs, var=pd.DataFrame(index=[f'g{k}' for k in range(n_genes)]))


def test_fit_gam_sample_key_staggered_donors():
    # Each donor covers 3 consecutive positions: a penalized donor term leaked donor offsets into the trend
    present = np.array([[d // 2 <= i <= d // 2 + 2 for i in range(6)] for d in range(8)])
    adata = _staggered_adata(present)
    p = fit_gam_model(adata, 'pos', cell_type_order=list('ABCDEF'), use_pseudobulk=True, sample_key='donor',
                      pseudobulk_agg='mean', n_splines=4)['scores']['p_value'].astype(float)
    assert (p.iloc[5:] < 0.05).mean() <= 0.15
    assert (p.iloc[:5] < 0.05).all()


def test_fit_gam_sample_key_disconnected_warns():
    present = np.array([[(d < 4) == (i < 3) for i in range(6)] for d in range(8)])
    adata = _staggered_adata(present, n_genes=3)
    with pytest.warns(UserWarning, match="non-overlapping positions"):
        fit_gam_model(adata, 'pos', cell_type_order=list('ABCDEF'), use_pseudobulk=True, sample_key='donor',
                      pseudobulk_agg='mean', n_splines=4)


def test_generate_pseudobulks_per_sample_continuous_and_min_cells():
    adata = _donor_confounded_adata(n_genes=3)
    adata.obs['t'] = np.arange(adata.n_obs, dtype=float)
    pb, ids = generate_pseudobulks(adata, 'cell_type', sample_key='donor', continuous_key='t', agg_func='mean')
    for bulk_id, row in pb.obs.iterrows():
        assert np.isclose(row['t'], adata.obs.loc[ids == bulk_id, 't'].mean())
    with pytest.raises(ValueError, match="at least"):
        generate_pseudobulks(adata, 'cell_type', sample_key='donor', min_cells=10 ** 6)


def test_fit_gam_sample_key_missing_values_raise():
    adata = _donor_confounded_adata(n_genes=3)
    adata.obs['donor'] = adata.obs['donor'].astype(object)
    adata.obs.iloc[0, adata.obs.columns.get_loc('donor')] = np.nan
    with pytest.raises(ValueError, match="missing values"):
        fit_gam_model(adata, 'cell_type', cell_type_order=list('ABCD'), sample_key='donor')
