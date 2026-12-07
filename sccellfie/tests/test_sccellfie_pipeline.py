import pytest
import numpy as np
import pandas as pd
from anndata import AnnData

from sccellfie.sccellfie_pipeline import run_sccellfie_pipeline, compute_neighbors_pipeline
from sccellfie.datasets.toy_inputs import (create_random_adata, create_controlled_adata, create_controlled_gpr_dict,
                                           create_controlled_task_by_rxn, create_controlled_rxn_by_gene, create_controlled_task_by_gene,
                                           create_global_threshold, add_toy_neighbors)


@pytest.fixture
def random_adata_with_neighbors():
    adata = create_random_adata(n_obs=100, n_vars=3, n_clusters=5)
    adata = add_toy_neighbors(adata)
    return adata


@pytest.fixture
def controlled_adata_with_neighbors():
    adata = create_controlled_adata()
    adata = add_toy_neighbors(adata)
    return adata


@pytest.fixture
def controlled_gpr_dict():
    gpr_dict = create_controlled_gpr_dict()
    # Convert to DataFrame
    return pd.DataFrame([{'Reaction': k, 'GPR-symbol': v.to_string()} for k, v in gpr_dict.items()])


@pytest.fixture
def controlled_task_by_rxn():
    return create_controlled_task_by_rxn()


@pytest.fixture
def controlled_rxn_by_gene():
    return create_controlled_rxn_by_gene()


@pytest.fixture
def controlled_task_by_gene():
    return create_controlled_task_by_gene()


@pytest.fixture
def global_threshold():
    df = create_global_threshold(threshold=0.5, n_vars=3)
    df.index.name = 'symbol'
    return df


@pytest.fixture
def sccellfie_db(controlled_gpr_dict, controlled_task_by_rxn, controlled_rxn_by_gene, controlled_task_by_gene,
                 global_threshold):
    db = {
        'rxn_info': controlled_gpr_dict,
        'task_by_rxn': controlled_task_by_rxn,
        'rxn_by_gene': controlled_rxn_by_gene,
        'task_by_gene': controlled_task_by_gene,
        'thresholds': global_threshold
    }
    return db


def test_run_sccellfie_pipeline(random_adata_with_neighbors, sccellfie_db, tmp_path, monkeypatch):
    result = run_sccellfie_pipeline(
        adata=random_adata_with_neighbors,
        organism='human',
        sccellfie_data_folder=None,
        sccellfie_db=sccellfie_db,
        n_counts_col='total_counts',
        process_by_group=False,
        groupby=None,
        neighbors_key='neighbors',
        n_neighbors=10,
        batch_key=None,
        threshold_key='global',
        smooth_cells=True,
        alpha=0.33,
        chunk_size=5000,
        disable_pbar=True,
        save_folder=str(tmp_path),
        save_filename='test_output',
        verbose=True  # Set to True to see more output
    )

    assert isinstance(result, dict)
    assert 'adata' in result
    assert isinstance(result['adata'], AnnData)
    assert 'gene_scores' in result['adata'].layers
    assert hasattr(result['adata'], 'reactions')
    assert hasattr(result['adata'], 'metabolic_tasks')


def test_run_sccellfie_pipeline_with_groups(random_adata_with_neighbors, sccellfie_db, tmp_path, monkeypatch):
    random_adata_with_neighbors.obs['group'] = np.random.choice(['A', 'B', 'C'], size=random_adata_with_neighbors.n_obs)
    
    run_sccellfie_pipeline(
        adata=random_adata_with_neighbors,
        organism='human',
        sccellfie_data_folder=None,
        sccellfie_db=sccellfie_db,
        n_counts_col='total_counts',  # Changed from 'n_counts' to match the fixture
        process_by_group=True,
        groupby='group',
        neighbors_key='neighbors',
        n_neighbors=10,
        batch_key=None,
        threshold_key='global',
        smooth_cells=True,
        alpha=0.33,
        chunk_size=5000,
        disable_pbar=True,
        save_folder=str(tmp_path),
        save_filename='test_output_group',
        verbose=False
    )
    
    # Check if files were created for each group
    for group in ['A', 'B', 'C']:
        assert (tmp_path / f"test_output_group_{group}.h5ad").exists()


def test_run_sccellfie_pipeline_with_duplicated_genes(sccellfie_db, tmp_path):
    # adata whose var_names are not unique (e.g. var_names_make_unique() was never
    # run, or two symbols collapsed by CORRECT_GENES): every group must still run
    adata = create_random_adata(n_obs=100, n_vars=4, n_clusters=5)
    adata.raw = None
    adata.var_names = ['gene1', 'gene2', 'gene3', 'gene1']
    adata = add_toy_neighbors(adata)
    adata.obs['group'] = np.random.choice(['A', 'B', 'C'], size=adata.n_obs)

    run_sccellfie_pipeline(
        adata=adata,
        organism='human',
        sccellfie_data_folder=None,
        sccellfie_db=sccellfie_db,
        n_counts_col='total_counts',
        process_by_group=True,
        groupby='group',
        neighbors_key='neighbors',
        n_neighbors=10,
        batch_key=None,
        threshold_key='global',
        smooth_cells=True,
        alpha=0.33,
        chunk_size=5000,
        disable_pbar=True,
        save_folder=str(tmp_path),
        save_filename='test_output_dups',
        verbose=False
    )

    # All groups processed despite the duplicated gene name
    for group in ['A', 'B', 'C']:
        assert (tmp_path / f"test_output_dups_{group}.h5ad").exists()


# Neighbors pipeline
@pytest.fixture
def mock_adata():
    # Create smaller dataset with more realistic values
    n_obs = 50
    n_vars = 30
    X = np.random.negative_binomial(20, 0.3, size=(n_obs, n_vars))
    adata = AnnData(X)
    adata.obs['batch'] = ['A'] * (n_obs // 2) + ['B'] * (n_obs // 2)
    adata.var_names = [f'gene{i}' for i in range(n_vars)]
    return adata


def test_compute_neighbors_pipeline_basic(mock_adata):
    compute_neighbors_pipeline(mock_adata, batch_key=None, n_neighbors=5)
    assert 'neighbors' in mock_adata.uns
    assert 'X_pca' in mock_adata.obsm
    assert 'X_umap' in mock_adata.obsm


def test_compute_neighbors_pipeline_with_harmony(mock_adata):
    pytest.importorskip("harmonypy")
    compute_neighbors_pipeline(mock_adata, batch_key='batch', n_neighbors=5)
    assert 'neighbors' in mock_adata.uns
    assert mock_adata.obsm['X_pca_harmony'].shape == mock_adata.obsm['X_pca'].shape


def test_compute_neighbors_pipeline_without_harmony(mock_adata, monkeypatch):
    monkeypatch.setitem(__import__('sys').modules, 'harmonypy', None)  # makes `import harmonypy` fail
    with pytest.warns(UserWarning, match="harmonypy is not installed"):
        compute_neighbors_pipeline(mock_adata, batch_key='batch', n_neighbors=5)
    assert 'neighbors' in mock_adata.uns
    assert 'X_pca_harmony' not in mock_adata.obsm


def test_compute_neighbors_pipeline_custom_n_neighbors(mock_adata):
    n_neighbors = 15
    compute_neighbors_pipeline(mock_adata, batch_key=None, n_neighbors=n_neighbors)
    assert mock_adata.uns['neighbors']['params']['n_neighbors'] == n_neighbors


def test_compute_neighbors_pipeline_existing_normalization(mock_adata):
    mock_adata.uns['normalization'] = True
    compute_neighbors_pipeline(mock_adata, batch_key=None)
    assert 'neighbors' in mock_adata.uns
    assert 'X_pca' in mock_adata.obsm


def test_compute_neighbors_pipeline_existing_umap(mock_adata):
    mock_adata.obsm['X_umap'] = np.random.normal(size=(mock_adata.n_obs, 2))
    original_umap = mock_adata.obsm['X_umap'].copy()
    compute_neighbors_pipeline(mock_adata, batch_key=None)
    assert np.allclose(mock_adata.obsm['X_umap'], original_umap)

def test_run_sccellfie_pipeline_rerun_keeps_raw_counts(random_adata_with_neighbors, sccellfie_db, tmp_path):
    raw = random_adata_with_neighbors.X.copy()
    kwargs = dict(organism='human', sccellfie_data_folder=None, sccellfie_db=sccellfie_db,
                  n_counts_col='total_counts', process_by_group=False, groupby=None, neighbors_key='neighbors',
                  n_neighbors=10, batch_key=None, threshold_key='global', smooth_cells=False, alpha=0.33,
                  chunk_size=5000, disable_pbar=True, save_folder=str(tmp_path), save_filename='test_output',
                  verbose=False)
    run_sccellfie_pipeline(adata=random_adata_with_neighbors, **kwargs)
    run_sccellfie_pipeline(adata=random_adata_with_neighbors, **kwargs)
    counts = random_adata_with_neighbors.layers['counts']
    counts = counts.toarray() if hasattr(counts, 'toarray') else counts
    raw = raw.toarray() if hasattr(raw, 'toarray') else raw
    np.testing.assert_allclose(counts, raw)


def _pipeline_kwargs(sccellfie_db, tmp_path, **over):
    kw = dict(organism='human', sccellfie_data_folder=None, sccellfie_db=sccellfie_db,
              n_counts_col='total_counts', neighbors_key='neighbors', n_neighbors=10, batch_key=None,
              threshold_key='global', smooth_cells=False, alpha=0.33, chunk_size=5000, disable_pbar=True,
              save_folder=str(tmp_path), save_filename='out', verbose=False)
    kw.update(over)
    return kw


def test_run_sccellfie_pipeline_by_group_int_labels_unused_categories(random_adata_with_neighbors, sccellfie_db,
                                                                      tmp_path):
    adata = random_adata_with_neighbors
    adata.obs['grp'] = pd.Categorical(np.tile([1, 2], adata.n_obs // 2), categories=[1, 2, 3])  # 3 unused
    run_sccellfie_pipeline(adata=adata, process_by_group=True, groupby='grp',
                           **_pipeline_kwargs(sccellfie_db, tmp_path))
    assert (tmp_path / 'out_1.h5ad').exists() and (tmp_path / 'out_2.h5ad').exists()
    assert not (tmp_path / 'out_3.h5ad').exists()


def test_run_sccellfie_pipeline_by_group_backed(random_adata_with_neighbors, sccellfie_db, tmp_path):
    import anndata as ad
    adata = random_adata_with_neighbors
    adata.obs['grp'] = np.tile(['A', 'B'], adata.n_obs // 2)
    adata.write_h5ad(tmp_path / 'in.h5ad')
    backed = ad.read_h5ad(tmp_path / 'in.h5ad', backed='r')
    run_sccellfie_pipeline(adata=backed, process_by_group=True, groupby='grp',
                           **_pipeline_kwargs(sccellfie_db, tmp_path))
    assert (tmp_path / 'out_A.h5ad').exists() and (tmp_path / 'out_B.h5ad').exists()


def test_compute_neighbors_pipeline_custom_key(mock_adata):
    compute_neighbors_pipeline(mock_adata, batch_key=None, n_neighbors=5, neighbors_key='my_nn')
    assert 'my_nn' in mock_adata.uns
    assert mock_adata.uns['my_nn']['connectivities_key'] in mock_adata.obsp


def test_compute_neighbors_pipeline_seurat_v3_on_counts(mock_adata):
    # The pipeline backs up raw counts in layers['counts']; HVGs then use seurat_v3 on those counts
    mock_adata.layers['counts'] = mock_adata.X.copy()
    compute_neighbors_pipeline(mock_adata, batch_key=None, n_neighbors=5)
    assert 'neighbors' in mock_adata.uns and 'X_umap' in mock_adata.obsm


@pytest.mark.parametrize("cells_first", [True, False])
def test_compute_neighbors_pipeline_harmony_orientation(mock_adata, monkeypatch, cells_first):
    # harmonypy>=2 returns Z_corr as cells x PCs, older versions as PCs x cells; both must land as cells x PCs
    import sys, types
    def run_harmony(X, meta, key, verbose=True):
        return types.SimpleNamespace(Z_corr=(X + 1) if cells_first else (X + 1).T)
    monkeypatch.setitem(sys.modules, 'harmonypy', types.SimpleNamespace(run_harmony=run_harmony))
    compute_neighbors_pipeline(mock_adata, batch_key='batch', n_neighbors=5, verbose=False)
    np.testing.assert_allclose(mock_adata.obsm['X_pca_harmony'], mock_adata.obsm['X_pca'] + 1, rtol=1e-5)
