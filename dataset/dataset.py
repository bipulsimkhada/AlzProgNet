import pandas as pd
import numpy as np
from pathlib import Path

regions = ['Ventricles/ICV', 'Hippocampus/ICV', 'WholeBrain/ICV', 'Entorhinal/ICV', 'Fusiform/ICV', 'MidTemp/ICV',
           'FDG', 'AV45',
           'CDRSB', 'MMSE', 'RAVLT_immediate', 'RAVLT_learning', 'RAVLT_forgetting','RAVLT_perc_forgetting','FAQ', 'MOCA', 'LDELTOTAL', 'DIGITSCOR','TRABSCOR',
           'ABETA', 'PTAU', 'TAU', 'AGE', 'PTEDUCAT', 'APOE4', 'PTGENDER']
targets = ['DX', 'DX6', 'DX12', 'DX24']

DATASET_DIR = Path(__file__).resolve().parent

regions = [
    'Ventricles/ICV', 'Hippocampus/ICV', 'WholeBrain/ICV', 'Entorhinal/ICV', 'Fusiform/ICV', 'MidTemp/ICV',
    'FDG', 'AV45',
    'CDRSB', 'MMSE', 'RAVLT_immediate', 'RAVLT_learning', 'RAVLT_forgetting', 'RAVLT_perc_forgetting',
    'FAQ', 'MOCA', 'LDELTOTAL', 'DIGITSCOR', 'TRABSCOR',
    'ABETA', 'PTAU', 'TAU', 'AGE', 'PTEDUCAT', 'APOE4', 'PTGENDER'
]
targets = ['DX', 'DX6', 'DX12', 'DX24']
horizons = [0, 6, 12, 24]

DATASET_DIR = Path(__file__).resolve().parent


def _get_exact_adni_labels(adni_path: Path, keys_df: pd.DataFrame) -> pd.DataFrame:
    """Matches exact longitudinal visits in ADNIMERGE to identify non-inferred ground truth."""
    adni = pd.read_csv(adni_path, low_memory=False)
    adni.replace({'AD': 'Dementia'}, inplace=True)
    adni = adni[['RID', 'VISCODE', 'DX', 'M']].copy()

    # Normalize Dementia -> AD to match your dataset's class_map if needed
    adni['DX'] = adni['DX'].replace({'Dementia': 'AD'})

    baseline = (
        adni[['RID', 'VISCODE', 'M']]
        .drop_duplicates(['RID', 'VISCODE'])
        .rename(columns={'M': 'Baseline_M'})
    )

    exact_df = keys_df[['RID', 'VISCODE']].copy().merge(
        baseline, on=['RID', 'VISCODE'], how='left'
    )

    for h in horizons:
        suffix = '' if h == 0 else str(h)
        target_col = f'Target_M{suffix}'
        exact_df[target_col] = exact_df['Baseline_M'] + h

        visits = (
            adni[['RID', 'M', 'DX']]
            .dropna(subset=['M'])
            .drop_duplicates(['RID', 'M'])
            .rename(columns={'M': f'M{suffix}', 'DX': f'exact_DX{suffix}'})
        )

        exact_df = exact_df.merge(
            visits,
            left_on=['RID', target_col],
            right_on=['RID', f'M{suffix}'],
            how='left'
        )

    keep_cols = ['RID', 'VISCODE'] + [f'exact_DX{"" if h == 0 else h}' for h in horizons]
    return exact_df[keep_cols]


def create_dataset():
    file_path = DATASET_DIR / "dataset_with_outlier_removed.csv"
    adni_path = DATASET_DIR / "ADNIMERGE.csv"  # Adjust path if located in ../dataset/

    df = pd.read_csv(file_path, low_memory=False, index_col="ID")
    df['PTGENDER'] = df['PTGENDER'].map({
        'Male': 0,
        'Female': 1
    })

    X = df[regions]
    y = df[targets].copy()
    groups = df['RID'].to_numpy()

    # 1. Base metadata (preserve index alignment with X and y)
    metadata = df[['RID', 'VISCODE']].copy()
    if 'status' in df.columns:
        metadata['status'] = df['status']

    # 2. Missing feature metadata
    missing_mask = X.isna()
    metadata['n_missing_features'] = missing_mask.sum(axis=1)
    metadata['pct_missing_features'] = (missing_mask.mean(axis=1) * 100).round(2)
    metadata['missing_feature_list'] = missing_mask.apply(
        lambda row: ','.join(row.index[row]) if row.any() else '', axis=1
    )

    # Boolean flags per feature (e.g., is_missing_FDG)
    missing_flags = missing_mask.add_prefix('is_missing_').astype(int)
    metadata = pd.concat([metadata, missing_flags], axis=1)

    # 3. Inferred label metadata (compare dataset targets against exact ADNIMERGE visits)
    exact_labels = _get_exact_adni_labels(adni_path, metadata[['RID', 'VISCODE']])
    exact_labels.index = metadata.index  # Maintain original ID index

    inferred_cols = []
    for t in targets:
        exact_col = f'exact_{t}'
        inferred_col = f'is_inferred_{t}'
        # Inferred if your dataset has a non-null label, but exact visit in ADNIMERGE was missing
        metadata[inferred_col] = (y[t].notna() & exact_labels[exact_col].isna()).astype(int)
        metadata[exact_col] = exact_labels[exact_col]
        inferred_cols.append(inferred_col)

    metadata['n_inferred_labels'] = metadata[inferred_cols].sum(axis=1)
    metadata['has_any_inferred_label'] = (metadata['n_inferred_labels'] > 0).astype(int)

    y["stable"] = (y.nunique(axis=1) == 1).astype(int)

    return X, y, groups, metadata

def createOutputLabels(Labels):
    Labels = Labels[targets]

    n_samples = len(Labels)
    class_map = {
        "CN": 0,
        "MCI": 1,
        "AD": 2,
    }

    output = np.empty((n_samples, 3), dtype=object)

    for i in range(n_samples):
        states = np.zeros(4, dtype=np.int32)
        prediction = np.zeros((4,3), dtype=np.float32)

        for j in range(4):
            label = Labels.iloc[i,j]
            class_index = class_map[label]
            states[j] = class_index

            prediction[j, class_index] = 1.0

        #transitions
        delta = np.diff(states)
        has_forward = np.any(delta > 0)
        has_reverse = np.any(delta < 0)

        if (not has_forward and not has_reverse):
            trajectory = 0
        else:
            trajectory = 1

        # conversion
        conversion = np.zeros((3, 2), dtype=np.float32)
        forward_indices = np.where(delta > 0)[0]

        if len(forward_indices) == 0:
            conversion[:, 0] = 0.0
            conversion[:, 1] = 1.0
        else:
            first_conversion = forward_indices[0]

            conversion[:first_conversion + 1, 1] = 1.0,
            conversion[first_conversion, 0] = 1.0

        output[i, 0] = prediction
        output[i, 1] = trajectory
        output[i, 2] = conversion

    return output
