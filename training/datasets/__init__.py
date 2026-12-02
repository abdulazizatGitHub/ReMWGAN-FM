import torch
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import SelectKBest, f_classif

from training.config import path_config
from training.datasets.tr_dataset import TrDataset
from training.datasets.te_dataset import TeDataset

# Number of features kept by SelectKBest (same for every dataset).
K_BEST = 55


def _encode_select(X_train, y_train, X_test, categorical_columns, numerical_columns, k=K_BEST):
    """Shared preprocessing: MinMax for numeric, one-hot for categorical, then SelectKBest.
    Everything is fitted on the training split only."""
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', MinMaxScaler(), numerical_columns),
            ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_columns)
        ]
    )
    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)

    selector = SelectKBest(f_classif, k=k)
    X_train_processed = selector.fit_transform(X_train_processed, y_train)
    X_test_processed = selector.transform(X_test_processed)

    print(f"\nFeature dimensions after preprocessing (SelectKBest to {k}):")
    print(f"Total features: {X_train_processed.shape[1]}")
    return X_train_processed, X_test_processed, preprocessor


# ---------------------------------------------------------------------------
# UNSW-NB15
# ---------------------------------------------------------------------------
unsw_categorical_columns = ['proto', 'service', 'state']
unsw_numerical_columns = ['dur', 'spkts', 'dpkts', 'sbytes', 'dbytes', 'rate', 'sttl', 'dttl',
                    'sload', 'dload', 'sloss', 'dloss', 'sinpkt', 'dinpkt', 'sjit', 'djit',
                    'swin', 'stcpb', 'dtcpb', 'dwin', 'tcprtt', 'synack', 'ackdat', 'smean',
                    'dmean', 'trans_depth', 'response_body_len', 'ct_srv_src', 'ct_state_ttl',
                    'ct_dst_ltm', 'ct_src_dport_ltm', 'ct_dst_sport_ltm', 'ct_dst_src_ltm',
                    'is_ftp_login', 'ct_ftp_cmd', 'ct_flw_http_mthd', 'ct_src_ltm', 'ct_srv_dst',
                    'is_sm_ips_ports']
# Kept for backward compatibility with code that imports these names.
categorical_columns = unsw_categorical_columns
numerical_columns = unsw_numerical_columns


def load_unsw_nb15(train_path, test_path):
    df_train = pd.read_csv(train_path)
    df_test = pd.read_csv(test_path)

    target_categories = ['Normal', 'DoS', 'Reconnaissance', 'Shellcode', 'Worms']
    df_train = df_train[df_train['attack_cat'].isin(target_categories)]
    df_test = df_test[df_test['attack_cat'].isin(target_categories)]

    category_mapping = {'Normal': 0, 'DoS': 1, 'Reconnaissance': 2, 'Shellcode': 3, 'Worms': 4}

    X_train = df_train.drop(['id', 'attack_cat', 'label'], axis=1)
    y_train = df_train['attack_cat'].map(category_mapping)
    X_test = df_test.drop(['id', 'attack_cat', 'label'], axis=1)
    y_test = df_test['attack_cat'].map(category_mapping)

    print("\nUnique values in categorical columns:")
    for col in unsw_categorical_columns:
        print(f"{col}: {len(X_train[col].unique())} unique values")

    X_train_processed, X_test_processed, preprocessor = _encode_select(
        X_train, y_train, X_test, unsw_categorical_columns, unsw_numerical_columns)

    return (torch.FloatTensor(X_train_processed), torch.LongTensor(y_train.values),
            torch.FloatTensor(X_test_processed), torch.LongTensor(y_test.values), preprocessor)


# Backward-compatible name.
load_and_preprocess_data = load_unsw_nb15


# ---------------------------------------------------------------------------
# NSL-KDD (KDDTrain+.txt / KDDTest+.txt, no header, 41 features + label + difficulty)
# ---------------------------------------------------------------------------
nsl_columns = [
    'duration', 'protocol_type', 'service', 'flag', 'src_bytes', 'dst_bytes', 'land',
    'wrong_fragment', 'urgent', 'hot', 'num_failed_logins', 'logged_in', 'num_compromised',
    'root_shell', 'su_attempted', 'num_root', 'num_file_creations', 'num_shells',
    'num_access_files', 'num_outbound_cmds', 'is_host_login', 'is_guest_login', 'count',
    'srv_count', 'serror_rate', 'srv_serror_rate', 'rerror_rate', 'srv_rerror_rate',
    'same_srv_rate', 'diff_srv_rate', 'srv_diff_host_rate', 'dst_host_count',
    'dst_host_srv_count', 'dst_host_same_srv_rate', 'dst_host_diff_srv_rate',
    'dst_host_same_src_port_rate', 'dst_host_srv_diff_host_rate', 'dst_host_serror_rate',
    'dst_host_srv_serror_rate', 'dst_host_rerror_rate', 'dst_host_srv_rerror_rate',
    'label', 'difficulty',
]
nsl_categorical_columns = ['protocol_type', 'service', 'flag']
nsl_numerical_columns = [c for c in nsl_columns
                         if c not in nsl_categorical_columns + ['label', 'difficulty']]

# Standard grouping of the NSL-KDD attack names into 4 attack categories.
# Includes the attack names that appear only in KDDTest+.
nsl_attack_groups = {
    'DoS': ['back', 'land', 'neptune', 'pod', 'smurf', 'teardrop',
            'apache2', 'mailbomb', 'processtable', 'udpstorm'],
    'Probe': ['ipsweep', 'nmap', 'portsweep', 'satan', 'mscan', 'saint'],
    'R2L': ['ftp_write', 'guess_passwd', 'imap', 'multihop', 'phf', 'spy', 'warezclient',
            'warezmaster', 'named', 'sendmail', 'snmpgetattack', 'snmpguess', 'xlock',
            'xsnoop', 'worm'],
    'U2R': ['buffer_overflow', 'loadmodule', 'perl', 'rootkit', 'ps', 'sqlattack',
            'xterm', 'httptunnel'],
}
nsl_category_mapping = {'Normal': 0, 'DoS': 1, 'Probe': 2, 'R2L': 3, 'U2R': 4}


def _nsl_attack_to_category(name: str) -> str:
    if name == 'normal':
        return 'Normal'
    for cat, names in nsl_attack_groups.items():
        if name in names:
            return cat
    raise ValueError(f"Unknown NSL-KDD attack label: {name}")


def load_nsl_kdd(train_path, test_path):
    df_train = pd.read_csv(train_path, header=None, names=nsl_columns)
    df_test = pd.read_csv(test_path, header=None, names=nsl_columns)

    y_train = df_train['label'].map(_nsl_attack_to_category).map(nsl_category_mapping)
    y_test = df_test['label'].map(_nsl_attack_to_category).map(nsl_category_mapping)

    X_train = df_train.drop(['label', 'difficulty'], axis=1)
    X_test = df_test.drop(['label', 'difficulty'], axis=1)

    print("\nUnique values in categorical columns:")
    for col in nsl_categorical_columns:
        print(f"{col}: {len(X_train[col].unique())} unique values")

    # 'num_outbound_cmds' is constant (all zeros) in NSL-KDD; drop it so f_classif is well defined.
    numerical = [c for c in nsl_numerical_columns if X_train[c].nunique() > 1]

    X_train_processed, X_test_processed, preprocessor = _encode_select(
        X_train, y_train, X_test, nsl_categorical_columns, numerical)

    return (torch.FloatTensor(X_train_processed), torch.LongTensor(y_train.values),
            torch.FloatTensor(X_test_processed), torch.LongTensor(y_test.values), preprocessor)


# ---------------------------------------------------------------------------
# Load the selected dataset
# ---------------------------------------------------------------------------
dataset_name = path_config.dataset_name

if dataset_name == 'UNSW-NB15':
    class_names = ['Normal', 'DoS', 'Reconnaissance', 'Shellcode', 'Worms']
    tr_samples, tr_labels, te_samples, te_labels, preprocessor = load_unsw_nb15(
        path_config.datasets / 'UNSW_NB15_training-set.csv',
        path_config.datasets / 'UNSW_NB15_testing-set.csv',
    )
elif dataset_name == 'NSL-KDD':
    class_names = ['Normal', 'DoS', 'Probe', 'R2L', 'U2R']
    tr_samples, tr_labels, te_samples, te_labels, preprocessor = load_nsl_kdd(
        path_config.datasets / 'NSL-KDD' / 'KDDTrain+.txt',
        path_config.datasets / 'NSL-KDD' / 'KDDTest+.txt',
    )
else:
    raise ValueError(f"Unsupported REMWGAN_DATASET: {dataset_name}")

print(f"\nDataset: {dataset_name}")

feature_num = tr_samples.shape[1]
label_num = len(class_names)

# Class weights and imbalance ratios
class_counts = torch.bincount(tr_labels, minlength=label_num)
max_count = class_counts.max()
imbalance_ratios = {i: (max_count / count).item() for i, count in enumerate(class_counts)}
class_weights = 1.0 / class_counts
class_weights = class_weights / class_weights.sum()

print("\nClass Distribution (train):")
te_counts = torch.bincount(te_labels, minlength=label_num)
for i, name in enumerate(class_names):
    print(f"Class {i} ({name}): Train = {class_counts[i].item()}, Test = {te_counts[i].item()}, "
          f"Imbalance Ratio = {imbalance_ratios[i]:.2f}")
