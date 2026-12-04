import numpy as np
from augment_dl import augment_flip

def _segment_boundaries(n_times: int, n_segments: int):
    return np.linspace(0, n_times, n_segments + 1).astype(int)

def augment_recombination_flexible(X: np.ndarray, y: np.ndarray, n_segments: int=8, n_new_per_class: int=None, seed: int=0):
    rng = np.random.RandomState(seed)
    n_trials, n_ch, n_times = X.shape
    bounds = _segment_boundaries(n_times, n_segments)
    classes = np.unique(y)
    new_X, new_y = ([], [])
    for c in classes:
        idx_c = np.where(y == c)[0]
        if len(idx_c) == 0:
            continue
        n_new = n_new_per_class or len(idx_c)
        for _ in range(n_new):
            trial = np.zeros((n_ch, n_times), dtype=X.dtype)
            for s in range(n_segments):
                start, end = (bounds[s], bounds[s + 1])
                src = rng.choice(idx_c)
                trial[:, start:end] = X[src, :, start:end]
            new_X.append(trial)
            new_y.append(c)
    new_X = np.stack(new_X)
    new_y = np.array(new_y, dtype=y.dtype)
    return (new_X, new_y)

def build_augmented_trainset_ckrlnet(X_train: np.ndarray, y_train: np.ndarray, n_segments: int=8, seed: int=0):
    X_flip, y_flip = augment_flip(X_train, y_train)
    X_step1 = np.concatenate([X_train, X_flip], axis=0)
    y_step1 = np.concatenate([y_train, y_flip], axis=0)
    X_recomb, y_recomb = augment_recombination_flexible(X_step1, y_step1, n_segments=n_segments, seed=seed)
    X_final = np.concatenate([X_step1, X_recomb], axis=0)
    y_final = np.concatenate([y_step1, y_recomb], axis=0)
    return (X_final, y_final)
