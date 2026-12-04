import argparse
import os
import numpy as np
from scipy.signal import welch
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
TARGET_FS = 100.0

def parse_subject_list(arg: str) -> list:
    if arg == 'all':
        return list(range(1, 55))
    subs = []
    for part in arg.split(','):
        part = part.strip()
        if '-' in part:
            a, b = part.split('-')
            subs.extend(range(int(a), int(b) + 1))
        else:
            subs.append(int(part))
    return subs

def load_subject(cache_dir: str, subj: int) -> dict:
    path = os.path.join(cache_dir, f'subj{subj:02d}.npz')
    if not os.path.exists(path):
        raise FileNotFoundError(f'캐시 없음: {path}')
    d = np.load(path)
    return {'sess1_X': d['sess1_X'], 'sess1_y': d['sess1_y'], 'sess2_X': d['sess2_X'], 'sess2_y': d['sess2_y']}

def extract_psd_features(X: np.ndarray, fs: float=TARGET_FS, fmin=8, fmax=30, nperseg=64) -> np.ndarray:
    n_trials, n_ch, n_samples = X.shape
    freqs, _ = welch(X[0, 0], fs=fs, nperseg=min(nperseg, n_samples))
    band_mask = (freqs >= fmin) & (freqs <= fmax)
    n_bins = band_mask.sum()
    feats = np.zeros((n_trials, n_ch * n_bins), dtype=np.float64)
    for i in range(n_trials):
        row = []
        for ch in range(n_ch):
            _, psd = welch(X[i, ch], fs=fs, nperseg=min(nperseg, n_samples))
            row.append(np.log(psd[band_mask] + 1e-12))
        feats[i] = np.concatenate(row)
    return feats

def dummy_always_class(y_train, y_test) -> float:
    majority = np.bincount(y_train).argmax()
    pred = np.full_like(y_test, majority)
    return float(np.mean(pred == y_test)) * 100

def dummy_random(y_test, seed=0) -> float:
    rng = np.random.RandomState(seed)
    pred = rng.randint(0, 2, size=len(y_test))
    return float(np.mean(pred == y_test)) * 100

def dummy_leak(y_test) -> float:
    return float(np.mean(y_test == y_test)) * 100

def run_dummy_sanity_check(y_sample: np.ndarray):
    print('=== 더미 모델 sanity check (subj01 sess1 라벨 기준) ===')
    print(f'항상 다수 클래스 예측: {dummy_always_class(y_sample, y_sample):.1f}%  (기대: ~50%)')
    print(f'무작위 예측         : {dummy_random(y_sample):.1f}%  (기대: ~50%)')
    print(f'정답 그대로 반환    : {dummy_leak(y_sample):.1f}%  (기대: 반드시 100%, 아니면 평가 코드 버그)')
    print()

def make_clf(name: str):
    if name == 'LDA':
        return LinearDiscriminantAnalysis(solver='lsqr', shrinkage='auto')
    if name == 'RF':
        return RandomForestClassifier(n_estimators=200, max_depth=None, random_state=0, n_jobs=-1)
    raise ValueError(name)

def eval_subject(feat1, y1, feat2, y2, clf_name: str, n_folds=10, n_repeats=3, seed=0) -> dict:
    scaler = StandardScaler().fit(feat1)
    clf = make_clf(clf_name)
    clf.fit(scaler.transform(feat1), y1)
    acc = float(np.mean(clf.predict(scaler.transform(feat2)) == y2)) * 100
    X_pool = np.concatenate([feat1, feat2], axis=0)
    y_pool = np.concatenate([y1, y2], axis=0)
    rng = np.random.RandomState(seed)
    cv_accs = []
    for rep in range(n_repeats):
        skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=rng.randint(1000000))
        for tr_idx, te_idx in skf.split(X_pool, y_pool):
            sc = StandardScaler().fit(X_pool[tr_idx])
            c = make_clf(clf_name)
            c.fit(sc.transform(X_pool[tr_idx]), y_pool[tr_idx])
            cv_accs.append(np.mean(c.predict(sc.transform(X_pool[te_idx])) == y_pool[te_idx]))
    return {'accuracy': acc, 'cv_accuracy': float(np.mean(cv_accs)) * 100}

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--cache-dir', type=str, default='./cache')
    ap.add_argument('--subjects', type=str, default='1-20')
    ap.add_argument('--skip-sanity', action='store_true')
    args = ap.parse_args()
    subjects = parse_subject_list(args.subjects)
    if not args.skip_sanity:
        first_ok_subj = None
        for subj in subjects:
            try:
                d = load_subject(args.cache_dir, subj)
                first_ok_subj = d
                break
            except FileNotFoundError:
                continue
        if first_ok_subj is not None:
            run_dummy_sanity_check(first_ok_subj['sess1_y'])
        else:
            print('sanity check용 캐시를 하나도 못 찾음 - --cache-dir 확인 필요\n')
    results = {'LDA': {'accuracy': [], 'cv_accuracy': []}, 'RF': {'accuracy': [], 'cv_accuracy': []}}
    failed = []
    for subj in subjects:
        try:
            d = load_subject(args.cache_dir, subj)
        except FileNotFoundError:
            failed.append(subj)
            continue
        feat1 = extract_psd_features(d['sess1_X'])
        feat2 = extract_psd_features(d['sess2_X'])
        line = f'[subj{subj:02d}]'
        for clf_name in ('LDA', 'RF'):
            r = eval_subject(feat1, d['sess1_y'], feat2, d['sess2_y'], clf_name)
            results[clf_name]['accuracy'].append(r['accuracy'])
            results[clf_name]['cv_accuracy'].append(r['cv_accuracy'])
            line += f'  {clf_name}: acc={r['accuracy']:5.1f}% cv={r['cv_accuracy']:5.1f}%'
        print(line)
    print('\n=== 요약 (평균 ± 표준편차) ===')
    for clf_name in ('LDA', 'RF'):
        accs = results[clf_name]['accuracy']
        cvs = results[clf_name]['cv_accuracy']
        if not accs:
            continue
        print(f'{clf_name}: Accuracy(Se1->Se2)={np.mean(accs):5.1f}%±{np.std(accs):4.1f}   CV_Accuracy(pooled 10-fold)={np.mean(cvs):5.1f}%±{np.std(cvs):4.1f}')
    print('\n참고 목표치: LDA CV_Accuracy ~55%, RF CV_Accuracy ~59% 근처면 정상 범위 (PSD 특징은 CSP보다 원래 약함). 이보다 훨씬 높게 나오면 데이터 누수 의심.')
    if failed:
        print(f'\n캐시 없어서 스킵된 피험자: {failed}')
if __name__ == '__main__':
    main()
