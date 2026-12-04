import argparse
import csv
import os
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import precision_recall_fscore_support
from baseline_ml import extract_psd_features, make_clf, parse_subject_list, load_subject
CSV_FIELDS = ['subject', 'accuracy', 'cv_accuracy', 'right_precision', 'right_recall', 'right_f1', 'left_precision', 'left_recall', 'left_f1']

def load_done_subjects_full(csv_path: str) -> dict:
    done = {}
    if not os.path.exists(csv_path):
        return done
    with open(csv_path, newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            subj = int(row['subject'])
            done[subj] = {k: float(row[k]) for k in CSV_FIELDS[1:]}
    return done

def append_result_csv_full(csv_path: str, subj: int, metrics: dict):
    is_new = not os.path.exists(csv_path)
    with open(csv_path, 'a', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        if is_new:
            writer.writerow(CSV_FIELDS)
        writer.writerow([subj] + [metrics[k] for k in CSV_FIELDS[1:]])

def per_class_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, labels=[0, 1], zero_division=0)
    acc = float(np.mean(y_true == y_pred)) * 100
    return {'accuracy': acc, 'right_precision': precision[0] * 100, 'right_recall': recall[0] * 100, 'right_f1': f1[0] * 100, 'left_precision': precision[1] * 100, 'left_recall': recall[1] * 100, 'left_f1': f1[1] * 100}

def cv_accuracy_pooled(feat1, y1, feat2, y2, clf_name: str, n_folds=10, n_repeats=3, seed=0) -> float:
    X_pool = np.concatenate([feat1, feat2], axis=0)
    y_pool = np.concatenate([y1, y2], axis=0)
    rng = np.random.RandomState(seed)
    accs = []
    for rep in range(n_repeats):
        skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=rng.randint(1000000))
        for tr_idx, te_idx in skf.split(X_pool, y_pool):
            sc = StandardScaler().fit(X_pool[tr_idx])
            clf = make_clf(clf_name)
            clf.fit(sc.transform(X_pool[tr_idx]), y_pool[tr_idx])
            accs.append(np.mean(clf.predict(sc.transform(X_pool[te_idx])) == y_pool[te_idx]))
    return float(np.mean(accs)) * 100

def eval_subject_classwise(feat1, y1, feat2, y2, clf_name: str, n_folds=10, n_repeats=3) -> dict:
    scaler = StandardScaler().fit(feat1)
    clf = make_clf(clf_name)
    clf.fit(scaler.transform(feat1), y1)
    pred = clf.predict(scaler.transform(feat2))
    metrics = per_class_metrics(y2, pred)
    metrics['cv_accuracy'] = cv_accuracy_pooled(feat1, y1, feat2, y2, clf_name, n_folds, n_repeats)
    return metrics

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--cache-dir', type=str, default='./cache')
    ap.add_argument('--subjects', type=str, default='1-20')
    ap.add_argument('--model', type=str, required=True, choices=['LDA', 'RF'])
    ap.add_argument('--n-folds', type=int, default=10)
    ap.add_argument('--n-repeats', type=int, default=3)
    ap.add_argument('--results-csv', type=str, default=None)
    args = ap.parse_args()
    csv_path = args.results_csv or f'./results_classbalance_{args.model}_folds{args.n_folds}.csv'
    print(f'모델={args.model}  n_folds={args.n_folds}')
    print(f'결과 저장 경로: {csv_path} (중간에 꺼져도 이어서 진행됩니다)')
    subjects = parse_subject_list(args.subjects)
    done = load_done_subjects_full(csv_path)
    if done:
        print(f'이미 완료된 피험자 {len(done)}명 발견 -> 건너뛰고 이어서 진행합니다: {sorted(done.keys())}')
    rows = []
    failed = []
    for subj in subjects:
        try:
            d = load_subject(args.cache_dir, subj)
        except FileNotFoundError:
            failed.append(subj)
            continue
        if subj in done:
            m = done[subj]
            rows.append(m)
            print(f'[subj{subj:02d}] (이미 완료, 건너뜀) acc={m['accuracy']:5.1f}%  cv={m['cv_accuracy']:5.1f}%  Right(P/R/F1)={m['right_precision']:5.1f}/{m['right_recall']:5.1f}/{m['right_f1']:5.1f}  Left(P/R/F1)={m['left_precision']:5.1f}/{m['left_recall']:5.1f}/{m['left_f1']:5.1f}')
            continue
        feat1 = extract_psd_features(d['sess1_X'])
        feat2 = extract_psd_features(d['sess2_X'])
        m = eval_subject_classwise(feat1, d['sess1_y'], feat2, d['sess2_y'], args.model, n_folds=args.n_folds, n_repeats=args.n_repeats)
        rows.append(m)
        print(f'[subj{subj:02d}] acc={m['accuracy']:5.1f}%  cv={m['cv_accuracy']:5.1f}%  Right(P/R/F1)={m['right_precision']:5.1f}/{m['right_recall']:5.1f}/{m['right_f1']:5.1f}  Left(P/R/F1)={m['left_precision']:5.1f}/{m['left_recall']:5.1f}/{m['left_f1']:5.1f}')
        append_result_csv_full(csv_path, subj, m)
    if rows:

        def summarize(key):
            vals = [r[key] for r in rows]
            return (np.mean(vals), np.std(vals))
        print(f'\n=== {args.model} 클래스별 요약 (평균 ± 표준편차, {len(rows)}명) ===')
        acc_m, acc_s = summarize('accuracy')
        cv_m, cv_s = summarize('cv_accuracy')
        print(f'Accuracy      : {acc_m:5.1f} ± {acc_s:4.1f}')
        print(f'CV_Accuracy({args.n_folds}-fold): {cv_m:5.1f} ± {cv_s:4.1f}')
        for cls in ('right', 'left'):
            p_m, p_s = summarize(f'{cls}_precision')
            r_m, r_s = summarize(f'{cls}_recall')
            f_m, f_s = summarize(f'{cls}_f1')
            print(f'{cls.capitalize():5s} Precision={p_m:5.1f}±{p_s:4.1f}  Recall={r_m:5.1f}±{r_s:4.1f}  F1={f_m:5.1f}±{f_s:4.1f}')
        right_recall_m, _ = summarize('right_recall')
        left_recall_m, _ = summarize('left_recall')
        gap = abs(right_recall_m - left_recall_m)
        print(f'\nRight/Left recall 격차: {gap:.1f}%p', end='  ')
        print('(균형 양호)' if gap <= 10 else '(격차 큼 - 확인 필요)')
    if failed:
        print(f'\n캐시 없어서 스킵된 피험자: {failed}')
if __name__ == '__main__':
    main()
