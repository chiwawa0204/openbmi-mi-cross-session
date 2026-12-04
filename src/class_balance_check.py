import argparse
import csv
import os
import numpy as np
from sklearn.metrics import precision_recall_fscore_support
from baseline_dl import load_subject, parse_subject_list, get_device, train_and_eval
from augment_dl import build_augmented_trainset
LABEL_NAMES = {0: 'Right', 1: 'Left'}
CSV_FIELDS = ['subject', 'accuracy', 'right_precision', 'right_recall', 'right_f1', 'left_precision', 'left_recall', 'left_f1']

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

def eval_subject(model_name, X_sess1, y_sess1, X_sess2, y_sess2, epochs, batch_size, lr, device, use_flip=False, use_recomb=False, recomb_segments=5) -> dict:
    X_train, y_train = (X_sess1, y_sess1)
    if use_flip or use_recomb:
        X_train, y_train = build_augmented_trainset(X_sess1, y_sess1, use_flip, use_recomb, recomb_segments)
    acc, pred, y_true = train_and_eval(model_name, X_train, y_train, X_sess2, y_sess2, epochs=epochs, batch_size=batch_size, lr=lr, device=device, return_predictions=True)
    return per_class_metrics(y_true, pred)

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--cache-dir', type=str, default='./cache')
    ap.add_argument('--subjects', type=str, default='1-5')
    ap.add_argument('--model', type=str, default='shallow', choices=['shallow', 'eegnet', 'eegtcnet'])
    ap.add_argument('--aug', type=str, default='none', choices=['none', 'flip', 'recomb', 'both'])
    ap.add_argument('--recomb-segments', type=int, default=5)
    ap.add_argument('--epochs', type=int, default=100)
    ap.add_argument('--batch-size', type=int, default=32)
    ap.add_argument('--lr', type=float, default=0.001)
    ap.add_argument('--results-csv', type=str, default=None)
    args = ap.parse_args()
    use_flip = args.aug in ('flip', 'both')
    use_recomb = args.aug in ('recomb', 'both')
    csv_path = args.results_csv or f'./results_classbalance_{args.model}_aug{args.aug}_epochs{args.epochs}.csv'
    device = get_device()
    print(f'device: {device}')
    print(f'모델={args.model}  증강={args.aug}')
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
            print(f'[subj{subj:02d}] (이미 완료, 건너뜀) acc={m['accuracy']:5.1f}%  Right(P/R/F1)={m['right_precision']:5.1f}/{m['right_recall']:5.1f}/{m['right_f1']:5.1f}  Left(P/R/F1)={m['left_precision']:5.1f}/{m['left_recall']:5.1f}/{m['left_f1']:5.1f}')
            continue
        m = eval_subject(args.model, d['sess1_X'], d['sess1_y'], d['sess2_X'], d['sess2_y'], args.epochs, args.batch_size, args.lr, device, use_flip, use_recomb, args.recomb_segments)
        rows.append(m)
        print(f'[subj{subj:02d}] acc={m['accuracy']:5.1f}%  Right(P/R/F1)={m['right_precision']:5.1f}/{m['right_recall']:5.1f}/{m['right_f1']:5.1f}  Left(P/R/F1)={m['left_precision']:5.1f}/{m['left_recall']:5.1f}/{m['left_f1']:5.1f}')
        append_result_csv_full(csv_path, subj, m)
    if rows:

        def summarize(key):
            vals = [r[key] for r in rows]
            return (np.mean(vals), np.std(vals))
        print(f'\n=== {args.model} (aug={args.aug}) 클래스별 요약 (평균 ± 표준편차, {len(rows)}명) ===')
        acc_m, acc_s = summarize('accuracy')
        print(f'Accuracy      : {acc_m:5.1f} ± {acc_s:4.1f}')
        for cls in ('right', 'left'):
            p_m, p_s = summarize(f'{cls}_precision')
            r_m, r_s = summarize(f'{cls}_recall')
            f_m, f_s = summarize(f'{cls}_f1')
            print(f'{cls.capitalize():5s} Precision={p_m:5.1f}±{p_s:4.1f}  Recall={r_m:5.1f}±{r_s:4.1f}  F1={f_m:5.1f}±{f_s:4.1f}')
        right_recall_m, _ = summarize('right_recall')
        left_recall_m, _ = summarize('left_recall')
        gap = abs(right_recall_m - left_recall_m)
        print(f'\nRight/Left recall 격차: {gap:.1f}%p', end='  ')
        if gap <= 10:
            print('(균형 양호)')
        else:
            print('(격차 큼 - 한쪽 클래스로 예측이 쏠리는 경향 있음, 확인 필요)')
    if failed:
        print(f'\n캐시 없어서 스킵된 피험자: {failed}')
if __name__ == '__main__':
    main()
