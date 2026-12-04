import argparse
import os
import time
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import precision_recall_fscore_support
from baseline_dl import load_subject, parse_subject_list, get_device
from augment_dl import load_done_subjects, append_result_csv
from domain_adaptation import evaluate
from ckrlnet_augment import build_augmented_trainset_ckrlnet
from wasserstein_da import train_ckrlnet_da

def per_class_metrics(y_true, y_pred):
    precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, labels=[0, 1], zero_division=0)
    acc = float(np.mean(y_true == y_pred)) * 100
    return {'accuracy': acc, 'right_precision': precision[0] * 100, 'right_recall': recall[0] * 100, 'right_f1': f1[0] * 100, 'left_precision': precision[1] * 100, 'left_recall': recall[1] * 100, 'left_f1': f1[1] * 100}

def eval_subject_ckrlnet(X_sess1, y_sess1, X_sess2, y_sess2, args, device, seed=0):
    X_src_aug, y_src_aug = build_augmented_trainset_ckrlnet(X_sess1, y_sess1, n_segments=args.n_segments, seed=seed)
    model, (mean, std) = train_ckrlnet_da(X_src_aug, y_src_aug, X_sess2, epochs=args.epochs, batch_size=args.batch_size, lr=args.lr, lambda_wd=args.lambda_wd, warmup_epochs=args.warmup_epochs, confidence_threshold=args.confidence_threshold, ca_weight=args.ca_weight, n_critic=args.n_critic, device=device, seed=seed)
    acc, pred, y_true, probs = evaluate(model, X_sess2, y_sess2, mean, std, device, return_probs=True)
    metrics = per_class_metrics(y_true, pred)
    if args.skip_cv:
        return (metrics, None, probs, y_true)
    X_pool = np.concatenate([X_sess1, X_sess2], axis=0)
    y_pool = np.concatenate([y_sess1, y_sess2], axis=0)
    skf = StratifiedKFold(n_splits=args.n_folds, shuffle=True, random_state=seed)
    cv_accs = []
    for tr_idx, te_idx in skf.split(X_pool, y_pool):
        X_tr_aug, y_tr_aug = build_augmented_trainset_ckrlnet(X_pool[tr_idx], y_pool[tr_idx], n_segments=args.n_segments, seed=seed)
        m, (mn, sd) = train_ckrlnet_da(X_tr_aug, y_tr_aug, X_pool[te_idx], epochs=args.epochs, batch_size=args.batch_size, lr=args.lr, lambda_wd=args.lambda_wd, warmup_epochs=args.warmup_epochs, confidence_threshold=args.confidence_threshold, ca_weight=args.ca_weight, n_critic=args.n_critic, device=device, seed=seed)
        a = evaluate(m, X_pool[te_idx], y_pool[te_idx], mn, sd, device)
        cv_accs.append(a)
    return (metrics, float(np.mean(cv_accs)), probs, y_true)

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--cache-dir', type=str, default='./cache')
    ap.add_argument('--subjects', type=str, default='all')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--epochs', type=int, default=50, help='논문 기본값은 250이지만, 기존 54명 전체 그리드 서치로 검증된 값(50)을 기본으로 사용')
    ap.add_argument('--batch-size', type=int, default=32)
    ap.add_argument('--lr', type=float, default=0.001, help='논문 기본값은 0.01이지만, 기존에 검증해온 값(1e-3)을 기본으로 사용')
    ap.add_argument('--n-segments', type=int, default=5, help='논문 기본값은 8이지만, 기존에 검증해온 값(5, 250의 약수)을 기본으로 사용. 250을 8등분하려면 --n-segments 8로 직접 지정')
    ap.add_argument('--confidence-threshold', type=float, default=0.8, help='논문 기본값은 0.9이지만, 54명 전체 그리드 서치 결과 검증된 값(0.8)을 기본으로 사용')
    ap.add_argument('--lambda-wd', type=float, default=0.02, help='기존 center-alignment용 lambda 탐색에서 검증된 값(0.02)을 Wasserstein 항 가중치 기본값으로 재사용. 다만 논문에서 λ는 Wasserstein 항 전용이라 역할이 다르므로, 그대로 최적이라는 보장은 없음 - 별도 재탐색 권장')
    ap.add_argument('--ca-weight', type=float, default=1.0, help='center alignment 항 가중치 (논문 미명시, 기본 1.0)')
    ap.add_argument('--warmup-epochs', type=int, default=15, help='기존 54명 전체 그리드 서치로 검증된 값(15)을 기본으로 사용')
    ap.add_argument('--n-critic', type=int, default=5, help='critic 업데이트 반복 횟수 (WGAN 관례, 논문 미명시)')
    ap.add_argument('--n-folds', type=int, default=10)
    ap.add_argument('--skip-cv', action='store_true')
    ap.add_argument('--results-csv', type=str, default=None)
    ap.add_argument('--save-probs-dir', type=str, default=None, help='지정하면 피험자별 softmax 확률(.npz)을 이 폴더에 저장. 기존 방법(center-alignment)과의 교차 앙상블에 사용.')
    args = ap.parse_args()
    device = get_device()
    print(f'device: {device}')
    print(f'CKRLNet(Guo et al. 2025) 재현 설정: 증강(flip+recomb S={args.n_segments}) + DA(Wasserstein critic, lambda_wd={args.lambda_wd}, warmup={args.warmup_epochs}, conf={args.confidence_threshold}, ca_weight={args.ca_weight})  epochs={args.epochs}')
    subjects = parse_subject_list(args.subjects)
    csv_path = args.results_csv or f'./results_ckrlnet_lambda{args.lambda_wd}_seg{args.n_segments}_conf{args.confidence_threshold}_epochs{args.epochs}_seed{args.seed}.csv'
    print(f'결과 저장 경로: {csv_path} (중간에 꺼져도 이어서 진행됩니다)')
    done = load_done_subjects(csv_path)
    if done:
        print(f'이미 완료된 피험자 {len(done)}명 발견 -> 건너뛰고 이어서 진행합니다')
    accs, rights, lefts = ([], [], [])
    for subj in subjects:
        if subj in done:
            continue
        d = load_subject(args.cache_dir, subj)
        t0 = time.time()
        metrics, cv, probs, y_true = eval_subject_ckrlnet(d['sess1_X'], d['sess1_y'], d['sess2_X'], d['sess2_y'], args, device, seed=args.seed)
        elapsed = time.time() - t0
        if args.save_probs_dir:
            os.makedirs(args.save_probs_dir, exist_ok=True)
            out_path = os.path.join(args.save_probs_dir, f'subj{subj:02d}_seed{args.seed}.npz')
            np.savez(out_path, probs=probs, y_true=y_true)
        append_result_csv(csv_path, subj, metrics['accuracy'], cv)
        accs.append(metrics['accuracy'])
        rights.append(metrics['right_recall'])
        lefts.append(metrics['left_recall'])
        cv_str = f'  cv= {cv:.1f}%' if cv is not None else ''
        print(f'[subj{subj:02d}] acc= {metrics['accuracy']:.1f}%  R(P/R/F1)={metrics['right_precision']:.1f}/{metrics['right_recall']:.1f}/{metrics['right_f1']:.1f}  L(P/R/F1)={metrics['left_precision']:.1f}/{metrics['left_recall']:.1f}/{metrics['left_f1']:.1f}{cv_str}  ({elapsed:.1f}s)')
    if accs:
        print(f'\n=== CKRLNet 재현 요약 ({len(accs)}명) ===')
        print(f'Accuracy(Se1->Se2): {np.mean(accs):.1f}% ± {np.std(accs):.1f}')
        gap = abs(np.mean(rights) - np.mean(lefts))
        print(f'Right recall: {np.mean(rights):.1f}%  Left recall: {np.mean(lefts):.1f}%  격차: {gap:.1f}%p')
if __name__ == '__main__':
    main()
