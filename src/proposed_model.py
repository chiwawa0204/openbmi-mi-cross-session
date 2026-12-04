import argparse
import os
import time
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import precision_recall_fscore_support
from baseline_dl import load_subject, parse_subject_list, get_device
from augment_dl import build_augmented_trainset, load_done_subjects, append_result_csv
from domain_adaptation import train_da, evaluate, recalibrate_batchnorm, apply_channel_scaler

def per_class_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, labels=[0, 1], zero_division=0)
    acc = float(np.mean(y_true == y_pred)) * 100
    return {'accuracy': acc, 'right_precision': precision[0] * 100, 'right_recall': recall[0] * 100, 'right_f1': f1[0] * 100, 'left_precision': precision[1] * 100, 'left_recall': recall[1] * 100, 'left_f1': f1[1] * 100}

def eval_subject_proposed(X_sess1, y_sess1, X_sess2, y_sess2, args, device, seed=0):
    backbone = getattr(args, 'backbone', 'customtcn')
    X_src_aug, y_src_aug = build_augmented_trainset(X_sess1, y_sess1, use_flip=True, use_recomb=True, recomb_segments=args.recomb_segments, seed=seed)
    model, (mean, std) = train_da(X_src_aug, y_src_aug, X_sess2, epochs=args.epochs, batch_size=args.batch_size, lr=args.lr, lambda_da=args.lambda_da, warmup_epochs=args.warmup_epochs, confidence_threshold=args.confidence_threshold, ema_momentum=args.ema_momentum, device=device, backbone=backbone, seed=seed)
    if getattr(args, 'use_adabn', False):
        X_sess2_norm = apply_channel_scaler(X_sess2, mean, std)
        model = recalibrate_batchnorm(model, X_sess2_norm, device, seed=seed)
    acc, pred, y_true, probs = evaluate(model, X_sess2, y_sess2, mean, std, device, return_probs=True)
    metrics = per_class_metrics(y_true, pred)
    if args.skip_cv:
        return (metrics, None, probs, y_true)
    X_pool = np.concatenate([X_sess1, X_sess2], axis=0)
    y_pool = np.concatenate([y_sess1, y_sess2], axis=0)
    skf = StratifiedKFold(n_splits=args.n_folds, shuffle=True, random_state=seed)
    cv_accs = []
    for tr_idx, te_idx in skf.split(X_pool, y_pool):
        X_tr_aug, y_tr_aug = build_augmented_trainset(X_pool[tr_idx], y_pool[tr_idx], use_flip=True, use_recomb=True, recomb_segments=args.recomb_segments, seed=seed)
        m, (mn, sd) = train_da(X_tr_aug, y_tr_aug, X_pool[te_idx], epochs=args.epochs, batch_size=args.batch_size, lr=args.lr, lambda_da=args.lambda_da, warmup_epochs=args.warmup_epochs, confidence_threshold=args.confidence_threshold, ema_momentum=args.ema_momentum, device=device, backbone=backbone, seed=seed)
        if getattr(args, 'use_adabn', False):
            X_te_norm = apply_channel_scaler(X_pool[te_idx], mn, sd)
            m = recalibrate_batchnorm(m, X_te_norm, device, seed=seed)
        a = evaluate(m, X_pool[te_idx], y_pool[te_idx], mn, sd, device)
        cv_accs.append(a)
    return (metrics, float(np.mean(cv_accs)), probs, y_true)

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--cache-dir', type=str, default='./cache')
    ap.add_argument('--subjects', type=str, default='1-20', help='하이퍼파라미터 탐색은 15명 이상 권장 (5명 표본은 재현 안 될 수 있음, 이미 확인된 문제)')
    ap.add_argument('--recomb-segments', type=int, default=5)
    ap.add_argument('--epochs', type=int, default=100)
    ap.add_argument('--batch-size', type=int, default=32)
    ap.add_argument('--lr', type=float, default=0.001)
    ap.add_argument('--lambda-da', type=float, default=0.05)
    ap.add_argument('--warmup-epochs', type=int, default=15)
    ap.add_argument('--confidence-threshold', type=float, default=0.8)
    ap.add_argument('--ema-momentum', type=float, default=0.9)
    ap.add_argument('--backbone', type=str, default='customtcn', choices=['customtcn', 'shallowconvnet'], help='customtcn(기본, 지금까지 쓰던 자체 구현) 또는 shallowconvnet(실제 ShallowConvNet, 증강 실험과 backbone을 통일하고 싶을 때)')
    ap.add_argument('--seed', type=int, default=0, help='모델 가중치 초기화·배치 셔플 시드. 안정성 확인을 위해 0,1,2 등으로 바꿔가며 여러 번 실행 권장')
    ap.add_argument('--n-folds', type=int, default=5, help='최종본은 10 권장 (지금까지 스크립트 간 fold 수 혼재 통일)')
    ap.add_argument('--skip-cv', action='store_true')
    ap.add_argument('--results-csv', type=str, default=None)
    ap.add_argument('--save-probs-dir', type=str, default=None, help='지정하면 피험자별 softmax 확률(.npz)을 이 폴더에 저장. 여러 seed로 각각 실행해서 저장한 뒤 soft-voting 앙상블에 사용.')
    ap.add_argument('--use-adabn', action='store_true', help='평가 직전 BatchNorm 통계를 Session2(target)로 재보정 (AdaBN). 백본/증강/DA loss는 그대로, 학습된 가중치도 그대로 - inference 단계 추가 보정만.')
    args = ap.parse_args()
    csv_path = args.results_csv or f'./results_proposed_lambda{args.lambda_da}_warmup{args.warmup_epochs}_folds{args.n_folds}_epochs{args.epochs}_bb{args.backbone}_seed{args.seed}.csv'
    device = get_device()
    print(f'device: {device}')
    print(f'Proposed model 설정: 증강(flip+recomb) + DA(lambda={args.lambda_da}, warmup={args.warmup_epochs}, conf={args.confidence_threshold})  n_folds={args.n_folds}')
    print(f'결과 저장 경로: {csv_path} (중간에 꺼져도 이어서 진행됩니다)')
    if len(parse_subject_list(args.subjects)) <= 5:
        print('경고: 5명 이하 표본입니다. 이 결과만으로 하이퍼파라미터를 확정하지 마세요 (지난 실험에서 5명 결과가 54명으로 재현되지 않은 사례 있음).')
    subjects = parse_subject_list(args.subjects)
    done = load_done_subjects(csv_path)
    if done:
        print(f'이미 완료된 피험자 {len(done)}명 발견 -> 건너뛰고 이어서 진행합니다: {sorted(done.keys())}')
    accs, cvs = ([], [])
    right_recalls, left_recalls = ([], [])
    failed = []
    for subj in subjects:
        if subj in done:
            acc, cv = done[subj]
            accs.append(acc)
            if cv is not None:
                cvs.append(cv)
            print(f'[subj{subj:02d}] (이미 완료, 건너뜀) acc={acc:5.1f}%' + (f'  cv={cv:5.1f}%' if cv is not None else ''))
            continue
        try:
            d = load_subject(args.cache_dir, subj)
        except FileNotFoundError:
            failed.append(subj)
            continue
        t0 = time.time()
        metrics, cv, probs, y_true = eval_subject_proposed(d['sess1_X'], d['sess1_y'], d['sess2_X'], d['sess2_y'], args, device, seed=args.seed)
        elapsed = time.time() - t0
        if args.save_probs_dir:
            os.makedirs(args.save_probs_dir, exist_ok=True)
            out_path = os.path.join(args.save_probs_dir, f'subj{subj:02d}_seed{args.seed}.npz')
            np.savez(out_path, probs=probs, y_true=y_true)
        line = f'[subj{subj:02d}] acc={metrics['accuracy']:5.1f}%  R(P/R/F1)={metrics['right_precision']:.1f}/{metrics['right_recall']:.1f}/{metrics['right_f1']:.1f}  L(P/R/F1)={metrics['left_precision']:.1f}/{metrics['left_recall']:.1f}/{metrics['left_f1']:.1f}'
        if cv is not None:
            line += f'  cv={cv:5.1f}%'
        line += f'  ({elapsed:.1f}s)'
        print(line)
        accs.append(metrics['accuracy'])
        right_recalls.append(metrics['right_recall'])
        left_recalls.append(metrics['left_recall'])
        if cv is not None:
            cvs.append(cv)
        append_result_csv(csv_path, subj, metrics['accuracy'], cv)
    if accs:
        print(f'\n=== Proposed model 요약 ({len(accs)}명) ===')
        print(f'Accuracy(Se1->Se2): {np.mean(accs):.1f}% ± {np.std(accs):.1f}')
        if cvs:
            print(f'CV_Accuracy({args.n_folds}-fold): {np.mean(cvs):.1f}% ± {np.std(cvs):.1f}')
        if right_recalls:
            gap = abs(np.mean(right_recalls) - np.mean(left_recalls))
            print(f'Right recall: {np.mean(right_recalls):.1f}%  Left recall: {np.mean(left_recalls):.1f}%  격차: {gap:.1f}%p  ({('균형 양호' if gap <= 10 else '격차 큼')})')
        print('\n비교 대상:')
        print('  baseline(증강 없음)   Accuracy=64.5%  CV_Accuracy=70.3%')
        print('  +증강(both)           Accuracy=67.7%  CV_Accuracy=70.6%')
        print('  +DA만(λ=0.05, 54명)   Accuracy=64.4%  CV_Accuracy=68.6%')
        print('  목표(PPT)             Accuracy 또는 CV_Accuracy 0.72')
    if failed:
        print(f'\n캐시 없어서 스킵된 피험자: {failed}')
if __name__ == '__main__':
    main()
