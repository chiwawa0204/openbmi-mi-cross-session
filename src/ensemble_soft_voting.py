import argparse
import glob
import os
import re
import numpy as np

def load_subject_seed_probs(probs_dir, subj, seed):
    path = os.path.join(probs_dir, f'subj{subj:02d}_seed{seed}.npz')
    if not os.path.exists(path):
        return None
    d = np.load(path)
    return (d['probs'], d['y_true'])

def discover_subjects(probs_dir):
    files = glob.glob(os.path.join(probs_dir, 'subj*_seed*.npz'))
    subjects = set()
    for f in files:
        m = re.match('subj(\\d+)_seed(\\d+)\\.npz', os.path.basename(f))
        if m:
            subjects.add(int(m.group(1)))
    return sorted(subjects)

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--probs-dir', type=str, required=True)
    ap.add_argument('--seeds', type=str, default='0,1,2')
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(',')]
    subjects = discover_subjects(args.probs_dir)
    if not subjects:
        print(f"'{args.probs_dir}'에서 확률 파일을 찾지 못했습니다. --save-probs-dir 옵션으로 proposed_model.py를 먼저 돌리셨는지 확인하세요.")
        return
    print(f'발견된 피험자 수: {len(subjects)}  |  사용할 seed: {seeds}\n')
    print(f'{'subj':>5} | ' + ' | '.join((f'seed{s}' for s in seeds)) + f' | {'단순평균(참고)':>12} | {'soft-voting(진짜)':>16}')
    print('-' * (10 + 9 * len(seeds) + 34))
    per_seed_accs = {s: [] for s in seeds}
    naive_avg_accs = []
    ensemble_accs = []
    missing = []
    for subj in subjects:
        seed_probs = []
        seed_accs_this_subj = []
        y_true_ref = None
        ok = True
        for s in seeds:
            res = load_subject_seed_probs(args.probs_dir, subj, s)
            if res is None:
                ok = False
                break
            probs, y_true = res
            if y_true_ref is None:
                y_true_ref = y_true
            elif not np.array_equal(y_true_ref, y_true):
                print(f'[subj{subj:02d}] 경고: seed 간 y_true 순서가 다름 - 스킵')
                ok = False
                break
            seed_probs.append(probs)
            acc_s = float(np.mean(probs.argmax(axis=1) == y_true)) * 100
            per_seed_accs[s].append(acc_s)
            seed_accs_this_subj.append(acc_s)
        if not ok:
            missing.append(subj)
            continue
        mean_probs = np.mean(seed_probs, axis=0)
        ensemble_pred = mean_probs.argmax(axis=1)
        ensemble_acc = float(np.mean(ensemble_pred == y_true_ref)) * 100
        naive_avg = float(np.mean(seed_accs_this_subj))
        naive_avg_accs.append(naive_avg)
        ensemble_accs.append(ensemble_acc)
        seed_str = ' | '.join((f'{a:5.1f}' for a in seed_accs_this_subj))
        print(f'{subj:5d} | {seed_str} | {naive_avg:12.1f} | {ensemble_acc:16.1f}')
    if missing:
        print(f'\n확률 파일이 없거나 불일치해서 제외된 피험자: {missing}')
    if ensemble_accs:
        print(f'\n=== 전체 평균 ({len(ensemble_accs)}명) ===')
        for s in seeds:
            print(f'  seed{s} 단독: {np.mean(per_seed_accs[s]):.2f}%')
        print(f'  단순 숫자 평균(가짜 앙상블, 참고용): {np.mean(naive_avg_accs):.2f}%')
        print(f'  soft-voting(진짜 앙상블):          {np.mean(ensemble_accs):.2f}%')
        gain = np.mean(ensemble_accs) - np.mean(naive_avg_accs)
        print(f'  진짜 앙상블 효과(단순평균 대비): {gain:+.2f}%p')
if __name__ == '__main__':
    main()
