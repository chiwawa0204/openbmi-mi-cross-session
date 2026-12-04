import argparse
import csv
import itertools
import os
import subprocess
import sys
import time

def run_one(cache_dir, subjects, epochs, lam, n_critic, ca_weight, results_dir, seed=0):
    csv_path = os.path.join(results_dir, f'grid_lam{lam}_ncrit{n_critic}_ca{ca_weight}.csv')
    if os.path.exists(csv_path):
        os.remove(csv_path)
    cmd = [sys.executable, 'proposed_model_ckrlnet.py', '--cache-dir', cache_dir, '--subjects', subjects, '--lambda-wd', str(lam), '--n-critic', str(n_critic), '--ca-weight', str(ca_weight), '--seed', str(seed), '--skip-cv', '--results-csv', csv_path]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(f'  [실패] lambda_wd={lam} n_critic={n_critic} ca_weight={ca_weight}')
        print(result.stderr[-1000:])
        return None
    if not os.path.exists(csv_path):
        print(f'  [경고] 결과 CSV가 생성되지 않음: {csv_path}')
        return None
    accs = []
    with open(csv_path, newline='') as f:
        reader = csv.DictReader(f)
        for row in reader:
            accs.append(float(row['accuracy']))
    return (sum(accs) / len(accs), len(accs)) if accs else (None, 0)

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--cache-dir', type=str, default='./cache')
    ap.add_argument('--subjects', type=str, default='1-20', help='스크리닝용 표본 (기본 20명, 전체는 all)')
    ap.add_argument('--epochs', type=int, default=50)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--results-dir', type=str, default='./grid_search_ckrlnet_results')
    ap.add_argument('--lambda-grid', type=str, default='0.01,0.02,0.05,0.1')
    ap.add_argument('--n-critic-grid', type=str, default='5', help='기본은 고정(5), 필요시 콤마로 여러 값')
    ap.add_argument('--ca-weight-grid', type=str, default='1.0', help='기본은 고정(1.0), 필요시 콤마로 여러 값')
    args = ap.parse_args()
    os.makedirs(args.results_dir, exist_ok=True)
    lambda_grid = [float(x) for x in args.lambda_grid.split(',')]
    n_critic_grid = [int(x) for x in args.n_critic_grid.split(',')]
    ca_weight_grid = [float(x) for x in args.ca_weight_grid.split(',')]
    combos = list(itertools.product(lambda_grid, n_critic_grid, ca_weight_grid))
    print(f'대상: {args.subjects}  |  seed={args.seed}')
    print(f'grid: lambda_wd={lambda_grid}  n_critic={n_critic_grid}  ca_weight={ca_weight_grid}')
    print(f'총 {len(combos)}개 조합\n')
    results = []
    t_start = time.time()
    for i, (lam, n_crit, ca_w) in enumerate(combos, 1):
        t0 = time.time()
        print(f'[{i}/{len(combos)}] lambda_wd={lam} n_critic={n_crit} ca_weight={ca_w} ...', end=' ', flush=True)
        mean_acc, n = run_one(args.cache_dir, args.subjects, args.epochs, lam, n_crit, ca_w, args.results_dir, args.seed)
        elapsed = time.time() - t0
        if mean_acc is not None:
            print(f'평균 accuracy({n}명) = {mean_acc:.2f}%  ({elapsed:.0f}s)')
            results.append((lam, n_crit, ca_w, mean_acc))
        else:
            print(f'스킵 ({elapsed:.0f}s)')
        done = i
        total_elapsed = time.time() - t_start
        remaining = (len(combos) - done) * (total_elapsed / done)
        print(f'    -> 누적 {total_elapsed / 60:.1f}분 경과, 남은 예상 {remaining / 60:.1f}분')
    if not results:
        print('결과 없음.')
        return
    results.sort(key=lambda r: -r[3])
    print('\n=== 그리드 서치 결과 (accuracy 내림차순) ===')
    print(f'{'lambda_wd':>10} | {'n_critic':>9} | {'ca_weight':>9} | {'평균 acc':>10}')
    for lam, n_crit, ca_w, acc in results:
        print(f'{lam:10.3f} | {n_crit:9d} | {ca_w:9.2f} | {acc:10.2f}')
    best = results[0]
    print(f'\n최적 조합: lambda_wd={best[0]}, n_critic={best[1]}, ca_weight={best[2]}  (accuracy {best[3]:.2f}%)')
    print('주의: 스크리닝용 표본 결과입니다. 유망하면 --subjects all --seed 1, 2로 재검증 후 채택하세요.')
if __name__ == '__main__':
    main()
