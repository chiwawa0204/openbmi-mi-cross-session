import argparse
import csv
import os
import subprocess
import sys
import time

def log(msg: str, log_file: str):
    ts = time.strftime('%Y-%m-%d %H:%M:%S')
    line = f'[{ts}] {msg}'
    print(line, flush=True)
    with open(log_file, 'a', encoding='utf-8') as f:
        f.write(line + '\n')

def run_cmd(cmd: list, log_file: str) -> int:
    log(f'실행: {' '.join(cmd)}', log_file)
    result = subprocess.run(cmd)
    if result.returncode != 0:
        log(f'경고: 명령이 비정상 종료됨 (code={result.returncode})', log_file)
    return result.returncode

def read_mean_accuracy(csv_path: str):
    if not os.path.exists(csv_path):
        return (None, 0)
    accs = []
    with open(csv_path, newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                accs.append(float(row['accuracy']))
            except (KeyError, ValueError, TypeError):
                continue
    if not accs:
        return (None, 0)
    return (sum(accs) / len(accs), len(accs))

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--cache-dir', type=str, default='./cache')
    ap.add_argument('--subjects', type=str, default='all')
    ap.add_argument('--lambda-candidates', type=str, default='0.01,0.02,0.05,0.1', help='쉼표로 구분된 lambda 후보 목록 (기본: 0.01,0.02,0.05,0.1)')
    ap.add_argument('--epochs', type=int, default=100)
    ap.add_argument('--final-folds', type=int, default=10)
    ap.add_argument('--warmup-epochs', type=int, default=15)
    ap.add_argument('--log-file', type=str, default='./pipeline_log.txt')
    ap.add_argument('--proposed-script', type=str, default='proposed_model.py')
    ap.add_argument('--backbone', type=str, default='customtcn', choices=['customtcn', 'shallowconvnet'], help='customtcn(기본, 자체 구현) 또는 shallowconvnet(실제 ShallowConvNet, PPT 스펙과 일치)')
    args = ap.parse_args()
    candidates = [float(x) for x in args.lambda_candidates.split(',')]
    log('=== 전체 파이프라인 시작 ===', args.log_file)
    log(f'lambda 후보: {candidates}', args.log_file)
    log(f'대상 피험자: {args.subjects}', args.log_file)
    stage1_csvs = {}
    for lam in candidates:
        csv_path = f'./results_proposed_stage1_lambda{lam}_epochs{args.epochs}_bb{args.backbone}.csv'
        stage1_csvs[lam] = csv_path
        log(f'[1단계] lambda={lam} 시작 (skip-cv, backbone={args.backbone})', args.log_file)
        cmd = [sys.executable, args.proposed_script, '--cache-dir', args.cache_dir, '--subjects', args.subjects, '--lambda-da', str(lam), '--warmup-epochs', str(args.warmup_epochs), '--epochs', str(args.epochs), '--backbone', args.backbone, '--skip-cv', '--results-csv', csv_path]
        run_cmd(cmd, args.log_file)
        mean_acc, n = read_mean_accuracy(csv_path)
        log(f'[1단계] lambda={lam} 완료 - 평균 accuracy={mean_acc}  (n={n})', args.log_file)
    log('=== 2단계: 최적 lambda 선정 ===', args.log_file)
    best_lambda, best_acc = (None, -1.0)
    for lam in candidates:
        mean_acc, n = read_mean_accuracy(stage1_csvs[lam])
        log(f'  lambda={lam}: 평균 accuracy={mean_acc}  (n={n})', args.log_file)
        if mean_acc is not None and mean_acc > best_acc:
            best_acc = mean_acc
            best_lambda = lam
    if best_lambda is None:
        log('오류: 유효한 결과가 하나도 없어 최적 lambda를 정할 수 없습니다. 1단계 로그를 확인하고 수동으로 진행하세요.', args.log_file)
        return
    log(f'선정된 lambda = {best_lambda}  (평균 accuracy {best_acc:.1f}%)', args.log_file)
    final_csv = f'./results_proposed_FINAL_lambda{best_lambda}_folds{args.final_folds}_epochs{args.epochs}_bb{args.backbone}.csv'
    log(f'[3단계] 최종 실행: lambda={best_lambda}, {args.final_folds}-fold CV, backbone={args.backbone}', args.log_file)
    cmd = [sys.executable, args.proposed_script, '--cache-dir', args.cache_dir, '--subjects', args.subjects, '--lambda-da', str(best_lambda), '--warmup-epochs', str(args.warmup_epochs), '--epochs', str(args.epochs), '--backbone', args.backbone, '--n-folds', str(args.final_folds), '--results-csv', final_csv]
    run_cmd(cmd, args.log_file)
    log('=== 전체 파이프라인 완료 ===', args.log_file)
    log(f'최종 결과 파일: {final_csv}', args.log_file)
    log(f'1단계 비교용 파일들: {list(stage1_csvs.values())}', args.log_file)
if __name__ == '__main__':
    main()
