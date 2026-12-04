import argparse
import os
import sys
import time
import numpy as np
from scipy.io import loadmat
from scipy.signal import butter, filtfilt, iirnotch, resample_poly
try:
    import requests
except ImportError:
    sys.exit('requests가 필요합니다: pip install requests')
BASE_URL = 'https://s3.ap-northeast-1.wasabisys.com/gigadb-datasets/live/pub/10.5524/100001_101000/100542/'
SRC_FS = 1000.0
TARGET_FS = 100.0
NOTCH_FREQ = 60.0
BANDPASS = (8.0, 30.0)
EPOCH_START_S = 1.0
EPOCH_END_S = 3.5
MOTOR_CHANNELS = ['FC5', 'FC3', 'FC1', 'FC2', 'FC4', 'FC6', 'C5', 'C3', 'C1', 'Cz', 'C2', 'C4', 'C6', 'CP5', 'CP3', 'CP1', 'CPz', 'CP2', 'CP4', 'CP6']
LR_FLIP_PAIRS = [('FC5', 'FC6'), ('FC3', 'FC4'), ('FC1', 'FC2'), ('C5', 'C6'), ('C3', 'C4'), ('C1', 'C2'), ('CP5', 'CP6'), ('CP3', 'CP4'), ('CP1', 'CP2')]

def mat_url(session: int, subject: int) -> str:
    return f'{BASE_URL}session{session}/s{subject}/sess{session:02d}_subj{subject:02d}_EEG_MI.mat'

def download_if_needed(session: int, subject: int, data_dir: str) -> str:
    os.makedirs(data_dir, exist_ok=True)
    local_path = os.path.join(data_dir, f'sess{session:02d}_subj{subject:02d}_EEG_MI.mat')
    if os.path.exists(local_path):
        return local_path
    url = mat_url(session, subject)
    print(f'  downloading subj{subject:02d} session{session} ... ', end='', flush=True)
    t0 = time.time()
    with requests.get(url, stream=True, timeout=120) as r:
        r.raise_for_status()
        tmp_path = local_path + '.part'
        with open(tmp_path, 'wb') as f:
            for chunk in r.iter_content(chunk_size=1 << 20):
                f.write(chunk)
        os.rename(tmp_path, local_path)
    print(f'done ({time.time() - t0:.1f}s)')
    return local_path

def _scalar(v):
    return np.asarray(v).squeeze().item()

def _str(v):
    return str(np.asarray(v).squeeze().item()).strip()

def _1d_int(v):
    return np.asarray(v).squeeze().astype(np.int64).reshape(-1)

def parse_run(mat_dict: dict, var_name: str) -> dict:
    rec = mat_dict[var_name][0, 0]
    fs = _scalar(rec['fs'])
    x = np.asarray(rec['x'], dtype=np.float64)
    t = _1d_int(rec['t'])
    y_dec = _1d_int(rec['y_dec'])
    chan_raw = np.ravel(rec['chan'])
    chan_names = [np.squeeze(c).item().strip() for c in chan_raw]
    label_map = {1: 'right_hand', 2: 'left_hand'}
    try:
        class_field = rec['class']
        parsed = {}
        for row in class_field:
            v, c = (row[0], row[1])
            parsed[int(_scalar(v))] = _str(c).lower()
        if parsed:
            label_map = parsed
    except Exception:
        pass
    return dict(fs=fs, x=x, t=t, y_dec=y_dec, chan_names=chan_names, label_map=label_map)

def load_session_runs(mat_path: str) -> tuple:
    mat = loadmat(mat_path)
    train = parse_run(mat, 'EEG_MI_train')
    test = parse_run(mat, 'EEG_MI_test')
    return (train, test)

def filter_continuous(x: np.ndarray, fs: float) -> np.ndarray:
    b_notch, a_notch = iirnotch(w0=NOTCH_FREQ, Q=30.0, fs=fs)
    x = filtfilt(b_notch, a_notch, x, axis=0)
    b_band, a_band = butter(5, BANDPASS, btype='band', fs=fs)
    x = filtfilt(b_band, a_band, x, axis=0)
    return x

def resample_continuous(x: np.ndarray, src_fs: float, tgt_fs: float) -> np.ndarray:
    ratio = tgt_fs / src_fs
    down = round(src_fs / tgt_fs)
    if abs(down - src_fs / tgt_fs) > 1e-06:
        raise ValueError(f'src_fs/tgt_fs가 정수비가 아님: {src_fs}/{tgt_fs}')
    return resample_poly(x, up=1, down=down, axis=0)

def epoch_run(run: dict, channel_index: list) -> tuple:
    fs = run['fs']
    x = filter_continuous(run['x'], fs)
    x = resample_continuous(x, fs, TARGET_FS)
    onset_100hz = np.round((run['t'] - 1) / (fs / TARGET_FS)).astype(int)
    start_off = int(round(EPOCH_START_S * TARGET_FS))
    end_off = int(round(EPOCH_END_S * TARGET_FS))
    n_samples_epoch = end_off - start_off
    n_trials = len(onset_100hz)
    n_ch = len(channel_index)
    X = np.zeros((n_trials, n_ch, n_samples_epoch), dtype=np.float32)
    for i, onset in enumerate(onset_100hz):
        s0 = onset + start_off
        s1 = onset + end_off
        if s0 < 0 or s1 > x.shape[0]:
            raise ValueError(f'epoch 범위가 신호 길이를 벗어남 (trial {i}): [{s0}:{s1}] vs len {x.shape[0]}')
        seg = x[s0:s1, channel_index]
        X[i] = seg.T
    y = np.array([0 if run['label_map'].get(int(v), '').startswith('right') else 1 for v in run['y_dec']], dtype=np.int64)
    return (X, y)

def get_channel_index(chan_names: list) -> list:
    lower_map = {c.lower(): i for i, c in enumerate(chan_names)}
    idx = []
    for target in MOTOR_CHANNELS:
        key = target.lower()
        if key not in lower_map:
            raise KeyError(f"채널 '{target}'을 찾을 수 없음. 존재하는 채널: {chan_names}")
        idx.append(lower_map[key])
    return idx

def process_subject(subject: int, data_dir: str, cache_dir: str, delete_raw: bool) -> str:
    os.makedirs(cache_dir, exist_ok=True)
    cache_path = os.path.join(cache_dir, f'subj{subject:02d}.npz')
    if os.path.exists(cache_path):
        print(f'[subj{subject:02d}] 캐시 존재, 스킵')
        return cache_path
    out = {}
    for session in (1, 2):
        mat_path = download_if_needed(session, subject, data_dir)
        train, test = load_session_runs(mat_path)
        ch_idx_train = get_channel_index(train['chan_names'])
        ch_idx_test = get_channel_index(test['chan_names'])
        if train['chan_names'] != test['chan_names']:
            print(f'  [subj{subject:02d} sess{session}] 경고: train/test 채널 순서가 다름 -> 각각 독립 계산으로 처리함')
        X_train, y_train = epoch_run(train, ch_idx_train)
        X_test, y_test = epoch_run(test, ch_idx_test)
        X = np.concatenate([X_train, X_test], axis=0)
        y = np.concatenate([y_train, y_test], axis=0)
        out[f'sess{session}_X'] = X
        out[f'sess{session}_y'] = y
        if delete_raw:
            os.remove(mat_path)
    np.savez_compressed(cache_path, **out)
    print(f'[subj{subject:02d}] 캐시 저장 완료: {cache_path}')
    return cache_path

def inspect_structure(data_dir: str):
    mat_path = download_if_needed(1, 1, data_dir)
    mat = loadmat(mat_path)
    print('\n=== mat 파일 최상위 키 ===')
    print([k for k in mat.keys() if not k.startswith('__')])
    for var_name in ('EEG_MI_train', 'EEG_MI_test'):
        print(f'\n=== {var_name} ===')
        run = parse_run(mat, var_name)
        print('fs:', run['fs'])
        print('x shape (samples, channels):', run['x'].shape)
        print('t (앞 5개 onset idx):', run['t'][:5])
        print('y_dec 고유값:', np.unique(run['y_dec']))
        print('label_map:', run['label_map'])
        print('chan_names 개수:', len(run['chan_names']))
        print('chan_names:', run['chan_names'])
        missing = [c for c in MOTOR_CHANNELS if c.lower() not in [x.lower() for x in run['chan_names']]]
        if missing:
            print(f'!! MOTOR_CHANNELS 중 못 찾은 채널: {missing}')
        else:
            print('MOTOR_CHANNELS 20개 전부 확인됨 (OK)')
    print('\n위 출력을 보고: (1) label_map이 y_dec=1->right, 2->left인지, (2) chan_names에 20개 채널이 정확히 있는지, (3) t 값의 스케일이 1000Hz 기준 sample index로 보이는지 확인한 뒤 본 실행으로 넘어가세요.')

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

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--subjects', type=str, default='1-5', help="예: 'all', '1-54', '1,2,5' (기본: 1-5로 소규모 테스트)")
    ap.add_argument('--data-dir', type=str, default='./raw_mat', help='원본 .mat 다운로드 위치')
    ap.add_argument('--cache-dir', type=str, default='./cache', help='전처리 결과 캐시 위치')
    ap.add_argument('--delete-raw', action='store_true', help='처리 후 원본 .mat 삭제 (디스크 절약)')
    ap.add_argument('--inspect', action='store_true', help='subject 1 session 1만 받아서 필드 구조를 출력하고 종료')
    args = ap.parse_args()
    if args.inspect:
        inspect_structure(args.data_dir)
        return
    subjects = parse_subject_list(args.subjects)
    print(f'처리할 피험자: {subjects} (총 {len(subjects)}명)')
    failed = []
    for subj in subjects:
        try:
            process_subject(subj, args.data_dir, args.cache_dir, args.delete_raw)
        except Exception as e:
            print(f'[subj{subj:02d}] 실패: {e}')
            failed.append(subj)
    print('\n=== 완료 ===')
    print(f'성공: {len(subjects) - len(failed)}/{len(subjects)}')
    if failed:
        print(f'실패한 피험자: {failed}')
if __name__ == '__main__':
    main()
