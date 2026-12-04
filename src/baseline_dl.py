import argparse
import os
import time
import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import StratifiedKFold
import braindecode.models as _bd_models

def _resolve_model_class(candidates: list):
    for name in candidates:
        cls = getattr(_bd_models, name, None)
        if cls is not None:
            return cls
    return None
ShallowFBCSPNet = _resolve_model_class(['ShallowFBCSPNet'])
EEGNet = _resolve_model_class(['EEGNet', 'EEGNetv4'])
_EEGTCNet_from_lib = _resolve_model_class(['EEGTCNet'])
if ShallowFBCSPNet is None or EEGNet is None:
    raise ImportError(f'braindecode.models에 ShallowFBCSPNet/EEGNet(v4)이 없음. 현재 설치된 모델 목록: {[n for n in dir(_bd_models) if not n.startswith('_')]}')

class _TCNResidualBlock(nn.Module):

    def __init__(self, in_ch, out_ch, kernel_size, dilation, drop_prob):
        super().__init__()
        pad = (kernel_size - 1) * dilation
        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel_size, padding=pad, dilation=dilation)
        self.bn1 = nn.BatchNorm1d(out_ch)
        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel_size, padding=pad, dilation=dilation)
        self.bn2 = nn.BatchNorm1d(out_ch)
        self.act = nn.ELU()
        self.drop = nn.Dropout(drop_prob)
        self.pad = pad
        self.downsample = nn.Conv1d(in_ch, out_ch, 1) if in_ch != out_ch else None

    def _causal_trim(self, x):
        return x[:, :, :-self.pad] if self.pad > 0 else x

    def forward(self, x):
        out = self._causal_trim(self.conv1(x))
        out = self.act(self.bn1(out))
        out = self.drop(out)
        out = self._causal_trim(self.conv2(out))
        out = self.act(self.bn2(out))
        out = self.drop(out)
        res = x if self.downsample is None else self.downsample(x)
        return self.act(out + res)

class _EEGTCNetFallback(nn.Module):

    def __init__(self, n_chans, n_outputs, n_times, F1=8, D=2, kernel_length=32, tcn_filters=12, tcn_kernel_size=4, tcn_layers=2, drop_prob=0.3):
        super().__init__()
        F2 = F1 * D
        self.temporal_conv = nn.Conv2d(1, F1, (1, kernel_length), padding=(0, kernel_length // 2), bias=False)
        self.bn1 = nn.BatchNorm2d(F1)
        self.depthwise_conv = nn.Conv2d(F1, F1 * D, (n_chans, 1), groups=F1, bias=False)
        self.bn2 = nn.BatchNorm2d(F1 * D)
        self.act1 = nn.ELU()
        self.pool1 = nn.AvgPool2d((1, 4))
        self.drop1 = nn.Dropout(drop_prob)
        self.separable_conv = nn.Conv2d(F1 * D, F2, (1, 16), padding=(0, 8), groups=F1 * D, bias=False)
        self.pointwise_conv = nn.Conv2d(F2, F2, (1, 1), bias=False)
        self.bn3 = nn.BatchNorm2d(F2)
        self.act2 = nn.ELU()
        self.pool2 = nn.AvgPool2d((1, 8))
        self.drop2 = nn.Dropout(drop_prob)
        tcn_blocks = []
        in_ch = F2
        for i in range(tcn_layers):
            dilation = 2 ** i
            tcn_blocks.append(_TCNResidualBlock(in_ch, tcn_filters, tcn_kernel_size, dilation, drop_prob))
            in_ch = tcn_filters
        self.tcn = nn.Sequential(*tcn_blocks)
        self.classifier = nn.Linear(tcn_filters, n_outputs)

    def forward(self, x):
        x = x.unsqueeze(1)
        x = self.act1(self.bn2(self.depthwise_conv(self.bn1(self.temporal_conv(x)))))
        x = self.drop1(self.pool1(x))
        x = self.act2(self.bn3(self.pointwise_conv(self.separable_conv(x))))
        x = self.drop2(self.pool2(x))
        x = x.squeeze(2)
        x = self.tcn(x)
        x = x[:, :, -1]
        return self.classifier(x)
if _EEGTCNet_from_lib is not None:
    EEGTCNet = _EEGTCNet_from_lib
    _EEGTCNET_SOURCE = 'braindecode'
else:
    EEGTCNet = _EEGTCNetFallback
    _EEGTCNET_SOURCE = '자체 구현 (braindecode에 EEGTCNet 없음)'
TARGET_FS = 100.0
N_CHANNELS = 20
N_TIMES = 250
N_CLASSES = 2

def _build_model(cls):
    kwarg_variants = [dict(n_chans=N_CHANNELS, n_outputs=N_CLASSES, n_times=N_TIMES), dict(in_chans=N_CHANNELS, n_classes=N_CLASSES, input_window_samples=N_TIMES)]
    last_err = None
    for base_kwargs in kwarg_variants:
        for extra in (dict(final_conv_length='auto', add_log_softmax=False), dict(add_log_softmax=False), dict(final_conv_length='auto'), dict()):
            try:
                return cls(**base_kwargs, **extra)
            except TypeError as e:
                last_err = e
    raise TypeError(f'{cls.__name__} 생성자 호출 실패, 마지막 에러: {last_err}')
MODEL_FACTORY = {'shallow': lambda: _build_model(ShallowFBCSPNet), 'eegnet': lambda: _build_model(EEGNet), 'eegtcnet': lambda: _build_model(EEGTCNet)}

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
    return {'sess1_X': d['sess1_X'].astype(np.float32), 'sess1_y': d['sess1_y'].astype(np.int64), 'sess2_X': d['sess2_X'].astype(np.float32), 'sess2_y': d['sess2_y'].astype(np.int64)}

def fit_channel_scaler(X: np.ndarray):
    mean = X.mean(axis=(0, 2), keepdims=True)
    std = X.std(axis=(0, 2), keepdims=True) + 1e-08
    return (mean, std)

def apply_channel_scaler(X: np.ndarray, mean, std):
    return (X - mean) / std

def get_device():
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def _warn_if_log_softmax_output(model, device):
    model.eval()
    with torch.no_grad():
        dummy = torch.randn(4, N_CHANNELS, N_TIMES).to(device)
        out = model(dummy)
        probs_sum = out.exp().sum(dim=1)
        if torch.allclose(probs_sum, torch.ones_like(probs_sum), atol=0.01):
            print('    경고: 이 모델 출력이 이미 log-softmax인 것으로 보임 (CrossEntropyLoss와 이중 적용 위험, add_log_softmax=False 미적용 버전일 수 있음)')
    model.train()

def train_and_eval(model_name: str, X_train, y_train, X_test, y_test, epochs=100, batch_size=32, lr=0.001, device=None, verbose=False, return_predictions=False):
    device = device or get_device()
    mean, std = fit_channel_scaler(X_train)
    X_train = apply_channel_scaler(X_train, mean, std)
    X_test = apply_channel_scaler(X_test, mean, std)
    model = MODEL_FACTORY[model_name]().to(device)
    _warn_if_log_softmax_output(model, device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    Xt = torch.from_numpy(X_train).float()
    yt = torch.from_numpy(y_train).long()
    n = Xt.shape[0]
    model.train()
    for epoch in range(epochs):
        perm = torch.randperm(n)
        total_loss = 0.0
        for i in range(0, n, batch_size):
            idx = perm[i:i + batch_size]
            xb, yb = (Xt[idx].to(device), yt[idx].to(device))
            opt.zero_grad()
            out = model(xb)
            loss = loss_fn(out, yb)
            loss.backward()
            opt.step()
            total_loss += loss.item() * len(idx)
        if verbose and (epoch + 1) % 20 == 0:
            print(f'    epoch {epoch + 1}/{epochs}  loss={total_loss / n:.4f}')
    model.eval()
    with torch.no_grad():
        Xe = torch.from_numpy(X_test).float().to(device)
        pred = model(Xe).argmax(dim=1).cpu().numpy()
    acc = float(np.mean(pred == y_test)) * 100
    if return_predictions:
        return (acc, pred, y_test)
    return acc

def cv_accuracy(model_name: str, X_pool, y_pool, n_folds=5, epochs=100, batch_size=32, lr=0.001, seed=0, device=None) -> float:
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    accs = []
    for tr_idx, te_idx in skf.split(X_pool, y_pool):
        acc = train_and_eval(model_name, X_pool[tr_idx], y_pool[tr_idx], X_pool[te_idx], y_pool[te_idx], epochs=epochs, batch_size=batch_size, lr=lr, device=device)
        accs.append(acc)
    return float(np.mean(accs))

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--cache-dir', type=str, default='./cache')
    ap.add_argument('--subjects', type=str, default='1-5')
    ap.add_argument('--model', type=str, required=True, choices=list(MODEL_FACTORY.keys()))
    ap.add_argument('--epochs', type=int, default=100)
    ap.add_argument('--batch-size', type=int, default=32)
    ap.add_argument('--lr', type=float, default=0.001)
    ap.add_argument('--n-folds', type=int, default=5, help='딥러닝은 오래 걸려서 기본 5-fold (ML baseline은 10-fold)')
    ap.add_argument('--skip-cv', action='store_true', help='시간 없으면 Accuracy(단순 split)만 계산')
    args = ap.parse_args()
    device = get_device()
    print(f'device: {device}')
    if args.model == 'eegtcnet':
        print(f'EEGTCNet 소스: {_EEGTCNET_SOURCE}')
    if device.type == 'cpu':
        print('경고: GPU가 없어 CPU로 학습합니다. 피험자 수가 많으면 매우 오래 걸릴 수 있습니다.')
    subjects = parse_subject_list(args.subjects)
    accs, cvs = ([], [])
    failed = []
    for subj in subjects:
        try:
            d = load_subject(args.cache_dir, subj)
        except FileNotFoundError:
            failed.append(subj)
            continue
        t0 = time.time()
        acc = train_and_eval(args.model, d['sess1_X'], d['sess1_y'], d['sess2_X'], d['sess2_y'], epochs=args.epochs, batch_size=args.batch_size, lr=args.lr, device=device)
        line = f'[subj{subj:02d}] {args.model}: acc={acc:5.1f}%'
        if not args.skip_cv:
            X_pool = np.concatenate([d['sess1_X'], d['sess2_X']], axis=0)
            y_pool = np.concatenate([d['sess1_y'], d['sess2_y']], axis=0)
            cv = cv_accuracy(args.model, X_pool, y_pool, n_folds=args.n_folds, epochs=args.epochs, batch_size=args.batch_size, lr=args.lr, device=device)
            cvs.append(cv)
            line += f'  cv={cv:5.1f}%'
        accs.append(acc)
        elapsed = time.time() - t0
        line += f'  ({elapsed:.1f}s)'
        print(line)
    if accs:
        print(f'\n=== {args.model} 요약 ===')
        print(f'Accuracy(Se1->Se2): {np.mean(accs):.1f}% ± {np.std(accs):.1f}')
        if cvs:
            print(f'CV_Accuracy({args.n_folds}-fold pooled): {np.mean(cvs):.1f}% ± {np.std(cvs):.1f}')
        print('참고 목표치: baseline 딥러닝 모델은 CV_Accuracy 0.70 근처가 목표(PPT 기준)')
    if failed:
        print(f'\n캐시 없어서 스킵된 피험자: {failed}')
if __name__ == '__main__':
    main()
