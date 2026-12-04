import argparse
import time
import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import StratifiedKFold
from baseline_dl import load_subject, parse_subject_list, get_device
from augment_dl import load_done_subjects, append_result_csv
N_CHANNELS = 20
N_TIMES = 250
N_CLASSES = 2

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

class DABackbone(nn.Module):

    def __init__(self, n_chans=N_CHANNELS, n_times=N_TIMES, n_outputs=N_CLASSES, F1=8, D=2, kernel_length=32, tcn_filters=16, tcn_kernel_size=4, tcn_layers=2, drop_prob=0.3):
        super().__init__()
        F2 = F1 * D
        self.temporal_conv = nn.Conv2d(1, F1, (1, kernel_length), padding=(0, kernel_length // 2), bias=False)
        self.bn1 = nn.BatchNorm2d(F1)
        self.depthwise_conv = nn.Conv2d(F1, F2, (n_chans, 1), groups=F1, bias=False)
        self.bn2 = nn.BatchNorm2d(F2)
        self.act1 = nn.ELU()
        self.pool1 = nn.AvgPool2d((1, 4))
        self.drop1 = nn.Dropout(drop_prob)
        self.separable_conv = nn.Conv2d(F2, F2, (1, 16), padding=(0, 8), groups=F2, bias=False)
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
        self.feature_dim = tcn_filters
        self.classifier = nn.Linear(tcn_filters, n_outputs)

    def extract_features(self, x):
        x = x.unsqueeze(1)
        x = self.act1(self.bn2(self.depthwise_conv(self.bn1(self.temporal_conv(x)))))
        x = self.drop1(self.pool1(x))
        x = self.act2(self.bn3(self.pointwise_conv(self.separable_conv(x))))
        x = self.drop2(self.pool2(x))
        x = x.squeeze(2)
        x = self.tcn(x)
        feat = x[:, :, -1]
        return feat

    def forward(self, x):
        feat = self.extract_features(x)
        return self.classifier(feat)

class ShallowConvNetDABackbone(nn.Module):

    def __init__(self, n_chans=N_CHANNELS, n_times=N_TIMES, n_outputs=N_CLASSES):
        super().__init__()
        from baseline_dl import ShallowFBCSPNet, _build_model
        full_net = _build_model(ShallowFBCSPNet)
        children = list(full_net.named_children())
        self.feature_extractor = nn.Sequential(*[m for _, m in children[:-1]])
        with torch.no_grad():
            dummy = torch.zeros(2, n_chans, n_times)
            feat = self.feature_extractor(dummy).flatten(start_dim=1)
            feat_dim = feat.shape[1]
        self.feature_dim = feat_dim
        self.classifier = nn.Linear(feat_dim, n_outputs)

    def extract_features(self, x):
        feat = self.feature_extractor(x)
        return feat.flatten(start_dim=1)

    def forward(self, x):
        return self.classifier(self.extract_features(x))
BACKBONE_REGISTRY = {'customtcn': DABackbone, 'shallowconvnet': ShallowConvNetDABackbone}

def fit_channel_scaler(X):
    mean = X.mean(axis=(0, 2), keepdims=True)
    std = X.std(axis=(0, 2), keepdims=True) + 1e-08
    return (mean, std)

def apply_channel_scaler(X, mean, std):
    return (X - mean) / std

def train_da(X_source, y_source, X_target, epochs, batch_size, lr, lambda_da, warmup_epochs, confidence_threshold, ema_momentum, device, verbose=False, backbone='customtcn', seed=0):
    torch.manual_seed(seed)
    np.random.seed(seed)
    mean_s, std_s = fit_channel_scaler(X_source)
    X_source = apply_channel_scaler(X_source, mean_s, std_s)
    mean_t, std_t = fit_channel_scaler(X_target)
    X_target = apply_channel_scaler(X_target, mean_t, std_t)
    model = BACKBONE_REGISTRY[backbone]().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    ce_loss = nn.CrossEntropyLoss()
    Xs = torch.from_numpy(X_source).float().to(device)
    ys = torch.from_numpy(y_source).long().to(device)
    Xt = torch.from_numpy(X_target).float().to(device)
    n_s = Xs.shape[0]
    n_t = Xt.shape[0]
    centers_s = torch.zeros(N_CLASSES, model.feature_dim, device=device)
    centers_t = torch.zeros(N_CLASSES, model.feature_dim, device=device)
    centers_init = torch.zeros(N_CLASSES, dtype=torch.bool, device=device)
    model.train()
    for epoch in range(epochs):
        lam = 0.0 if epoch < warmup_epochs else lambda_da
        perm_s = torch.randperm(n_s)
        perm_t = torch.randperm(n_t)
        n_batches = max(1, n_s // batch_size)
        total_ce, total_align = (0.0, 0.0)
        for b in range(n_batches):
            s_idx = perm_s[b * batch_size:(b + 1) * batch_size]
            if len(s_idx) == 0:
                continue
            t_start = b * batch_size % max(1, n_t)
            t_idx = perm_t[t_start:t_start + batch_size]
            if len(t_idx) == 0:
                t_idx = perm_t[:batch_size]
            xb_s, yb_s = (Xs[s_idx], ys[s_idx])
            xb_t = Xt[t_idx]
            opt.zero_grad()
            feat_s = model.extract_features(xb_s)
            logits_s = model.classifier(feat_s)
            loss = ce_loss(logits_s, yb_s)
            total_ce += loss.item()
            align_loss = torch.tensor(0.0, device=device)
            if lam > 0:
                with torch.no_grad():
                    feat_t = model.extract_features(xb_t)
                    logits_t = model.classifier(feat_t)
                    probs_t = torch.softmax(logits_t, dim=1)
                    conf, pseudo_y = probs_t.max(dim=1)
                    mask = conf >= confidence_threshold
                feat_t_grad = model.extract_features(xb_t)
                for c in range(N_CLASSES):
                    s_mask_c = yb_s == c
                    if s_mask_c.any():
                        batch_center_s = feat_s[s_mask_c].mean(dim=0).detach()
                        if not centers_init[c]:
                            centers_s[c] = batch_center_s
                        else:
                            centers_s[c] = ema_momentum * centers_s[c] + (1 - ema_momentum) * batch_center_s
                    t_mask_c = mask & (pseudo_y == c)
                    if t_mask_c.any():
                        batch_center_t = feat_t_grad[t_mask_c].mean(dim=0).detach()
                        if not centers_init[c]:
                            centers_t[c] = batch_center_t
                        else:
                            centers_t[c] = ema_momentum * centers_t[c] + (1 - ema_momentum) * batch_center_t
                        centers_init[c] = True
                    if t_mask_c.any():
                        align_loss = align_loss + ((feat_t_grad[t_mask_c].mean(dim=0) - centers_s[c]) ** 2).mean()
                loss = loss + lam * align_loss
                total_align += float(align_loss.item()) if torch.is_tensor(align_loss) else 0.0
            loss.backward()
            opt.step()
        if verbose and (epoch + 1) % 20 == 0:
            print(f'    epoch {epoch + 1}/{epochs}  ce={total_ce / n_batches:.4f}  align={total_align / n_batches:.4f}  lambda={lam}')
    return (model, (mean_t, std_t))

def recalibrate_batchnorm(model, X_target, device, n_passes=1, batch_size=64, seed=0):
    torch.manual_seed(seed)
    bn_layers = [m for m in model.modules() if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d))]
    if not bn_layers:
        return model
    orig_momentum = [bn.momentum for bn in bn_layers]
    for bn in bn_layers:
        bn.reset_running_stats()
        bn.momentum = None
    model.train()
    n = X_target.shape[0]
    idx = np.arange(n)
    rng = np.random.RandomState(seed)
    with torch.no_grad():
        for _ in range(n_passes):
            rng.shuffle(idx)
            for start in range(0, n, batch_size):
                batch_idx = idx[start:start + batch_size]
                xb = torch.from_numpy(X_target[batch_idx]).float().to(device)
                model(xb)
    for bn, m in zip(bn_layers, orig_momentum):
        bn.momentum = m
    model.eval()
    return model

def evaluate(model, X_test, y_test, mean, std, device, return_predictions=False, return_probs=False):
    X_test = apply_channel_scaler(X_test, mean, std)
    model.eval()
    with torch.no_grad():
        Xe = torch.from_numpy(X_test).float().to(device)
        logits = model(Xe)
        probs = torch.softmax(logits, dim=1).cpu().numpy()
        pred = probs.argmax(axis=1)
    acc = float(np.mean(pred == y_test)) * 100
    if return_probs:
        return (acc, pred, y_test, probs)
    if return_predictions:
        return (acc, pred, y_test)
    return acc

def eval_subject_da(X_sess1, y_sess1, X_sess2, y_sess2, args, device, seed=0):
    backbone = getattr(args, 'backbone', 'customtcn')
    model, (mean, std) = train_da(X_sess1, y_sess1, X_sess2, epochs=args.epochs, batch_size=args.batch_size, lr=args.lr, lambda_da=args.lambda_da, warmup_epochs=args.warmup_epochs, confidence_threshold=args.confidence_threshold, ema_momentum=args.ema_momentum, device=device, backbone=backbone, seed=seed)
    acc = evaluate(model, X_sess2, y_sess2, mean, std, device)
    if args.skip_cv:
        return (acc, None)
    X_pool = np.concatenate([X_sess1, X_sess2], axis=0)
    y_pool = np.concatenate([y_sess1, y_sess2], axis=0)
    skf = StratifiedKFold(n_splits=args.n_folds, shuffle=True, random_state=seed)
    cv_accs = []
    for tr_idx, te_idx in skf.split(X_pool, y_pool):
        m, (mn, sd) = train_da(X_pool[tr_idx], y_pool[tr_idx], X_pool[te_idx], epochs=args.epochs, batch_size=args.batch_size, lr=args.lr, lambda_da=args.lambda_da, warmup_epochs=args.warmup_epochs, confidence_threshold=args.confidence_threshold, ema_momentum=args.ema_momentum, device=device, backbone=backbone, seed=seed)
        a = evaluate(m, X_pool[te_idx], y_pool[te_idx], mn, sd, device)
        cv_accs.append(a)
    return (acc, float(np.mean(cv_accs)))

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--cache-dir', type=str, default='./cache')
    ap.add_argument('--subjects', type=str, default='1-5')
    ap.add_argument('--epochs', type=int, default=100)
    ap.add_argument('--batch-size', type=int, default=32)
    ap.add_argument('--lr', type=float, default=0.001)
    ap.add_argument('--lambda-da', type=float, default=0.5)
    ap.add_argument('--warmup-epochs', type=int, default=15)
    ap.add_argument('--confidence-threshold', type=float, default=0.8)
    ap.add_argument('--ema-momentum', type=float, default=0.9)
    ap.add_argument('--backbone', type=str, default='customtcn', choices=['customtcn', 'shallowconvnet'], help='customtcn(기본, 지금까지 쓰던 자체 구현) 또는 shallowconvnet(실제 braindecode ShallowConvNet)')
    ap.add_argument('--n-folds', type=int, default=5)
    ap.add_argument('--skip-cv', action='store_true')
    ap.add_argument('--results-csv', type=str, default=None)
    args = ap.parse_args()
    csv_path = args.results_csv or f'./results_da_lambda{args.lambda_da}_warmup{args.warmup_epochs}_conf{args.confidence_threshold}_ema{args.ema_momentum}_epochs{args.epochs}_bb{args.backbone}.csv'
    device = get_device()
    print(f'device: {device}')
    print(f'DA 설정: lambda={args.lambda_da}  warmup={args.warmup_epochs}  confidence_threshold={args.confidence_threshold}  ema_momentum={args.ema_momentum}')
    print(f'결과 저장 경로: {csv_path}  (중간에 꺼져도 여기서 이어서 진행됩니다)')
    if device.type == 'cpu':
        print('경고: GPU가 없어 CPU로 학습합니다. source+target을 같이 학습해서 baseline보다 오래 걸립니다.')
    subjects = parse_subject_list(args.subjects)
    done = load_done_subjects(csv_path)
    if done:
        print(f'이미 완료된 피험자 {len(done)}명 발견 -> 건너뛰고 이어서 진행합니다: {sorted(done.keys())}')
    accs, cvs = ([], [])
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
        acc, cv = eval_subject_da(d['sess1_X'], d['sess1_y'], d['sess2_X'], d['sess2_y'], args, device)
        elapsed = time.time() - t0
        line = f'[subj{subj:02d}] DA(lambda={args.lambda_da}): acc={acc:5.1f}%'
        if cv is not None:
            line += f'  cv={cv:5.1f}%'
        line += f'  ({elapsed:.1f}s)'
        print(line)
        accs.append(acc)
        if cv is not None:
            cvs.append(cv)
        append_result_csv(csv_path, subj, acc, cv)
    if accs:
        print(f'\n=== DA(lambda={args.lambda_da}) 요약 ===')
        print(f'Accuracy(Se1->Se2): {np.mean(accs):.1f}% ± {np.std(accs):.1f}')
        if cvs:
            print(f'CV_Accuracy({args.n_folds}-fold pooled): {np.mean(cvs):.1f}% ± {np.std(cvs):.1f}')
        print('\n비교 대상:')
        print('  baseline(증강 없음)   Accuracy=64.5%  CV_Accuracy=70.3%')
        print('  +증강(both)           Accuracy=67.7%  CV_Accuracy=70.6%')
        print('  목표(PPT)             Accuracy 또는 CV_Accuracy 0.72')
    if failed:
        print(f'\n캐시 없어서 스킵된 피험자: {failed}')
if __name__ == '__main__':
    main()
