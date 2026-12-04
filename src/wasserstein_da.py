import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.autograd as autograd
from domain_adaptation import ShallowConvNetDABackbone, fit_channel_scaler, apply_channel_scaler

class DomainCritic(nn.Module):

    def __init__(self, feature_dim):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(feature_dim, 512), nn.ReLU(inplace=True), nn.Linear(512, 64), nn.ReLU(inplace=True), nn.Linear(64, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)

def gradient_penalty(critic, feat_s, feat_t, device):
    n = min(feat_s.size(0), feat_t.size(0))
    feat_s, feat_t = (feat_s[:n], feat_t[:n])
    alpha = torch.rand(n, 1, device=device)
    interpolates = (alpha * feat_s + (1 - alpha) * feat_t).requires_grad_(True)
    d_interp = critic(interpolates)
    grads = autograd.grad(outputs=d_interp, inputs=interpolates, grad_outputs=torch.ones_like(d_interp), create_graph=True, retain_graph=True, only_inputs=True)[0]
    grad_norm = grads.view(n, -1).norm(2, dim=1)
    return ((grad_norm - 1) ** 2).mean()

def wasserstein_distance(critic, feat_s, feat_t):
    return critic(feat_s).mean() - critic(feat_t).mean()

def center_alignment_loss(feat_t, pseudo_y, classifier_weight, confidence_mask, eps=1e-06):
    if confidence_mask.sum() == 0:
        return torch.zeros((), device=feat_t.device)
    feat_sel = feat_t[confidence_mask]
    y_sel = pseudo_y[confidence_mask]
    feat_norm = feat_sel / (feat_sel.norm(dim=1, keepdim=True) + eps)
    w_norm = classifier_weight / (classifier_weight.norm(dim=1, keepdim=True) + eps)
    w_sel = w_norm[y_sel]
    cos_sim = (w_sel * feat_norm).sum(dim=1)
    return 1.0 - cos_sim.mean()

def train_ckrlnet_da(X_source, y_source, X_target, epochs=250, batch_size=32, lr=0.01, lambda_wd=0.02, warmup_epochs=15, confidence_threshold=0.9, ca_weight=1.0, n_critic=5, gp_gamma=10.0, device='cpu', seed=0):
    torch.manual_seed(seed)
    np.random.seed(seed)
    mean_s, std_s = fit_channel_scaler(X_source)
    X_source = apply_channel_scaler(X_source, mean_s, std_s)
    mean_t, std_t = fit_channel_scaler(X_target)
    X_target = apply_channel_scaler(X_target, mean_t, std_t)
    model = ShallowConvNetDABackbone().to(device)
    critic = DomainCritic(model.feature_dim).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    opt_critic = torch.optim.Adam(critic.parameters(), lr=lr)
    Xs_t = torch.from_numpy(X_source).float()
    ys_t = torch.from_numpy(y_source).long()
    Xt_t = torch.from_numpy(X_target).float()
    n_s, n_t = (Xs_t.shape[0], Xt_t.shape[0])
    for epoch in range(epochs):
        perm_s = torch.randperm(n_s)
        perm_t = torch.randperm(n_t)
        n_batches = max(1, n_s // batch_size)
        for b in range(n_batches):
            s_idx = perm_s[b * batch_size:(b + 1) * batch_size]
            t_idx = perm_t[b * batch_size % n_t:b * batch_size % n_t + batch_size]
            if len(s_idx) == 0 or len(t_idx) == 0:
                continue
            xb_s = Xs_t[s_idx].to(device)
            yb_s = ys_t[s_idx].to(device)
            xb_t = Xt_t[t_idx].to(device)
            use_da = epoch >= warmup_epochs
            if use_da:
                for _ in range(n_critic):
                    with torch.no_grad():
                        feat_s_c = model.extract_features(xb_s)
                        feat_t_c = model.extract_features(xb_t)
                    wd = wasserstein_distance(critic, feat_s_c, feat_t_c)
                    gp = gradient_penalty(critic, feat_s_c, feat_t_c, device)
                    critic_loss = -(wd - gp_gamma * gp)
                    opt_critic.zero_grad()
                    critic_loss.backward()
                    opt_critic.step()
            feat_s = model.extract_features(xb_s)
            logits_s = model.classifier(feat_s)
            loss_c = F.cross_entropy(logits_s, yb_s)
            total_loss = loss_c
            if use_da:
                feat_t = model.extract_features(xb_t)
                wd_main = wasserstein_distance(critic, feat_s, feat_t)
                with torch.no_grad():
                    probs_t = F.softmax(model.classifier(feat_t), dim=1)
                    conf, pseudo_y = probs_t.max(dim=1)
                    mask = conf >= confidence_threshold
                ca_loss = center_alignment_loss(feat_t, pseudo_y, model.classifier.weight, mask)
                total_loss = loss_c + lambda_wd * wd_main + ca_weight * ca_loss
            opt.zero_grad()
            total_loss.backward()
            opt.step()
    return (model, (mean_t, std_t))
