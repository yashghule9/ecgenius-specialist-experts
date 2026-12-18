"""VERBATIM copy of the LightECGNet v2 model classes (legacy, old-split checkpoints).

Source: E:\\LightECGNet\\research\\scripts\\common.py (read-only reference), common.py sha256 prefix 43ad8b8e24cbbc91,
copied 2026-12-16. Do NOT edit: edits would silently change the meaning of the frozen legacy checkpoints.
The improved LightECGNet (its Phase 3/4) will arrive as a new module, not as an edit of this one.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class DSConv1d(nn.Module):
    def __init__(self, in_ch, out_ch, kernel, dilation=1, act='relu'):
        super().__init__()
        pad = (kernel - 1) * dilation // 2
        self.dw = nn.Conv1d(in_ch, in_ch, kernel, padding=pad, dilation=dilation, groups=in_ch, bias=False)
        self.pw = nn.Conv1d(in_ch, out_ch, 1, bias=False)
        self.bn = nn.BatchNorm1d(out_ch)
        self.act = nn.PReLU() if act == 'prelu' else nn.ReLU(inplace=True)
    def forward(self, x): return self.act(self.bn(self.pw(self.dw(x))))

class SEBlock1d(nn.Module):
    def __init__(self, ch, reduction=8):
        super().__init__()
        mid = max(ch // reduction, 4)
        self.pool = nn.AdaptiveAvgPool1d(1); self.fc1 = nn.Linear(ch, mid); self.fc2 = nn.Linear(mid, ch)
    def forward(self, x):
        s = self.pool(x).squeeze(-1)
        s = torch.sigmoid(self.fc2(F.relu(self.fc1(s))))
        return x * s.unsqueeze(-1)

class LeadAttention(nn.Module):
    def __init__(self, n_leads=12, reduction=2):
        super().__init__()
        mid = max(n_leads // reduction, 4)
        self.pool = nn.AdaptiveAvgPool1d(1); self.fc1 = nn.Linear(n_leads, mid); self.fc2 = nn.Linear(mid, n_leads)
    def forward(self, x):
        s = self.pool(x).squeeze(-1)
        s = torch.sigmoid(self.fc2(F.relu(self.fc1(s))))
        return x * s.unsqueeze(-1)
    @torch.no_grad()
    def get_weights(self, x):
        s = self.pool(x).squeeze(-1)
        return torch.sigmoid(self.fc2(F.relu(self.fc1(s))))

class DilatedTCNBlock(nn.Module):
    def __init__(self, in_ch, out_ch, kernel=9, dilation=1, se_reduction=8, drop=0.15):
        super().__init__()
        pad = (kernel - 1) * dilation // 2
        self.dw = nn.Conv1d(in_ch, in_ch, kernel, padding=pad, dilation=dilation, groups=in_ch, bias=False)
        self.bn1 = nn.BatchNorm1d(in_ch)
        self.pw = nn.Conv1d(in_ch, out_ch, 1, bias=False)
        self.bn2 = nn.BatchNorm1d(out_ch)
        self.se = SEBlock1d(out_ch, reduction=se_reduction)
        self.drop = nn.Dropout(drop); self.relu = nn.ReLU(inplace=True)
        self.skip = nn.Sequential(nn.Conv1d(in_ch, out_ch, 1, bias=False), nn.BatchNorm1d(out_ch)) if in_ch != out_ch else nn.Identity()
    def forward(self, x):
        r = self.skip(x)
        x = self.relu(self.bn1(self.dw(x))); x = self.relu(self.bn2(self.pw(x)))
        x = self.se(x); x = self.drop(x)
        return self.relu(x + r)

class LightECGNetV2(nn.Module):
    def __init__(self, num_classes, n_leads=12):
        super().__init__()
        self.lead_attn = LeadAttention(n_leads, reduction=2)
        self.stem_k3 = DSConv1d(n_leads, 16, kernel=3); self.stem_k7 = DSConv1d(n_leads, 16, kernel=7)
        self.stem_k15 = DSConv1d(n_leads, 32, kernel=15)
        self.stem_proj = nn.Sequential(nn.Conv1d(64, 64, 1, bias=False), nn.BatchNorm1d(64), nn.PReLU())
        self.stem_pool = nn.AvgPool1d(2)
        self.tcn1a = DilatedTCNBlock(64, 64, kernel=13, dilation=1, drop=0.1)
        self.tcn1b = DilatedTCNBlock(64, 64, kernel=13, dilation=2, drop=0.1)
        self.pool1 = nn.AvgPool1d(2)
        self.tcn2a = DilatedTCNBlock(64, 128, kernel=13, dilation=4, drop=0.2)
        self.tcn2b = DilatedTCNBlock(128, 128, kernel=13, dilation=8, drop=0.2)
        self.pool2 = nn.AvgPool1d(2)
        self.tcn3a = DilatedTCNBlock(128, 256, kernel=9, dilation=1, drop=0.3)
        self.tcn3b = DilatedTCNBlock(256, 256, kernel=9, dilation=2, drop=0.3)
        self.head = nn.Sequential(nn.Linear(512, 256), nn.ReLU(inplace=True), nn.Dropout(0.4), nn.Linear(256, num_classes))
    def forward(self, x):
        x = self.lead_attn(x)
        x = torch.cat([self.stem_k3(x), self.stem_k7(x), self.stem_k15(x)], dim=1)
        x = self.stem_pool(self.stem_proj(x))
        x = self.tcn1b(self.tcn1a(x)); x = self.pool1(x)
        x = self.tcn2b(self.tcn2a(x)); x = self.pool2(x)
        x = self.tcn3b(self.tcn3a(x))
        return self.head(torch.cat([x.max(dim=-1).values, x.mean(dim=-1)], dim=1))
