import torch
import torch.nn as nn

C_DIM = 8


def mlp(i, h, o, depth=2):
    layers, d = [], i
    for _ in range(depth):
        layers += [nn.Linear(d, h), nn.GELU()]
        d = h
    layers.append(nn.Linear(d, o))
    return nn.Sequential(*layers)


class GlobalForecaster(nn.Module):
    def __init__(self, x_dim, y_dim, hidden=256):
        super().__init__()
        self.f = mlp(x_dim, hidden, y_dim)

    def forward(self, xq, ctx_x=None, ctx_y=None):
        return self.f(xq)


class ContextEncoder(nn.Module):
    def __init__(self, x_dim, y_dim, hidden=128, c_dim=C_DIM):
        super().__init__()
        self.phi = mlp(x_dim + y_dim, hidden, hidden, depth=1)
        self.rho = mlp(hidden, hidden, c_dim, depth=1)

    def forward(self, cx, cy):
        h = self.phi(torch.cat([cx, cy], -1)).mean(-2)
        return self.rho(h)


class MetaForecaster(nn.Module):
    def __init__(self, x_dim, y_dim, hidden=256, c_dim=C_DIM):
        super().__init__()
        self.enc = ContextEncoder(x_dim, y_dim, c_dim=c_dim)
        self.f = mlp(x_dim + c_dim, hidden, y_dim)
        self.c_dim = c_dim

    def code(self, cx, cy):
        return self.enc(cx, cy)

    def forward(self, xq, ctx_x, ctx_y, c=None):
        if c is None:
            c = self.code(ctx_x, ctx_y)
        c = c.unsqueeze(-2).expand(*xq.shape[:-1], self.c_dim)
        return self.f(torch.cat([xq, c], -1))
