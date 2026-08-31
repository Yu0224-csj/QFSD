import torch

from qfsd.losses.hsic import linear_hsic, rbf_hsic


def test_hsic_detects_stronger_dependence():
    torch.manual_seed(0)
    x = torch.randn(32, 5)
    y_dep = x[:, :2] + 0.01 * torch.randn(32, 2)
    y_ind = torch.randn(32, 2)
    assert linear_hsic(x, y_dep) > linear_hsic(x, y_ind)
    assert rbf_hsic(x, y_dep) > rbf_hsic(x, y_ind)
