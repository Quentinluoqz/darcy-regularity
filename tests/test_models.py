import torch

from darcy_regularity.models import build_model, count_parameters


def test_parameter_counts_match_the_paper():
    assert count_parameters(build_model("fno12")) == 1_188_353
    assert count_parameters(build_model("fno32")) == 8_397_313
    assert count_parameters(build_model("unet")) == 19_590_017


def test_fno_runs_on_any_grid_and_unet_keeps_shape():
    torch.manual_seed(0)
    fno, unet = build_model("fno12").eval(), build_model("unet").eval()
    for n in (64, 128):
        x = torch.randn(2, 1, n, n)
        assert fno(x).shape == x.shape
        assert unet(x).shape == x.shape


def test_normalization_statistics():
    model = build_model("fno12")
    x, y = torch.randn(10, 64, 64) * 3 + 1, torch.randn(10, 64, 64)
    model.fit_statistics(x, y)
    assert torch.allclose(model.input_mean, x.mean(0))
    assert torch.allclose(model.input_std, x.std(0) + 1e-5)
