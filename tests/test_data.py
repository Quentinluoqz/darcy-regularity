import numpy as np

from darcy_regularity import data


def test_nested_grids_keep_both_ends():
    for n in (64, 128, 256):
        nodes = data.nested_nodes(n)
        assert len(nodes) == n and nodes[0] == 0 and nodes[-1] == 255
    assert set(data.nested_nodes(64)) <= set(data.nested_nodes(128))


def test_latent_field_has_unit_variance_and_pairs_across_lengths():
    fields = [data.latent_field(0.1, np.random.default_rng(0), n=65) for _ in range(1)]
    big = np.concatenate([data.latent_field(0.05, np.random.default_rng(s), n=65).ravel()
                          for s in range(40)])
    assert abs(big.std() - 1) < 0.05
    a = data.latent_field(0.1, np.random.default_rng(3), n=65)
    b = data.latent_field(0.05, np.random.default_rng(3), n=65)
    assert np.corrcoef(a.ravel(), b.ravel())[0, 1] > 0.5  # same white noise
    assert fields[0].shape == (65, 65)


def test_families():
    z = np.array([[-1.0, 0.5]])
    assert np.allclose(np.exp(data.log_permeability(z, "piecewise")), [[3, 12]])
    assert np.allclose(data.log_permeability(z, "smooth"), data.SMOOTH_SCALE * z)


def test_solver_matches_constant_coefficient_reference():
    # For a = 1 the five-point solution at the centre approaches 0.07367 (Poisson on the unit square).
    u = data.solve_pressure(np.ones((65, 65)))
    assert u[0].max() == 0 and u[:, -1].max() == 0
    assert abs(u[32, 32] - 0.07367) < 2e-4
    # Scaling a scales u inversely.
    assert np.allclose(data.solve_pressure(4 * np.ones((33, 33))), data.solve_pressure(np.ones((33, 33))) / 4)


def test_split_is_fixed():
    fit, val = data.fit_validation_indices()
    assert len(fit) == 900 and len(val) == 100 and not set(fit) & set(val)
    assert val[:5] == data.fit_validation_indices()[1][:5]


def test_mean_field_error_is_zero_for_constant_targets():
    y = np.ones((1000, 4, 4))
    assert data.mean_field_error(y, y[:5]) == 0
