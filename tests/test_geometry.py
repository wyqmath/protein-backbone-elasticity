"""Geometry conventions, chirality, units, and original-kernel regressions."""
import ast
import importlib.util
import os
from pathlib import Path
import types

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import pytest

from backbone_elasticity import geometry


def template():
    i = np.arange(4, dtype=float)
    return np.column_stack((2.3*np.cos(i*100*np.pi/180),
                            2.3*np.sin(i*100*np.pi/180), 1.5*i))


def test_cartesian_bends_signed_torsion_and_units():
    chain = np.array([[0., 0., 0.], [3.8, 0., 0.], [3.8, 3.8, 0.], [3.8, 3.8, 3.8]])
    mirror = chain.copy()
    mirror[:, 2] *= -1
    ca = np.stack((chain, mirror))
    angstrom = geometry.observe(ca, units='angstrom')
    nm = geometry.observe(ca/10)
    assert_allclose(angstrom['x_left'], .5, atol=1e-15)
    assert_allclose(angstrom['x_right'], .5, atol=1e-15)
    assert_allclose(angstrom['tau'][:, 0], [np.pi/2, -np.pi/2], atol=1e-15)
    assert_allclose(angstrom['lengths'], 3.8, atol=1e-15)
    assert angstrom['valid'].all()
    for key in angstrom:
        assert_allclose(nm[key], angstrom[key], atol=1e-13)
    assert angstrom['rmsd'].shape == (2, 1)
    assert angstrom['lengths'].shape == (2, 1, 3)


def test_proper_rotation_translation_and_reflection():
    original = template()
    rotation = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
    translated = original @ rotation+[18., -7., 25.]
    mirror = original.copy()
    mirror[:, 0] *= -1
    assert_allclose(geometry.proper_rmsd(np.stack((original, translated))), 0., atol=3e-14)
    assert geometry.proper_rmsd(mirror) > 1e-3
    data = geometry.observe(np.stack((original, translated, mirror)), units='angstrom')
    assert data['h'][:2].all()
    assert_allclose(data['tau'][2], -data['tau'][0], atol=1e-14)
    assert_allclose(data['x_left'][2], data['x_left'][0], atol=1e-14)


def test_validity_limits_collinearity_and_missing_points():
    lengths = np.array([[2.5, 3.8, 3.8], [4.5, 3.8, 3.8],
                        [2.6, 3.8, 4.4], [3.8, 3.8, 3.8]])
    coords = geometry.four_coordinates(lengths, [.4, .4, .4, 0.], .5, .6)
    data = geometry.observe(coords, units='angstrom')
    assert_array_equal(data['valid'][:, 0], [False, False, True, False])
    assert not data['h'][~data['valid']].any()
    coords = coords[:1].copy()
    coords[0, 2, 0] = np.nan
    invalid = geometry.observe(coords, units='angstrom')
    assert not invalid['valid'].any()
    assert not invalid['h'].any()
    assert np.isnan(invalid['rmsd']).all()


def test_reconstruction_round_trip_and_broadcasted_masks():
    x, y, tau = np.array([.2, .43, .75]), np.array([.68, .38, .24]), np.array([-1.7, .9, 2.4])
    lengths = np.array([[3.7, 3.8, 3.9], [3.9, 3.7, 3.8], [3.8, 3.9, 3.7]])
    coords = geometry.four_coordinates(lengths, x, y, tau)
    data = geometry.observe(coords, units='angstrom')
    assert_allclose(data['x_left'][:, 0], x, atol=3e-15)
    assert_allclose(data['x_right'][:, 0], y, atol=3e-15)
    assert_allclose(data['tau'][:, 0], tau, atol=3e-15)
    assert_allclose(data['lengths'][:, 0], lengths, atol=3e-15)
    assert_array_equal(geometry.helix_mask(lengths, x, y, tau), data['h'][:, 0])
    grid = np.linspace(-np.pi, np.pi, 37)
    mask = geometry.helix_mask(lengths[:, None, :], x[:, None], y[:, None], grid[None, :])
    assert mask.shape == (3, 37)
    for row in range(3):
        for col in (0, 12, 18, 36):
            assert mask[row, col] == geometry.helix_mask(lengths[row], x[row], y[row], grid[col])


def test_half_angstrom_threshold_from_scaled_reference():
    ref = template()
    centered = ref-ref.mean(axis=0)
    radius = np.sqrt(np.sum(centered**2)/4)
    desired = np.array([.5-1e-6, .5+1e-6])
    scaled = centered[None]*(1+desired[:, None, None]/radius)
    assert_allclose(geometry.proper_rmsd(scaled), desired, atol=1e-13)
    observed = geometry.observe(scaled, units='angstrom')
    event = geometry.helix_mask(observed['lengths'], observed['x_left'], observed['x_right'], observed['tau'])
    assert_array_equal(event[:, 0], [True, False])


def test_empty_frames_and_argument_validation():
    data = geometry.observe(np.empty((0, 6, 3)))
    assert data['tau'].shape == (0, 3)
    assert data['lengths'].shape == (0, 3, 3)
    with pytest.raises(ValueError):
        geometry.observe(np.zeros((1, 3, 3)))
    with pytest.raises(ValueError):
        geometry.observe(np.zeros((1, 4, 3)), units='meter')


def test_original_external_observe_regression():
    pytest.importorskip('torch')
    root = os.environ.get('BACKBONE_ELASTICITY_REFERENCE_SOURCE')
    if not root:
        pytest.skip('Set BACKBONE_ELASTICITY_REFERENCE_SOURCE to the original code_tmp directory')
    path = Path(root)/'hd_external_geometry.py'
    spec = importlib.util.spec_from_file_location('_reference_geometry', path)
    original = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(original)
    chain = np.stack([template(), template()+[10., -3., 2.], template()*[1., 1., -1.]])
    expected = original.observe(chain, device='cpu')
    answer = geometry.observe(chain, units='angstrom')
    for key in ('x_left', 'x_right', 'tau', 'lengths'):
        assert_allclose(answer[key], expected[key], atol=3e-14)
    assert_allclose(answer['rmsd'], expected['rmsd'], atol=2e-7)
    for key in ('valid', 'h'):
        assert_array_equal(answer[key], expected[key])


def test_original_numpy_geometry_kernel_regression():
    path = os.environ.get('BACKBONE_ELASTICITY_GEOMETRY_REFERENCE')
    if not path:
        pytest.skip('Set BACKBONE_ELASTICITY_GEOMETRY_REFERENCE to source_snapshot/atlas_features.py')
    tree = ast.parse(Path(path).read_text(encoding='utf-8'))
    names = {'ideal_helix', 'proper_rmsd', 'four_coordinates', 'helix_masks'}
    selected = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
    original = types.ModuleType('_original_numpy_geometry')
    original.np = np
    exec(compile(ast.Module(body=selected, type_ignores=[]), path, 'exec'), original.__dict__)
    x, y = np.array([.26, .44, .68]), np.array([.64, .39, .31])
    lengths = np.array([[3.7, 3.8, 3.9], [3.8, 3.8, 3.8], [3.9, 3.8, 3.7]])
    grid = -np.pi+(np.arange(64)+.5)*2*np.pi/64
    expected = original.helix_masks(lengths, x, y, grid)
    actual = geometry.helix_mask(lengths[:, None, :], x[:, None], y[:, None], grid[None, :])
    assert_array_equal(actual, expected)
    coords = original.four_coordinates(lengths, x, y, [.8, -.4, 1.7])
    assert_allclose(geometry.proper_rmsd(coords), original.proper_rmsd(coords), atol=0., rtol=0.)
