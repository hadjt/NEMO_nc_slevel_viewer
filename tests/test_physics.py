import unittest
from unittest.mock import patch

import numpy as np

from NEMO_nc_slevel_viewer_lib_physics import pycnocline_params


class PycnoclineTests(unittest.TestCase):
    def setUp(self):
        debugger = patch('NEMO_nc_slevel_viewer_lib_physics.pdb.set_trace')
        self.debugger = debugger.start()
        self.addCleanup(debugger.stop)
        self.profile = np.array([1024., 1024.2, 1026., 1026.2])
        self.depth = np.array([1., 11., 21., 31.])

    def test_single_timestep_map_with_3d_grid(self):
        rho = np.ma.array(np.broadcast_to(self.profile[None, :, None, None], (1, 4, 2, 3)))
        depth = np.broadcast_to(self.depth[:, None, None], (4, 2, 3))
        n2, pyc_z, pyc_th, maximum, max_depth = pycnocline_params(rho, depth, np.full_like(depth, 10.))
        expected = 9.81 * np.gradient(self.profile) / (10. * self.profile)
        np.testing.assert_allclose(n2, np.broadcast_to(expected[None, :, None, None], rho.shape))
        for field in (pyc_z, pyc_th, maximum, max_depth):
            self.assertEqual(field.shape, (1, 2, 3))
            self.assertFalse(np.ma.getmaskarray(field).any())
        np.testing.assert_allclose(maximum, expected.max())
        np.testing.assert_allclose(max_depth, self.depth[expected.argmax()])
        self.debugger.assert_not_called()

    def test_time_profiles_with_singleton_and_multiple_4d_grids(self):
        for count, grid_count in ((1, 1), (2, 1), (2, 2)):
            with self.subTest(count=count, grid_count=grid_count):
                rho = np.ma.array(np.broadcast_to(self.profile[None, :, None, None], (count, 4, 1, 1)))
                offsets = 7. * np.arange(grid_count)
                depth = self.depth[None, :, None, None] + offsets[:, None, None, None]
                outputs = pycnocline_params(rho, depth, np.full_like(depth, 10.))
                expected_depth = np.broadcast_to(11. + offsets, (count,))[:, None, None]
                np.testing.assert_allclose(outputs[-1], expected_depth)
                self.assertEqual(outputs[0].shape, rho.shape)
                for field in outputs[1:]:
                    self.assertEqual(field.shape, (count, 1, 1))
        self.debugger.assert_not_called()

    def test_rejected_map_profiles_are_masked_without_affecting_neighbours(self):
        rho = np.ma.array(
            np.broadcast_to(self.profile[None, :, None, None], (1, 4, 2, 3)).copy(),
            mask=False,
        )
        rho[0, :, 0, 0] = 1025.
        rho[0, :, 1, 2] = np.ma.masked
        depth = np.broadcast_to(self.depth[:, None, None], (4, 2, 3)).copy()
        depth[:, 0, 1] += 400.
        outputs = pycnocline_params(rho, depth, np.full_like(depth, 10.))
        rejected = np.array([[[True, True, False], [False, False, True]]])
        for field in outputs[1:]:
            np.testing.assert_array_equal(np.ma.getmaskarray(field), rejected)
        n2_mask = np.ma.getmaskarray(outputs[0])
        self.assertTrue(n2_mask[0, :, 0, 0].all())
        self.assertTrue(n2_mask[0, :, 1, 2].all())
        self.assertFalse(n2_mask[0, :, 0, 1].any())
        self.assertFalse(n2_mask[0, :, 1, 0].any())
        self.debugger.assert_not_called()

    def test_thickness_is_centred_on_pycnocline_depth(self):
        z = np.arange(5., 1000., 10.)
        profile = 1024. + 2. / (1. + np.exp(-(z - 220.) / 5.))
        weights = 9.81 * np.gradient(profile) / profile
        expected_depth = np.average(z, weights=weights)
        expected_thickness = np.sqrt(np.average((z - expected_depth) ** 2, weights=weights))
        for count, grid_ndim in ((1, 3), (1, 4), (2, 4)):
            with self.subTest(count=count, grid_ndim=grid_ndim):
                rho = np.ma.array(np.broadcast_to(profile[None, :, None, None], (count, z.size, 1, 1)))
                depth = z[:, None, None]
                if grid_ndim == 4:
                    depth = np.broadcast_to(depth[None], rho.shape)
                n2, pyc_z, pyc_th, maximum, max_depth = pycnocline_params(rho, depth, np.full_like(depth, 10.))
                for field in (pyc_z, pyc_th, maximum, max_depth):
                    self.assertFalse(np.ma.getmaskarray(field).any())
                np.testing.assert_allclose(pyc_z, expected_depth)
                np.testing.assert_allclose(pyc_th, expected_thickness)
        self.debugger.assert_not_called()

    def test_existing_depth_and_thickness_limits_are_preserved(self):
        z = np.arange(5., 3000., 10.)
        profiles = (
            ('depth', 1024. + 2. / (1. + np.exp(-(z - 249.) / 5.)), False),
            ('depth', 1024. + 2. / (1. + np.exp(-(z - 251.) / 5.)), True),
            ('thickness', 1024. + 2. / (1. + np.exp(-(z - 50.) / 5.))
             + 0.06 / (1. + np.exp(-(z - 2200.) / 5.)), False),
            ('thickness', 1024. + 2. / (1. + np.exp(-(z - 50.) / 5.))
             + 0.1 / (1. + np.exp(-(z - 2200.) / 5.)), True),
        )
        for limit, profile, rejected in profiles:
            with self.subTest(limit=limit, rejected=rejected):
                weights = 9.81 * np.gradient(profile) / profile
                mean = np.average(z, weights=weights)
                width = np.sqrt(np.average((z - mean) ** 2, weights=weights))
                if limit == 'depth':
                    self.assertEqual(mean > 250., rejected)
                    self.assertLess(width, 400.)
                else:
                    self.assertEqual(width > 400., rejected)
                    self.assertLess(mean, 250.)
                outputs = pycnocline_params(
                    np.ma.array(profile[None, :, None, None]),
                    z[:, None, None], np.full((z.size, 1, 1), 10.),
                )
                for field in outputs[1:]:
                    self.assertEqual(bool(np.ma.getmaskarray(field).item()), rejected)
        self.debugger.assert_not_called()


if __name__ == '__main__':
    unittest.main()
