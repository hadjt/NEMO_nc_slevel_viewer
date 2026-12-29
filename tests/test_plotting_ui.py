import unittest
import shlex
import subprocess
from contextlib import redirect_stdout
from datetime import datetime
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

from NEMO_nc_slevel_viewer_lib_plotting_ui import create_ts_diagram, indices_from_ginput_ax, save_figure_funct, shared_percentile_clim
from NEMO_nc_slevel_viewer_lib_physics import sw_dens
from NEMO_nc_slevel_viewer_lib_argument_processing import (
    load_NEMO_nc_viewer_parser,
    process_argparse_fname_dict,
    process_argparse_thd,
)


class TSDiagramTests(unittest.TestCase):
    def make_inputs(self, directory, count, config, masked):
        datasets = ['Dataset %d' % i for i in range(1, count + 1)]
        xarr_dict, grid_dict, var_d = {}, {}, {}
        for i, name in enumerate(datasets, 1):
            temperature = 5 + i + np.arange(96.).reshape(2, 3, 4, 4) / 10
            temperature[1, 2, 1, 2] = np.nan
            variables = {
                'votemper': (('time', 'depth', 'y', 'x'), temperature),
                'vosaline': (('time', 'depth', 'y', 'x'), 30 + temperature / 10),
            }
            if config != 'same' or i == 1:
                for mld in (1, 2):
                    variables['mld25h_%d' % mld] = (
                        ('time', 'y', 'x'), mld * 10 + np.arange(32.).reshape(2, 4, 4),
                    )
            data = xr.Dataset(variables)
            xarr_dict[name] = {'T': [data * 0, data]}
            grid_dict[name] = {
                'gdept': np.broadcast_to(np.array([1., 10., 30.])[:, None, None], (3, 2, 2)),
            }
            var_d[i] = {'mat': list(variables)}
        return dict(
            Dataset_lst=datasets, nz=3, configd={1: 'same', 2: config},
            xarr_dict=xarr_dict, gr_1st='T', ldi=1, ti=1,
            thd={i: dict(y0=1, y1=4, dy=2, x0=0, x1=4, dx=2) for i in range(1, count + 1)},
            jj=0, ii=1, grid_dict=grid_dict, var_d=var_d,
            iijj_ind={'Dataset 2': dict(jj=1, ii=np.ma.masked if masked else 0)},
            linestyle_str=['-', '--'], dataset_lab_d={name: name for name in datasets},
            lon_d={1: np.full((2, 2), -4.)}, lat_d={1: np.full((2, 2), 50.)},
            time_datetime=[datetime(2000, 1, 1), datetime(2000, 1, 2, 12, 30)],
            fig_dir=str(Path(directory) / 'diagnostics'), fig_lab='test',
        )

    def test_profiles_and_saved_figure_for_primary_same_and_other_grids(self):
        for count, config, masked in (
            (1, 'same', False), (2, 'same', False),
            (2, 'other', False), (2, 'other', True),
        ):
            with self.subTest(count=count, config=config, masked=masked), TemporaryDirectory() as directory:
                inputs = self.make_inputs(directory, count, config, masked)
                fig = create_ts_diagram(**inputs)
                self.addCleanup(plt.close, fig)
                salinity_ax, ts_ax, temperature_ax, density_ax = fig.axes
                self.assertTrue(salinity_ax.yaxis_inverted())
                for dsi, name in enumerate(inputs['Dataset_lst']):
                    outside = dsi == 1 and masked
                    y, x = (3, 0) if dsi == 1 and config != 'same' else (1, 2)
                    variables = inputs['xarr_dict'][name]['T'][1].variables
                    temperature = np.ma.masked_invalid(variables['votemper'][1, :, y, x])
                    salinity = np.ma.masked_invalid(variables['vosaline'][1, :, y, x])
                    depth = np.array([1., 10., 30.])
                    if outside:
                        temperature = np.ma.masked_all(3)
                        salinity = np.ma.masked_all(3)
                        depth = np.arange(3.) / 3
                    for actual, expected in (
                        (salinity_ax.lines[dsi].get_xdata(), salinity),
                        (salinity_ax.lines[dsi].get_ydata(), depth),
                        (temperature_ax.lines[dsi].get_xdata(), temperature),
                        (density_ax.lines[dsi].get_xdata(), sw_dens(temperature, salinity) - 1000),
                        (ts_ax.lines[dsi].get_xdata(), salinity),
                        (ts_ax.lines[dsi].get_ydata(), temperature),
                    ):
                        np.testing.assert_array_equal(np.ma.getmaskarray(actual), np.ma.getmaskarray(expected))
                        np.testing.assert_allclose(np.ma.array(actual).compressed(), np.ma.array(expected).compressed())
                    if outside:
                        continue
                    for mld in (1, 2):
                        actual = salinity_ax.lines[mld * count + dsi].get_ydata()
                        if 'mld25h_%d' % mld not in variables:
                            self.assertTrue(np.isnan(salinity_ax.lines[mld * count + dsi].get_ydata(orig=False)).all())
                        else:
                            np.testing.assert_allclose(actual, variables['mld25h_%d' % mld][1, y, x])
                self.assertEqual(
                    [text.get_text() for text in temperature_ax.get_legend().get_texts()],
                    inputs['Dataset_lst'],
                )
                self.assertIn('2000-01-02 12:30:00', density_ax.texts[0].get_text())
                outputs = list(Path(inputs['fig_dir']).glob('output_TSDiag_test_*_20000102T1230Z.png'))
                self.assertEqual(len(outputs), 1)
                self.assertEqual(outputs[0].read_bytes()[:8], b'\x89PNG\r\n\x1a\n')


class SaveFigureTests(unittest.TestCase):
    def test_saves_images_and_recipe_and_restores_controls_and_title(self):
        for dataset_count, selection, do_obs, title, columns, dpi in (
            (1, 'Dataset 1', False, 'First', 1, 72),
            (2, 'Dataset 2', False, 'Second', 2, 100),
            (2, 'Dat2-Dat1', True, 'Second minus First', 3, 200),
        ):
            with self.subTest(selection=selection), TemporaryDirectory() as directory:
                fig = plt.figure(figsize=(6, 4), dpi=dpi)
                try:
                    left = (0.09, 0.15, 0.21)[columns - 1]
                    width = (0.36, 0.33, 0.30)[columns - 1]
                    map_ax = fig.add_axes([left, 0.1, width, 0.8], facecolor='blue')
                    neighbours = [
                        fig.add_axes([0.6, y, 0.3, 0.17], facecolor='red')
                        for y in (0.73, 0.52, 0.31)
                    ]
                    neighbours[0].text(
                        left + width - 0.05, 0.8, '0', transform=fig.transFigure,
                        color='red', fontsize=18, clip_on=False,
                    )
                    neighbours[1].set_visible(False)
                    cbar = fig.add_axes([left + width + 0.01, 0.1, 0.01, 0.8], facecolor='lime')
                    overlay = fig.add_axes([left + 0.1, 0.12, 0.08, 0.02], facecolor='yellow')
                    overlay.set_xticks([])
                    overlay.set_yticks([])
                    original_visibility = [ax.get_visible() for ax in fig.axes]
                    button_text = fig.text(0.01, 0.5, 'Save Figure')
                    button_line = map_ax.plot([0., 1.], [0., 1.], color='black')
                    datasets = ['Dataset %i' % i for i in range(1, dataset_count + 1)]
                    input_dir = Path(directory) / "model's input [files]"
                    input_dir.mkdir()
                    input_files = {}
                    for number, dataset in enumerate(datasets, 1):
                        input_files[dataset] = {}
                        for grid in ('T', 'U'):
                            paths = [input_dir / ('dataset%i_%s_%i.nc' % (number, grid, step)) for step in (1, 3)]
                            for path in paths:
                                path.touch()
                            input_files[dataset][grid] = [str(path) for path in paths]
                    thinning = dict(dx=1, dy=1, df=2, x0=0, x1=None, y0=0, y1=None,
                                    f0=1, f1=7, pxy=500)
                    kwargs = dict(
                        fig_dir=directory, secdataset_proc=selection, Dataset_lst=datasets,
                        dataset_diff_oper_dict={'oper_lst': ['-', '/', '%']},
                        resample_freq='1D' if do_obs else None, fig_lab='figs', var='votemper',
                        thd={i: thinning.copy() for i in range(1, dataset_count + 1)},
                        ii=0, jj=0, ti=0, zz=10, z_meth='z_slice', do_grad=0,
                        dataset_lab_d=dict(zip(datasets, ['First', 'Second'])),
                        load_second_files=dataset_count > 1,
                        tmpdataset_1='Dataset 2' if selection == 'Dat2-Dat1' else None,
                        tmpdataset_2='Dataset 1' if selection == 'Dat2-Dat1' else None,
                        fig=fig, func_but_text_han={'Save Figure': button_text},
                        func_but_line_han={'Save Figure': button_line}, fig_fname_lab=None,
                        fig_cutout=True, but_x1=left-0.04, func_but_x0=0.95,
                        verbose_debugging=False, cbarax=[cbar], fig_tit_str_int='Interactive',
                        figsuptitfontsize=12, time_datetime=[datetime(2026, 1, 1)],
                        date_fmt='%Y%m%d', configd={1: 'amm7', 2: 'amm15'},
                        zlim_max=None, lon_d={1: np.array([[-4.]])},
                        lat_d={1: np.array([[50.]])}, cur_xlim=None, cur_ylim=None,
                        vis_curr=False, fname_dict=input_files, gr_1st='T',
                        justplot_secdataset_proc=selection, justplot_z_meth_zz='z_slice:10',
                        clim_sym=False, clim_pair=True, clim=np.array([-2.5, 17.25]), Time_Diff=False,
                        do_Obs=do_obs, Obs_AbsAnom=True, Obs_pair_loc=True,
                        Obs_Type_load_lst=['SST'] if do_obs else None,
                        Obs_Type_load_dict={'SST': False} if do_obs else None,
                    )
                    with redirect_stdout(StringIO()), patch(
                        'NEMO_nc_slevel_viewer_lib_plotting_ui.pdb.set_trace',
                        side_effect=AssertionError('figure saving entered debugger'),
                    ):
                        save_figure_funct(**kwargs)
                    recipes = list(Path(directory).glob('*.txt'))
                    self.assertEqual(len(recipes), 1)
                    stem = recipes[0].with_suffix('')
                    for suffix in ('.png', '_map_only.png'):
                        image = plt.imread(str(stem) + suffix)
                        self.assertGreater(image.shape[0], 0)
                        self.assertGreater(image.shape[1], 0)
                        red = (image[..., 0] > 0.8) & (image[..., 1] < 0.2) & (image[..., 2] < 0.2)
                        if suffix == '_map_only.png':
                            self.assertFalse(red.any(), 'Neighbouring panels leaked into the map export')
                            self.assertTrue(((image[..., :3] - [0., 0., 1.]) ** 2).sum(axis=-1).min() < 0.01)
                            self.assertTrue(((image[..., :3] - [0., 1., 0.]) ** 2).sum(axis=-1).min() < 0.01)
                            self.assertTrue(((image[..., :3] - [1., 1., 0.]) ** 2).sum(axis=-1).min() < 0.01)
                            self.assertLess(image.shape[1], fig.get_figwidth() * 90 * 0.6)
                        else:
                            self.assertTrue(red.any(), 'Full export lost its other panels')
                    recipe = recipes[0].read_text()
                    draft, separator, legacy = recipe.partition(
                        '\n# ===== LEGACY RECIPE BELOW: UNCHANGED REFERENCE TEXT =====\n\n'
                    )
                    self.assertTrue(separator)
                    self.assertTrue(legacy.startswith('flist1='))
                    self.assertIn('# ===== BEGIN DRAFT RECIPE: CURRENT PLOT =====', draft)
                    subprocess.run(['bash', '-n'], input=draft, text=True, capture_output=True, check=True)
                    tokens = shlex.split(draft.replace('\\\n', ''), comments=True)
                    args = load_NEMO_nc_viewer_parser('').parse_args(tokens[2:])
                    self.assertEqual(args.justplot_date_ind, '0')
                    self.assertEqual(args.justplot_z_meth_zz, 'z_slice:10')
                    self.assertEqual(args.justplot_secdataset_proc, selection)
                    self.assertEqual(args.trim_files, 'False')
                    self.assertEqual(args.clim, [-2.5, 17.25])
                    self.assertEqual(args.resample_freq, kwargs['resample_freq'])
                    self.assertEqual(args.fig_dir, str(Path(directory) / 'recipe_replay'))
                    with redirect_stdout(StringIO()):
                        replay_files, _ = process_argparse_fname_dict(args, args.gr_1st)
                        replay_thd = process_argparse_thd(args, kwargs['configd'], datasets, dataset_count)
                    for number, dataset in enumerate(datasets, 1):
                        for grid in input_files[dataset]:
                            self.assertEqual(list(replay_files[dataset][grid]), input_files[dataset][grid])
                        self.assertEqual(replay_thd[number]['df'], 2)
                        self.assertEqual(replay_thd[number]['f0'], 1)
                        self.assertEqual(replay_thd[number]['pxy'], 500)
                    self.assertIn('--var votemper', recipe)
                    self.assertIn("--justplot_secdataset_proc '%s'" % selection, recipe)
                    if do_obs:
                        self.assertIn('--Obs_type_hide SST', recipe)
                    self.assertTrue(button_text.get_visible())
                    self.assertTrue(button_line[0].get_visible())
                    self.assertEqual([ax.get_visible() for ax in fig.axes], original_visibility)
                    self.assertEqual(fig._suptitle.get_text(), 'Interactive\n' + title)
                finally:
                    plt.close(fig)


class ClickIndicesTests(unittest.TestCase):
    def setUp(self):
        self.fig = plt.figure()
        self.addCleanup(plt.close, self.fig)
        self.axes = [
            self.fig.add_axes([0.0625 + i * 0.125, 0.25, 0.0625, 0.5])
            for i in range(6)
        ]
        for ax in self.axes:
            ax.set_xlim(10, 30)
            ax.set_ylim(100, 0)
        self.context = dict(
            configd={1: 'amm7'}, xypos_dict={}, lon_d={}, lat_d={},
            rot_dict={}, domsize={1: (3, 4)},
            time_datetime_since_1970=np.array([10., 19., 30.]),
        )
        self.thd = {1: {'x0': 0, 'y0': 0}}

    def click(self, panel):
        return indices_from_ginput_ax(
            self.axes, 0.09375 + panel * 0.125, 0.375, self.thd,
            ew_line_x=np.array([10., 20., 30.]),
            ns_line_y=np.array([10., 20., 30.]), **self.context,
        )

    def test_map_passes_grid_context_and_clips_to_domain(self):
        with patch(
            'NEMO_nc_slevel_viewer_lib_plotting_ui.ind_from_lon_lat',
            return_value=(8, 9, None),
        ) as convert:
            self.assertEqual(self.click(0), (0, 3, 2, None, None, 20., 25.))
        convert.assert_called_once_with(
            'Dataset 1', self.context['configd'], self.context['xypos_dict'],
            self.context['lon_d'], self.context['lat_d'], self.thd,
            self.context['rot_dict'], 20., 25.,
        )

    def test_section_depth_and_time_selections(self):
        for panel, expected in (
            (1, (1, 1, None, None, 75, 20., 25.)),
            (2, (2, None, 1, None, 75, 20., 25.)),
            (3, (3, None, None, None, 75, 20., 25.)),
            (4, (4, None, None, 1, None, 20., 25.)),
            (5, (5, None, None, None, 75, 20., 25.)),
        ):
            with self.subTest(panel=panel):
                self.assertEqual(self.click(panel), expected)
        self.context['time_datetime_since_1970'] = np.array([0., 5., 20.])
        self.assertEqual(self.click(4)[3], 2)

    def test_click_outside_panels_has_no_selection(self):
        self.assertEqual(
            indices_from_ginput_ax(self.axes, 0., 0., self.thd, **self.context),
            (None,) * 7,
        )


class SharedPercentileClimTests(unittest.TestCase):
    def test_combines_per_dataset_percentiles_not_pooled_values(self):
        limits = shared_percentile_clim([[0, 10, 20], [100, 110, 120]])
        np.testing.assert_allclose(limits, [1, 119])

    def test_scalar_false_mask_keeps_all_values(self):
        values = np.ma.array([[0, 10], [20, 30]])
        np.testing.assert_allclose(shared_percentile_clim([values]), [1.5, 28.5])

    def test_excludes_masked_and_nonfinite_values(self):
        values = np.ma.array(
            [0, 10, 20, 1000, np.nan, np.inf, -np.inf],
            mask=[False, False, False, True, False, False, False],
        )
        np.testing.assert_allclose(shared_percentile_clim([values]), [1, 19])

    def test_symmetric_limits_use_largest_absolute_endpoint(self):
        np.testing.assert_allclose(
            shared_percentile_clim([[-30, -20, -10], [0, 10, 20]], sym=True),
            [-29, 29],
        )

    def test_requires_three_usable_values_per_dataset(self):
        for arrays in (
            [],
            [np.array([])],
            [np.ma.masked_all((2, 3))],
            [[np.nan, np.inf, -np.inf]],
            [[0, 1], [2, 3]],
            [np.ma.array([1, 2, 3], mask=[False, False, True])],
        ):
            with self.subTest(arrays=arrays):
                self.assertIsNone(shared_percentile_clim(arrays))
        np.testing.assert_allclose(
            shared_percentile_clim([[1000, 2000], [0, 10, 20]]),
            [1, 19],
        )


if __name__ == "__main__":
    unittest.main()
