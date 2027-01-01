import ast
import unittest
import shlex
import subprocess
from contextlib import redirect_stdout
from datetime import datetime
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import matplotlib.pyplot as plt
from matplotlib.backend_bases import MouseEvent
import numpy as np
import xarray as xr

from NEMO_nc_slevel_viewer_lib_plotting_ui import VariableButtonPanel, calculate_map_limits, create_ts_diagram, indices_from_ginput_ax, save_figure_funct, shared_percentile_clim
from NEMO_nc_slevel_viewer_lib_physics import sw_dens
from NEMO_nc_slevel_viewer_lib_timing import timed_user_wait
from NEMO_nc_slevel_viewer_lib_argument_processing import (
    load_NEMO_nc_viewer_parser,
    process_argparse_fname_dict,
    process_argparse_thd,
)
from NEMO_nc_slevel_viewer_lib_input_modes import time_dict_for_lead, time_index_for_lead, pack_forecast_series
from NEMO_nc_slevel_viewer_lib_plotting_ui import choose_input_mode, pop_up_opt_window


class ForecastInputUITests(unittest.TestCase):
    def test_option_popup_returns_selection_without_closing_other_figures(self):
        main = plt.figure()
        popup = plt.figure()
        buttons = [unittest.mock.Mock(), unittest.mock.Mock()]
        try:
            with patch('NEMO_nc_slevel_viewer_lib_plotting_ui.plt.figure',
                       return_value=popup), \
                    patch('matplotlib.widgets.Button', side_effect=buttons), \
                    patch.object(popup.canvas, 'start_event_loop') as event_loop:
                event_loop.side_effect = (
                    lambda: buttons[1].on_clicked.call_args.args[0](None))
                self.assertEqual(
                    pop_up_opt_window(['First', 'Second']), 'Second')
            self.assertTrue(plt.fignum_exists(main.number))
        finally:
            plt.close(main)
            plt.close(popup)

    def test_first_forecast_diagram_without_ts_profiles_or_visible_hov_panels(self):
        source = Path(__file__).resolve().parents[1] / 'NEMO_nc_slevel_viewer.py'
        tree = ast.parse(source.read_text())
        viewer = next(node for node in tree.body
                      if isinstance(node, ast.FunctionDef) and node.name == 'nemo_slice_zlev')
        setup_index = next(index for index, node in enumerate(viewer.body)
                           if isinstance(node, ast.If) and isinstance(node.test, ast.Name)
                           and node.test.id == 'add_TSProf')
        setup = compile(ast.Module(body=viewer.body[setup_index - 1:setup_index + 2], type_ignores=[]),
                        str(source), 'exec')
        button = next(node for node in ast.walk(viewer)
                      if isinstance(node, ast.If) and isinstance(node.test, ast.Compare)
                      and isinstance(node.test.left, ast.Name) and node.test.left.id == 'but_name'
                      and isinstance(node.test.comparators[0], ast.Constant)
                      and node.test.comparators[0].value == 'Fcst Diag')
        code = compile(ast.Module(body=button.body, type_ignores=[]), str(source), 'exec')
        axes = [
            dict(datetime=np.array([datetime(2001, 1, 1), datetime(2001, 1, 2)]),
                 run_keys=np.array([1, 2])),
            dict(datetime=np.array([datetime(2001, 1, 4), datetime(2001, 1, 5)]),
                 run_keys=np.array([1, 2])),
        ]
        namespace = dict(
            np=np, plt=plt, datetime=datetime, add_TSProf=False, do_Obs=False,
            func_names_lst=['Obs', 'TS Diag', 'LD time', 'Fcst Diag'],
            nldi=2, ld_lab_mat=['12', '36'], lead_index=1, hov_time=False,
            button_press=True,
            var='sst', var_d={1: {'mat': ['sst']}, 'd': []}, var_dim={'sst': 3},
            var_grid={'Dataset 1': {'sst': ['T']}},
            time_d=time_dict_for_lead({'Dataset 1': {'T': {'leads': axes}}}, 1),
            time_dict_for_lead=time_dict_for_lead, pack_forecast_series=pack_forecast_series,
            thd={}, ii=0, jj=0, iijj_ind={}, nz=1, grid_dict={},
            lon_d={1: np.array([[0.]])}, lat_d={1: np.array([[51.]])},
            xarr_dict={}, do_mask_dict={}, load_second_files=False,
            Dataset_lst=['Dataset 1'], configd={1: 'CO9P2'}, do_LBC=False, do_LBC_d={},
            LBC_coord_d={}, EOS_d={}, do_match_time=True, z_meth='ss', zz=0, zi=0,
            nice_varname_dict={'sst': 'Sea surface temperature'},
            dataset_lab_d={'Dataset 1': 'Test'}, lon_lat_to_str=lambda *args: ('Test position',),
            reload_hov_data_comb_time=lambda *args, **kwargs: {'x': args[7]},
            reload_ts_data_comb_time=lambda *args, **kwargs: {
                'x': args[8], 'Dataset 1': np.array([10., 20.]) + args[6]},
        )
        try:
            with redirect_stdout(StringIO()):
                exec(setup, namespace)
                exec(code, namespace)
            self.assertEqual(namespace['ldi'], 1)
            first = namespace['figfc']
            first.canvas.draw()
            np.testing.assert_array_equal(first.axes[0].lines[0].get_xdata(),
                                          [datetime(2001, 1, 1), datetime(2001, 1, 4)])
            with patch.object(plt, 'close', wraps=plt.close) as close, redirect_stdout(StringIO()):
                exec(code, namespace)
            close.assert_called_with(first)
            self.assertIsNot(namespace['figfc'], first)
            namespace['figfc'].canvas.draw()
        finally:
            if 'figfc' in namespace and namespace['figfc'] is not None:
                plt.close(namespace['figfc'])

    def test_overlap_chooser_selection_cancellation_and_headless_error(self):
        figures = plt.get_fignums()
        with self.assertRaisesRegex(ValueError, '--input_mode'):
            choose_input_mode('Overlapping file times')
        self.assertEqual(plt.get_fignums(), figures)
        for select, choices, expected, index, first_lead in (
                (True, None, 'first-day', 1, None),
                (False, None, None, 0, None),
                (True, ['first-lead', 'filename-leads'], 'first-lead', 0, -36),
                (True, ['first-lead', 'filename-leads'], 'first-lead', 0, -12),
                (True, ['first-lead', 'filename-leads'], 'filename-leads', 1, -36)):
            fig = plt.figure()
            self.addCleanup(plt.close, fig)
            buttons = [unittest.mock.Mock() for _ in range(6 if choices is None else len(choices))]
            with patch('NEMO_nc_slevel_viewer_lib_plotting_ui.plt.figure', return_value=fig), \
                    patch.object(fig.canvas, 'required_interactive_framework', 'test'), \
                    patch('matplotlib.widgets.Button', side_effect=buttons) as create_button, \
                    patch('NEMO_nc_slevel_viewer_lib_plotting_ui.plt.show') as show:
                if select:
                    show.side_effect = lambda **kwargs: buttons[index].on_clicked.call_args.args[0](None)
                self.assertEqual(choose_input_mode('Overlapping file times', choices=choices, first_lead=first_lead),
                                 expected)
                if choices is not None:
                    self.assertIn('%s h' % first_lead, create_button.call_args_list[0].args[1])

    def test_chooser_offers_every_filename_lead_and_all_leads_with_visible_buttons(self):
        leads = [-36, -12, 12, 36, 60, 84, 108, 132, 156]
        for index in range(len(leads) + 1):
            with self.subTest(index=index):
                fig = plt.figure()
                buttons = [unittest.mock.Mock() for _ in range(len(leads) + 1)]
                try:
                    with patch('NEMO_nc_slevel_viewer_lib_plotting_ui.plt.figure', return_value=fig), \
                            patch.object(fig.canvas, 'required_interactive_framework', 'test'), \
                            patch('matplotlib.widgets.Button', side_effect=buttons) as create_button, \
                            patch('NEMO_nc_slevel_viewer_lib_plotting_ui.plt.show') as show:
                        show.side_effect = lambda **kwargs: buttons[index].on_clicked.call_args.args[0](None)
                        selected = choose_input_mode(
                            'Overlapping file times', choices=['first-lead', 'filename-leads'],
                            filename_leads=leads)
                    self.assertEqual(selected, ('filename-leads', leads[index])
                                     if index < len(leads) else 'filename-leads')
                    self.assertEqual(create_button.call_count, len(leads) + 1)
                    for lead, call in zip(leads, create_button.call_args_list):
                        self.assertEqual(call.args[1], 'Load lead time %+d h only' % lead)
                    for upper, lower in zip(fig.axes[:-1], fig.axes[1:]):
                        self.assertGreater(upper.get_position().y0, lower.get_position().y1)
                    self.assertGreater(fig.axes[-1].get_position().y0, 0)
                    self.assertLess(fig.axes[0].get_position().y1, 0.66)
                finally:
                    plt.close(fig)

    def test_actual_lead_button_updates_dates_for_the_same_run_and_wraps(self):
        source = Path(__file__).resolve().parents[1] / 'NEMO_nc_slevel_viewer.py'
        tree = ast.parse(source.read_text())
        button = next(node for node in ast.walk(tree)
                      if isinstance(node, ast.If) and isinstance(node.test, ast.Compare)
                      and isinstance(node.test.left, ast.Name) and node.test.left.id == 'but_name'
                      and isinstance(node.test.comparators[0], ast.Constant)
                      and node.test.comparators[0].value == 'LD time')
        code = compile(ast.Module(body=button.body, type_ignores=[]), str(source), 'exec')
        axes = [
            dict(datetime=np.array([datetime(2001, 1, 1), datetime(2001, 1, 2)]),
                 datetime_since_1970=np.array([11323., 11324.]), calendar='greg',
                 run_keys=np.array([1, 2])),
            dict(datetime=np.array([datetime(2001, 1, 4), datetime(2001, 1, 5)]),
                 datetime_since_1970=np.array([11326., 11327.]), calendar='greg',
                 run_keys=np.array([1, 2])),
            dict(datetime=np.array([datetime(2001, 1, 7), datetime(2001, 1, 8)]),
                 datetime_since_1970=np.array([11329., 11330.]), calendar='greg',
                 run_keys=np.array([1, 2])),
        ]
        cache = {'Dataset 1': {'T': {'leads': axes}}}
        namespace = dict(
            time_d=time_dict_for_lead(cache, 0), var_grid={'Dataset 1': {'sst': ['T']}},
            var='sst', ldi=0, nldi=3, ti=1, ld_lab_mat=['r0', 'r1', 'r2'],
            time_dict_for_lead=time_dict_for_lead, time_index_for_lead=time_index_for_lead,
            func_but_text_han={'LD time': unittest.mock.Mock()},
        )
        reload_flags = ('reload_map', 'reload_ew', 'reload_ns', 'reload_hov', 'reload_ts')
        for click, expected_index, expected_date in (
                ('LEFT', 1, datetime(2001, 1, 5)),
                ('RIGHT', 0, datetime(2001, 1, 2)),
                ('RIGHT', 2, datetime(2001, 1, 8)),
                ('LEFT', 0, datetime(2001, 1, 2)),
                ('MIDDLE', 0, datetime(2001, 1, 2))):
            with self.subTest(click=click, expected_index=expected_index):
                namespace['mouse_info'] = {'button': SimpleNamespace(name=click)}
                namespace.update(dict.fromkeys(reload_flags, False))
                exec(code, namespace)
                self.assertEqual(namespace['ldi'], expected_index)
                self.assertEqual(namespace['time_datetime'][namespace['ti']], expected_date)
                self.assertEqual(namespace['ntime'], 2)
                self.assertEqual(namespace['ti'], 1)
                self.assertTrue(all(namespace[name] == (click != 'MIDDLE') for name in reload_flags))
                namespace['func_but_text_han']['LD time'].set_text.assert_called_with(
                    'LD time: r%i' % expected_index)


class GeographicalAxisTests(unittest.TestCase):
    def assert_geographical_scaling(self, axes):
        xlim, ylim = axes.get_xlim(), axes.get_ylim()
        centre = (np.mean(xlim), np.mean(ylim))
        origin, longitude, latitude = axes.transData.transform(
            [centre, (centre[0] + 1, centre[1]), (centre[0], centre[1] + 1)]
        )
        pixels_per_lon_km = abs(longitude[0] - origin[0]) / (111 * np.cos(np.deg2rad(centre[1])))
        pixels_per_lat_km = abs(latitude[1] - origin[1]) / 111
        self.assertAlmostEqual(pixels_per_lon_km, pixels_per_lat_km)

    def test_fixed_limits_centres_directions_and_physical_scaling(self):
        for fixed in ('x', 'y'):
            for latitude in (0, 60):
                for reverse in (False, True):
                    with self.subTest(fixed=fixed, latitude=latitude, reverse=reverse):
                        fig = plt.figure(figsize=(8, 4))
                        self.addCleanup(plt.close, fig)
                        axes = fig.add_axes([0.1, 0.2, 0.6, 0.5])
                        xlim = (-10, 10)
                        ylim = (latitude - 5, latitude + 5)
                        if reverse:
                            xlim, ylim = xlim[::-1], ylim[::-1]
                        axes.set(xlim=xlim, ylim=ylim)
                        with patch.object(fig.canvas, 'draw') as draw:
                            new_xlim, new_ylim = calculate_map_limits(fig, axes, fixed)
                        draw.assert_not_called()
                        self.assertEqual(new_xlim if fixed == 'x' else new_ylim,
                                         xlim if fixed == 'x' else ylim)
                        self.assertAlmostEqual(np.mean(new_xlim), np.mean(xlim))
                        self.assertAlmostEqual(np.mean(new_ylim), np.mean(ylim))
                        self.assertEqual(new_xlim[0] > new_xlim[1], reverse)
                        self.assertEqual(new_ylim[0] > new_ylim[1], reverse)
                        axes.set(xlim=new_xlim, ylim=new_ylim)
                        self.assert_geographical_scaling(axes)
                        plt.close(fig)

    def test_invalid_mode_and_polar_centre_are_explicit_errors(self):
        fig, axes = plt.subplots()
        self.addCleanup(plt.close, fig)
        with self.assertRaisesRegex(ValueError, 'fixed'):
            calculate_map_limits(fig, axes, 'z')
        axes.set_ylim(89, 91)
        with self.assertRaisesRegex(ValueError, 'latitude'):
            calculate_map_limits(fig, axes)

    def test_actual_button_cycles_both_ways_and_render_keeps_sections_aligned(self):
        source = Path(__file__).resolve().parents[1] / 'NEMO_nc_slevel_viewer.py'
        tree = ast.parse(source.read_text())
        button = next(
            node for node in ast.walk(tree)
            if isinstance(node, ast.If) and isinstance(node.test, ast.Compare)
            and isinstance(node.test.left, ast.Name) and node.test.left.id == 'but_name'
            and isinstance(node.test.comparators[0], ast.Constant)
            and node.test.comparators[0].value == 'Axis'
        )
        render = next(
            node for node in ast.walk(tree)
            if isinstance(node, ast.If) and isinstance(node.test, ast.Compare)
            and isinstance(node.test.left, ast.Name) and node.test.left.id == 'axis_scale'
            and isinstance(node.test.ops[0], ast.In)
        )
        parent = next(
            node for node in ast.walk(tree)
            if isinstance(getattr(node, 'body', None), list) and render in node.body
        )
        index = parent.body.index(render)
        button_code = compile(ast.Module(body=button.body, type_ignores=[]), str(source), 'exec')
        render_code = compile(
            ast.Module(body=parent.body[index - 2:index + 3], type_ignores=[]),
            str(source), 'exec',
        )
        fig = plt.figure(figsize=(9, 5))
        self.addCleanup(plt.close, fig)
        axes = [fig.add_axes(position) for position in
                ([0.1, 0.1, 0.4, 0.8], [0.6, 0.6, 0.3, 0.3], [0.6, 0.1, 0.3, 0.3])]
        label = fig.text(0.9, 0.9, 'Axis: Auto')
        namespace = dict(
            axis_scale='Auto', ax=axes, fig=fig, calculate_map_limits=calculate_map_limits,
            cur_xlim=(-10, 10), cur_ylim=(50, 60), func_but_text_han={'Axis': label},
        )
        for direction, modes in (
            ('LEFT', ('Equal', 'Geo X', 'Geo Y', 'Auto')),
            ('RIGHT', ('Geo Y', 'Geo X', 'Equal', 'Auto')),
        ):
            for mode in modes:
                with self.subTest(direction=direction, mode=mode):
                    namespace['mouse_info'] = {'button': SimpleNamespace(name=direction)}
                    exec(button_code, namespace)
                    self.assertEqual(namespace['axis_scale'], mode)
                    self.assertEqual(label.get_text(), 'Axis: ' + mode)
                    exec(render_code, namespace)
                    if mode.startswith('Geo'):
                        self.assert_geographical_scaling(axes[0])
                        np.testing.assert_allclose(axes[1].get_xlim(), axes[0].get_xlim())
                        np.testing.assert_allclose(axes[2].get_xlim(), axes[0].get_ylim())
                        fig.set_size_inches(7, 6)
                        exec(render_code, namespace)
                        self.assert_geographical_scaling(axes[0])


class VariableButtonTests(unittest.TestCase):
    def make_panel(self, count, selected=None, names=None, blit=True):
        fig = plt.figure(figsize=(12, 8))
        self.addCleanup(plt.close, fig)
        science = fig.add_axes([0.16, 0.15, 0.65, 0.7])
        science.pcolormesh(np.arange(20).reshape(4, 5))
        clickax = fig.add_axes([0, 0, 1, 1], frameon=False, zorder=-1)
        clickax.set(xlim=(0, 1), ylim=(0, 1))
        clickax.axis('off')
        names = names if names is not None else ['variable_%03d' % i for i in range(count)]
        colours = {name: ['deepskyblue', 'gold', '0.5'][i % 3] for i, name in enumerate(names)}
        if not blit:
            fig.canvas.supports_blit = False
        panel = VariableButtonPanel(clickax, names, colours, selected=selected)
        fig.canvas.draw()
        return fig, science, panel

    def page_click(self, panel, button):
        x0, x1, y0, y1 = panel.page_extents[button]
        self.assertTrue(panel.handle_page_click((x0 + x1) / 2, (y0 + y1) / 2))

    def test_column_capacity_order_and_full_name_hit_testing(self):
        for count, columns, pages in ((0, 1, 1), (1, 1, 1), (25, 1, 1), (26, 2, 1), (50, 2, 1), (51, 2, 2), (110, 2, 3)):
            with self.subTest(count=count):
                fig, science, panel = self.make_panel(count)
                self.assertEqual((panel.columns, panel.pages), (columns, pages))
                self.assertEqual(bool(panel.page_extents), pages > 1)
                visited = []
                for page in range(pages):
                    for name, (x0, x1, y0, y1) in panel.extents.items():
                        self.assertAlmostEqual(x1 - x0, 0.05)
                        self.assertLessEqual(x1, 0.12 + 1e-12)
                        self.assertGreaterEqual(y0, 0.035 - 1e-12)
                        self.assertEqual(panel.variable_at((x0 + x1) / 2, (y0 + y1) / 2), name)
                        line = next(line for line in panel.axes.lines if line.get_xdata()[0] == x0 and line.get_ydata()[0] == y1)
                        self.assertEqual(line.get_color(), panel.colours[name])
                        visited.append(name)
                    if page + 1 < pages:
                        self.page_click(panel, 'Next')
                self.assertEqual(visited, panel.names)
                self.assertIsNone(panel.variable_at(0.5, 0.5))
                if pages > 1:
                    self.page_click(panel, 'Next')
                    self.assertEqual(panel.page, pages - 1)
                    for _ in range(pages):
                        self.page_click(panel, 'Previous')
                    self.assertEqual(panel.page, 0)
                plt.close(fig)

    def test_pages_preserve_science_selection_artists_and_callbacks(self):
        fig, science, panel = self.make_panel(110, selected='variable_100')
        self.assertEqual(panel.page, 2)
        self.assertEqual(panel.labels['variable_100'].get_color(), 'r')
        self.page_click(panel, 'Previous')
        panel.select('variable_100')
        fig.canvas.draw()
        self.assertEqual(panel.page, 1)
        panel.select('variable_049')
        self.assertEqual(panel.page, 1)
        self.assertEqual(panel.labels['variable_049'].get_color(), 'r')
        handlers = {event: len(callbacks) for event, callbacks in fig.canvas.callbacks.callbacks.items()}
        artist_count = (len(panel.axes.lines), len(panel.axes.texts), len(fig.artists))
        pixels = np.asarray(fig.canvas.buffer_rgba()).copy()
        with patch.object(science, 'draw', wraps=science.draw) as draw:
            for _ in range(10):
                self.page_click(panel, 'Previous')
                self.page_click(panel, 'Next')
            draw.assert_not_called()
        np.testing.assert_array_equal(np.asarray(fig.canvas.buffer_rgba())[:, 180:], pixels[:, 180:])
        self.assertEqual((len(panel.axes.lines), len(panel.axes.texts), len(fig.artists)), artist_count)
        self.assertEqual({event: len(callbacks) for event, callbacks in fig.canvas.callbacks.callbacks.items()}, handlers)
        panel.select('variable_003')
        self.assertEqual(panel.page, 0)
        self.assertEqual(panel.labels['variable_003'].get_color(), 'r')
        panel.disconnect()
        panel.disconnect()
        self.assertFalse(panel._connections)

    def test_rendered_labels_fit_resize_export_and_hover_use_full_names(self):
        names = [
            'derived_temperature_with_a_very_long_common_prefix_surface',
            'derived_temperature_with_a_very_long_common_prefix_bottom',
            'derived_temperature_with_a_very_long_common_prefix_surface_extra',
            'derived_temperature_with_a_different_long_common_prefix_surface',
        ]
        fig, science, panel = self.make_panel(3, names=names)
        for width, dpi in ((12, 100), (7, 100), (12, 200)):
            fig.set_size_inches(width, 8)
            fig.set_dpi(dpi)
            fig.canvas.draw()
            renderer = fig.canvas.get_renderer()
            labels = []
            for name, text in panel.labels.items():
                self.assertIn('...', text.get_text())
                self.assertLessEqual(text.get_window_extent(renderer).width, panel.width * fig.bbox.width - renderer.points_to_pixels(4) + 1e-6)
                labels.append(text.get_text())
            self.assertEqual(len(set(labels)), len(names))
        for name, (x0, x1, y0, y1) in panel.extents.items():
            x, y = fig.transFigure.transform(((x0 + x1) / 2, (y0 + y1) / 2))
            fig.canvas.callbacks.process('motion_notify_event', MouseEvent('motion_notify_event', fig.canvas, x, y))
            self.assertTrue(panel.tooltip.get_visible())
            self.assertEqual(panel.tooltip.get_text(), name)
        x, y = fig.transFigure.transform((0.5, 0.5))
        fig.canvas.callbacks.process('motion_notify_event', MouseEvent('motion_notify_event', fig.canvas, x, y))
        self.assertFalse(panel.tooltip.get_visible())
        with TemporaryDirectory() as directory:
            fig.savefig(Path(directory) / 'buttons.png', dpi=150)
            self.assertGreater((Path(directory) / 'buttons.png').stat().st_size, 0)
        panel.redraw()
        self.assertEqual(list(panel.labels), names)
        self.assertEqual(fig.canvas.get_renderer().width, fig.bbox.width)

    def test_labels_are_fitted_once_and_reused_across_redraws_and_pages(self):
        fig, science, panel = self.make_panel(51)
        with patch.object(panel, '_fitted_label', wraps=panel._fitted_label) as fit:
            fig.canvas.draw()
            panel.select(panel.names[0])
            fit.assert_not_called()
            self.page_click(panel, 'Next')
            self.assertEqual(fit.call_count, 3)
            self.page_click(panel, 'Previous')
            self.page_click(panel, 'Next')
            panel.redraw()
            fig.canvas.draw()
            self.assertEqual(fit.call_count, 3)

    def test_label_cache_invalidates_for_width_dpi_and_font_changes(self):
        name = 'temperature_with_a_long_name_that_needs_truncation'
        fig, science, panel = self.make_panel(1, names=[name])
        with patch.object(panel, '_fitted_label', wraps=panel._fitted_label) as fit:
            fig.set_size_inches(7, 8)
            fig.canvas.draw()
            self.assertEqual(fit.call_count, 1)
            fig.canvas.draw()
            self.assertEqual(fit.call_count, 1)
            fig.set_dpi(200)
            fig.canvas.draw()
            self.assertEqual(fit.call_count, 2)
            fig.canvas.draw()
            self.assertEqual(fit.call_count, 2)
            panel.labels[name].set_fontsize(14)
            fig.canvas.draw()
            self.assertEqual(fit.call_count, 3)
            fig.canvas.draw()
            self.assertEqual(fit.call_count, 3)
        renderer = fig.canvas.get_renderer()
        self.assertLessEqual(
            panel.labels[name].get_window_extent(renderer).width,
            panel.width * fig.bbox.width - renderer.points_to_pixels(4) + 1e-6,
        )

    def test_viewer_wait_consumes_page_clicks_before_returning_variable_click(self):
        source = Path(__file__).resolve().parents[1] / 'NEMO_nc_slevel_viewer.py'
        tree = ast.parse(source.read_text())
        wait_loop = next(
            node for node in ast.walk(tree)
            if isinstance(node, ast.While) and isinstance(node.test, ast.Constant)
            and node.test.value is True and any(
                isinstance(child, ast.Call) and isinstance(child.func, ast.Attribute)
                and child.func.attr == 'handle_page_click' for child in ast.walk(node)
            )
        )
        code = compile(ast.Module(body=[wait_loop], type_ignores=[]), str(source), 'exec')
        variable_loop = next(
            node for node in ast.walk(tree)
            if isinstance(node, ast.For) and isinstance(node.iter, ast.Call)
            and isinstance(node.iter.func, ast.Attribute)
            and isinstance(node.iter.func.value, ast.Name) and node.iter.func.value.id == 'but_extent'
            and any(isinstance(child, ast.Name) and child.id == 'reload_map' for child in ast.walk(node))
        )
        select_code = compile(ast.Module(body=[variable_loop], type_ignores=[]), str(source), 'exec')
        for exit_click in (False, True):
            with self.subTest(exit_click=exit_click):
                fig, science, panel = self.make_panel(51)
                next_box = panel.page_extents['Next']
                previous_box = panel.page_extents['Previous']
                self.page_click(panel, 'Next')
                selection_box = panel.extents[panel.names[49]]
                self.page_click(panel, 'Previous')
                boxes = [next_box, next_box, previous_box, next_box, selection_box]
                clicks = [dict(x=(x0 + x1) / 2 * fig.bbox.width, y=(y0 + y1) / 2 * fig.bbox.height)
                          for x0, x1, y0, y1 in boxes]
                namespace = dict(
                    variable_buttons=panel, exit_click=exit_click, fig=fig, plt=plt,
                    timed_user_wait=timed_user_wait, timer_lst=[], do_timer=False, do_memory=False,
                )
                if exit_click:
                    namespace['mouse_info'] = clicks.pop(0)
                def click():
                    namespace['mouse_info'] = clicks.pop(0)
                    return False
                with patch.object(plt, 'waitforbuttonpress', side_effect=click) as wait, \
                     patch.object(science, 'draw', wraps=science.draw) as draw:
                    exec(code, namespace)
                    draw.assert_not_called()
                    self.assertEqual(wait.call_count, 4 if exit_click else 5)
                self.assertEqual(panel.page, 1)
                self.assertIsNone(panel.selected)
                self.assertEqual(panel.variable_at(*namespace['tmp_press'][0]), panel.names[49])
                self.assertFalse(clicks)
                namespace.update(
                    but_extent=panel.extents, var_but_mat=panel.names,
                    var_dim={name: 4 for name in panel.names}, do_Obs=False,
                    func_but_text_han={'waiting': fig.text(0.95, 0.1, '')},
                    clii=namespace['tmp_press'][0][0], cljj=namespace['tmp_press'][0][1],
                )
                exec(select_code, namespace)
                self.assertEqual(namespace['var'], panel.names[49])
                self.assertEqual(panel.selected, panel.names[49])
                self.assertEqual(namespace['timer_action'], 'variable: ' + panel.names[49])
                self.assertTrue(all(namespace[key] for key in ('reload_map', 'reload_ew', 'reload_ns', 'reload_hov', 'reload_ts')))
                plt.close(fig)

    def test_hover_pages_and_non_blitting_backend(self):
        for blit in (True, False):
            with self.subTest(blit=blit):
                fig, science, panel = self.make_panel(51, blit=blit)
                first = panel.names[0]
                x0, x1, y0, y1 = panel.extents[first]
                x, y = fig.transFigure.transform(((x0 + x1) / 2, (y0 + y1) / 2))
                event = MouseEvent('motion_notify_event', fig.canvas, x, y)
                fig.canvas.callbacks.process('motion_notify_event', event)
                self.assertEqual(panel.tooltip.get_text(), first)
                self.page_click(panel, 'Next')
                self.assertFalse(panel.tooltip.get_visible())
                self.assertIsNone(panel.variable_at(0.07, 0.1))
                fig.canvas.callbacks.process('motion_notify_event', event)
                self.assertEqual(panel.tooltip.get_text(), panel.names[48])
                panel._hide_tooltip()
                self.assertFalse(panel.tooltip.get_visible())
                plt.close(fig)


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
                        input_mode='filename-leads' if dataset_count == 1 else None,
                        filename_lead=-12 if dataset_count == 1 else None,
                        lead_index=0 if dataset_count == 1 else 2,
                        ld_lst='0,1,2' if dataset_count == 2 else None,
                        ld_lab_lst='-36,-12,012' if dataset_count == 2 else None,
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
                    self.assertEqual(args.input_mode, kwargs['input_mode'])
                    self.assertEqual(args.filename_lead, kwargs['filename_lead'])
                    self.assertEqual(args.lead_index, kwargs['lead_index'])
                    self.assertEqual(args.ld_lst, kwargs['ld_lst'])
                    self.assertEqual(args.ld_lab_lst, kwargs['ld_lab_lst'])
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
