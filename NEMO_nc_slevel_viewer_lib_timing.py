import atexit
import csv
import os
import resource
from collections import defaultdict
from datetime import datetime

import numpy as np
import psutil

STATE_NAMES = ['var', 'ti', 'zz', 'ii', 'jj', 'ldi', 'xlim', 'ylim', 'secdataset_proc', 'hov_time', 'do_cont', 'do_grad',
               'z_meth', 'regrid_meth', 'Sec_regrid', 'Time_Diff', 'do_mask']

# Sub-stage marks, recorded from inside library functions (e.g. reload_map_data_comb) so that a
# single long stage in the main loop can be split into I/O, copying, weights, interpolation and regridding.
_sub = {'on': False, 'memory': False, 'marks': []}


def sub_enable(on, memory=False):
    _sub['on'] = bool(on)
    _sub['memory'] = bool(memory)
    _sub['marks'] = []


def sub_mark(name):
    """Record the end of a sub-stage. Does nothing unless enabled by sub_enable()."""
    if not _sub['on']:
        return
    if _sub['memory']:
        import psutil
        _sub['marks'].append((name, datetime.now(), psutil.Process(os.getpid()).memory_info().rss / 1024 / 1024))
    else:
        _sub['marks'].append((name, datetime.now()))


def sub_drain():
    """Return and clear the recorded sub-stage marks."""
    marks, _sub['marks'] = _sub['marks'], []
    return marks


def timed_user_wait(label, func, *args, timer_lst, do_timer, do_memory, **kwargs):
    if do_timer:
        mark = ('User wait: %s start' % label, datetime.now())
        if do_memory:
            mark += (psutil.Process(os.getpid()).memory_info().rss / 1024 / 1024,)
        timer_lst.append(mark)
    result = func(*args, **kwargs)
    if do_timer:
        mark = ('User wait: %s end' % label, datetime.now())
        if do_memory:
            mark += (psutil.Process(os.getpid()).memory_info().rss / 1024 / 1024,)
        timer_lst.append(mark)
    return result


def snapshot_state(local_vars):
    """Short, comparable repr of the user-selectable state."""
    return {k: repr(local_vars.get(k))[:80] for k in STATE_NAMES if k in local_vars}


def infer_trigger(prev, cur):
    """Name the state variables that changed between two loop iterations."""
    if prev is None:
        return 'initial'
    changed = [k for k in cur if prev.get(k) != cur[k]]
    if not changed:
        return 'redraw_only'
    if 'xlim' in changed or 'ylim' in changed:
        changed = [k for k in changed if k not in ('xlim', 'ylim')] + ['zoom']
    return '+'.join(changed)


class TimingLog:
    """Writes one CSV row per timed stage per redraw, and prints a per-trigger/stage summary at exit.

    The first stage of each loop ('Timer reset' -> 'Start loop') is the time spent waiting
    for user input, so it is logged with stage_type 'wait' and excluded from totals.
    """

    header = ['iteration', 'trigger', 'action', 'stage_from', 'stage_to', 'stage_type', 'seconds',
              'rss_mb', 'd_rss_mb', 'peak_rss_mb', 'reload_flags', 'grid_shape', 'ntime']

    def __init__(self, path=None):
        if path is None:
            path = 'NEMO_viewer_timing_%s.csv' % datetime.now().strftime('%Y%m%d_%H%M%S')
        self.path = path
        root, ext = os.path.splitext(path)
        self.summary_path = root + '_summary' + (ext or '.csv')
        self.iteration = 0
        self._fh = open(path, 'w', newline='')
        self._writer = csv.writer(self._fh)
        self._writer.writerow(self.header)
        self._fh.flush()
        self._rows = []
        atexit.register(self.close)
        print('Timing log: %s' % os.path.abspath(path))
        print('Timing summary: %s' % os.path.abspath(self.summary_path))

    def record(self, timer_lst, trigger, action='', reload_flags='', grid_shape='', ntime=''):
        self.iteration += 1
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024  # kB on Linux
        for i in range(1, len(timer_lst)):
            prev, cur = timer_lst[i - 1], timer_lst[i]
            secs = (cur[1] - prev[1]).total_seconds()
            rss = cur[2] if len(cur) > 2 else ''
            d_rss = (cur[2] - prev[2]) if (len(cur) > 2 and len(prev) > 2) else ''
            explicit_wait = (prev[0].startswith('User wait: ') and prev[0].endswith(' start')
                             and cur[0].startswith('User wait: ') and cur[0].endswith(' end'))
            stage_type = 'wait' if (explicit_wait
                                    or (prev[0] == 'Timer reset' and cur[0] == 'Button pressed')) else 'work'
            row = [self.iteration, trigger, action, prev[0], cur[0], stage_type, '%.6f' % secs,
                   rss if rss == '' else '%.1f' % rss, d_rss if d_rss == '' else '%.1f' % d_rss,
                   '%.1f' % peak, reload_flags, grid_shape, ntime]
            self._writer.writerow(row)
            self._rows.append((trigger, cur[0], stage_type, secs, d_rss, self.iteration))
        self._fh.flush()

    def summary(self):
        work = [r for r in self._rows if r[2] == 'work']
        if not work:
            return
        by_iter = defaultdict(float)
        iter_trig = {}
        by_stage = defaultdict(list)
        mem = defaultdict(list)
        for trig, stage, _, secs, d_rss, it in work:
            by_stage[(trig, stage)].append(secs)
            if d_rss != '':
                mem[(trig, stage)].append(d_rss)
            by_iter[it] += secs
            iter_trig[it] = trig
        by_iter_total = defaultdict(list)
        for it, tot in by_iter.items():
            by_iter_total[iter_trig[it]].append(tot)
        summary_rows = []
        print('\n==== Timing summary (%s) ====' % self.path)
        print('%-28s %5s %9s %9s' % ('trigger (per redraw)', 'n', 'mean(s)', 'max(s)'))
        for trig, vals in sorted(by_iter_total.items()):
            summary_rows.append(['trigger', trig, '', len(vals), '%.6f' % np.mean(vals),
                                 '', '', '%.6f' % np.max(vals), ''])
            print('%-28s %5d %9.3f %9.3f' % (trig[:28], len(vals), np.mean(vals), np.max(vals)))
        print('\n%-28s %-32s %5s %9s %9s %9s %9s' % ('trigger', 'stage', 'n', 'median', 'p95', 'max', 'dMB(med)'))
        for (trig, stage), vals in sorted(by_stage.items(), key=lambda kv: -np.sum(kv[1])):
            m = np.median(mem[(trig, stage)]) if mem[(trig, stage)] else float('nan')
            summary_rows.append(['stage', trig, stage, len(vals), '',
                                 '%.6f' % np.median(vals), '%.6f' % np.percentile(vals, 95),
                                 '%.6f' % np.max(vals), '' if np.isnan(m) else '%.1f' % m])
            print('%-28s %-32s %5d %9.3f %9.3f %9.3f %9.1f' % (trig[:28], stage[:32], len(vals), np.median(vals),
                                                                np.percentile(vals, 95), np.max(vals), m))
        with open(self.summary_path, 'w', newline='') as fh:
            writer = csv.writer(fh)
            writer.writerow(['summary_type', 'trigger', 'stage', 'n', 'mean_seconds',
                             'median_seconds', 'p95_seconds', 'max_seconds', 'median_d_rss_mb'])
            writer.writerows(summary_rows)

    def close(self):
        if self._fh.closed:
            return
        self._fh.close()
        self.summary()
