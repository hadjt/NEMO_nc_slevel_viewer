import unittest
from datetime import datetime
from types import SimpleNamespace
from unittest.mock import Mock, patch

from NEMO_nc_slevel_viewer_lib_timing import timed_user_wait


class TimedUserWaitTests(unittest.TestCase):
    def test_wait_arguments_result_and_marks_for_each_flag_combination(self):
        for do_timer, do_memory in ((False, False), (False, True), (True, False), (True, True)):
            with self.subTest(do_timer=do_timer, do_memory=do_memory):
                initial = ('existing mark', datetime(2026, 1, 1))
                marks = [initial]
                result = [(0.3, 0.4)]

                def wait(count, *, timeout):
                    self.assertEqual((count, timeout), (1, 3))
                    self.assertEqual(len(marks), 2 if do_timer else 1)
                    if do_timer:
                        self.assertEqual(marks[-1][0], 'User wait: selection start')
                    return result

                with patch('NEMO_nc_slevel_viewer_lib_timing.psutil.Process') as process:
                    process.return_value.memory_info.side_effect = [
                        SimpleNamespace(rss=64 * 1024 * 1024),
                        SimpleNamespace(rss=65 * 1024 * 1024),
                    ]
                    self.assertIs(
                        timed_user_wait(
                            'selection', wait, 1, timeout=3, timer_lst=marks,
                            do_timer=do_timer, do_memory=do_memory,
                        ),
                        result,
                    )
                    self.assertEqual(process.call_count, 2 if do_timer and do_memory else 0)
                self.assertEqual(marks[0], initial)
                self.assertEqual(len(marks), 3 if do_timer else 1)
                if do_timer:
                    self.assertEqual(marks[-1][0], 'User wait: selection end')
                    self.assertLessEqual(marks[1][1], marks[2][1])
                    self.assertEqual(len(marks[1]), 3 if do_memory else 2)
                    self.assertEqual(len(marks[2]), 3 if do_memory else 2)
                    if do_memory:
                        self.assertEqual([mark[2] for mark in marks[1:]], [64., 65.])

    def test_wait_error_propagates_without_an_end_mark(self):
        marks = []
        wait = Mock(side_effect=RuntimeError('wait failed'))
        with self.assertRaisesRegex(RuntimeError, 'wait failed'):
            timed_user_wait(
                'selection', wait, timer_lst=marks, do_timer=True, do_memory=False,
            )
        self.assertEqual([mark[0] for mark in marks], ['User wait: selection start'])


if __name__ == '__main__':
    unittest.main()
