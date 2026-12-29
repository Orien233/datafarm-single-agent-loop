# Entry boundary tests for formal grounding qualification (dev-only bypass removed).
import json
import pytest
from datafarm.entry.phase35_grounding import run_preparation


@pytest.mark.parametrize('purpose,phase', [('wrong', 'open'), ('dev-only', 'grasp'), ('dev-only', 'micro_motion')])
def test_invalid_or_dev_only_scope_rejected_before_simulator(purpose, phase):
    def no_host():
        raise AssertionError('must reject before factory')
    with pytest.raises(ValueError):
        run_preparation(
            no_host,
            {},
            {},
            purpose=purpose,
            probes=[dict(phase=phase, api='move_gripper', request={'width_m': 0.01})],
        )


def test_source_mismatch_fails_before_qualification(monkeypatch, tmp_path):
    from datafarm.entry import phase35_grounding as entry

    def reject(*a):
        raise ValueError('native rollout settings differ from scene check')

    monkeypatch.setattr(entry, 'checked_factory', reject)
    paths = []
    for n in ('layout', 'check', 'native-config', 'probes', 'prepared'):
        path = tmp_path / (n + '.json')
        path.write_text('{}')
        paths.append(path)
    args = [
        '--work', str(tmp_path),
        '--layout', str(paths[0]),
        '--check', str(paths[1]),
        '--native-config', str(paths[2]),
        '--probes', str(paths[3]),
        '--output', str(tmp_path / 'out'),
        '--purpose', 'task-qualification',
    ]
    assert entry.main(args) == 1
    r = json.loads((tmp_path / 'out/result.json').read_text())
    assert not r['task_qualified'] and not r['collection_authorized']
    with pytest.raises(SystemExit):
        entry.main(args)
