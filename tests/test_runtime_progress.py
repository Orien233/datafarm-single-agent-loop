import json
from datafarm.adapters.agent_harness.codex.native import save
from datafarm.orchestration.progress import publish, refresh_external_jobs


def test_publication_does_not_count_claims_or_heartbeats(tmp_path):
    work = tmp_path / 'work'
    (work / '.runtime').mkdir(parents=True)
    output = tmp_path / 'status.json'
    save(work / '.runtime/status-output.json', {'path': str(output), 'task_id': 'one'})
    save(work / 'state.json', {'status': 'working', 'phase': 'contact-probe', 'completed_episodes': 5})
    publish(work, {'status': 'driving'})
    first = json.loads(output.read_text())['tasks']['one']
    publish(work, {'status': 'driving'})
    second = json.loads(output.read_text())['tasks']['one']
    assert first['last_substantive_at'] == second['last_substantive_at']
    assert second['completed_episodes'] == 0 and second['reported_completed_episodes'] == 5
    save(work / '.runtime/control.json', {'last_result': {'status': 'complete', 'valid': True, 'episodes': 5}})
    publish(work, {'status': 'complete'})
    assert json.loads(output.read_text())['tasks']['one']['completed_episodes'] == 5


def test_external_monitor_exact_id_unknown_and_failure(tmp_path):
    state = {'status': 'working', 'external_jobs': [{'id': 'original', 'status': 'running', 'status_file': 'job.json'}]}
    save(tmp_path / 'state.json', state)
    assert refresh_external_jobs(tmp_path) == state
    save(tmp_path / 'job.json', {'id': 'wrong', 'status': 'complete'})
    assert refresh_external_jobs(tmp_path) == state
    save(tmp_path / 'job.json', {'id': 'original', 'status': 'finished', 'exit_code': 2})
    assert refresh_external_jobs(tmp_path)['external_jobs'][0]['status'] == 'failed'
    save(tmp_path / 'job.json', {'id': 'original', 'status': 'exported-unqualified', 'exit_code': 0})
    assert refresh_external_jobs(tmp_path)['external_jobs'][0]['status'] == 'finished'
