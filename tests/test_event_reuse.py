"""Process reuse must preserve fresh game state, bounded budgets, and leases."""
import sys
import threading
from unittest.mock import Mock, patch

import pytest
from triad_uno import engine
from triad_uno.event_match import run_match
from triad_uno.event_resources import ResourceLimits, ResourcePool
from triad_uno.event_runner import CleanupError, InfrastructureError, PersistentAgentPool, run_commands
from triad_uno.event_submissions import ImageSubmission

FIXTURE = '''import json,sys,time
initializations=0
for line in sys.stdin:
 m=json.loads(line);kind=m['type'];r={'request_id':m['request_id']}
 if kind=='initialize':
  initializations+=1
  state={'game_id':m['game_id'],'initializations':initializations,'decisions':0}
  r.update(type='ready',agent_state=state)
 elif kind=='act':
  state=m['agent_state']
  assert state['game_id']==m['game_id']
  state=dict(state);state['decisions']+=1
  r.update(type='action',action_id=m['observation']['legal_actions'][0]['action_id'],agent_state=state)
 else:r['type']='done'
 print(json.dumps(r),flush=True)
 if kind=='game_over' and len(sys.argv)>1:
  time.sleep(.02)
  break
'''


def commands(tmp_path, one_shot=False):
    path = tmp_path / 'agent.py'
    path.write_text(FIXTURE)
    return {seat: [sys.executable, str(path)] + (['exit'] if one_shot else []) for seat in range(4)}


def test_reuse_reinitializes_state_and_resets_budgets(tmp_path):
    table = PersistentAgentPool()
    argv = commands(tmp_path)
    config = engine.GameConfig(max_turns=12)
    try:
        first = run_commands(argv, 173, config, game_id='first', trusted_development=True,
                             persistent_pool=table)
        pids = {s: p.proc.pid for s, p in table.processes.items()}
        assert not first.faults and not any(first.fallbacks.values())
        limit = max(d['stdout_bytes'] for logs in first.diagnostics.values() if isinstance(logs, list) for d in logs) + 512
        # Each per-game budget fits, while accumulated output would not.
        second = run_commands(argv, 174, config, game_id='second', trusted_development=True,
                              persistent_pool=table, stdout_limit=limit)
        assert {s: p.proc.pid for s, p in table.processes.items()} == pids
        assert second.diagnostics['reused_seats'] == list(range(4))
        assert any(first.diagnostics[str(s)][0]['stdout_bytes'] + second.diagnostics[str(s)][0]['stdout_bytes'] > limit for s in range(4))
        assert not second.faults and not any(second.fallbacks.values())
        assert all(c['game_id'] == 'second' and c['initializations'] == 2 for c in second.checkpoints.values())
    finally:
        table.close()
    assert not table.processes


def test_single_game_agents_restart_without_boundary_faults(tmp_path):
    table = PersistentAgentPool()
    argv = commands(tmp_path, one_shot=True)
    try:
        for game_id in ('first', 'second', 'third'):
            result = run_commands(argv, 173, engine.GameConfig(max_turns=4), game_id=game_id,
                                  trusted_development=True, persistent_pool=table)
            assert not result.faults and not any(result.fallbacks.values())
            assert all(c['game_id'] == game_id for c in result.checkpoints.values())
    finally:
        table.close()


def test_failed_cleanup_keeps_lease_quarantined_and_cleans_other_seats():
    table = PersistentAgentPool()
    table.resource_pool = Mock()
    table.resource_token = 'lease'
    failed, healthy = Mock(), Mock()
    failed.close.side_effect = CleanupError('removal not confirmed')
    table.processes = {0: failed, 1: healthy}
    with pytest.raises(CleanupError):
        table.close()
    healthy.close.assert_called_once()
    table.resource_pool.quarantine.assert_called_once()
    table.resource_pool.release.assert_not_called()
    with pytest.raises(CleanupError):
        table.close()
    table.resource_pool.release.assert_not_called()


def test_rotate_compatible_images_preserves_table_lease(tmp_path):
    a = ImageSubmission('example/a@sha256:' + 'a'*64, 'sha256:'+'a'*64, ResourceLimits(scratch_bytes=128*1024**2))
    b = ImageSubmission('example/b@sha256:' + 'b'*64, 'sha256:'+'b'*64, ResourceLimits(scratch_bytes=128*1024**2))
    pool = ResourcePool(cpu=4, ram_bytes=4*1024**3, scratch_bytes=1024**3)
    table = PersistentAgentPool()
    calls = []
    def run(argv, *args, **kwargs):
        calls.append(dict(argv))
        return object()
    try:
        with patch('triad_uno.event_match.docker_run_command', side_effect=lambda item, seat, *args, **kw: ['docker','run',str(seat),item]), patch('triad_uno.event_match.run_commands', side_effect=run):
            run_match({0:a,1:a,2:b,3:b},173,engine.GameConfig(),pool,persistent_pool=table)
            token = table.resource_token
            run_match({0:b,1:a,2:b,3:a},174,engine.GameConfig(),pool,persistent_pool=table)
        assert table.resource_token == token
        assert len(pool.leases) == 1
        assert calls[1][0] == calls[0][2]
        assert calls[1][3] == calls[0][1]
    finally:
        table.close();pool.close()
    assert not pool.leases


def test_warm_cuda_failure_is_infrastructure_not_a_restart(tmp_path):
    table = PersistentAgentPool()
    argv = commands(tmp_path)
    try:
        run_commands(argv,173,engine.GameConfig(max_turns=4),trusted_development=True,persistent_pool=table)
        table.processes[0].failure = InfrastructureError('CUDA/driver error')
        with pytest.raises(InfrastructureError,match='CUDA'):
            run_commands(argv,174,engine.GameConfig(max_turns=4),trusted_development=True,persistent_pool=table)
    finally:
        table.close()


def test_only_pooled_tables_keep_docker_containers():
    item = ImageSubmission('example/a@sha256:'+'a'*64,'sha256:'+'a'*64,
                           ResourceLimits(scratch_bytes=128*1024**2))
    pool = ResourcePool(cpu=4,ram_bytes=4*1024**3,scratch_bytes=1024**3)
    table = PersistentAgentPool()
    seen = []
    def capture(argv,*args,**kwargs):
        seen.append(argv)
        return object()
    try:
        with patch('triad_uno.event_match.run_commands',side_effect=capture):
            run_match(dict.fromkeys(range(4),item),173,engine.GameConfig(),pool)
            run_match(dict.fromkeys(range(4),item),173,engine.GameConfig(),pool,persistent_pool=table)
        assert all('--rm' in argv for argv in seen[0].values())
        assert all('--rm' not in argv for argv in seen[1].values())
    finally:
        table.close();pool.close()


@pytest.mark.parametrize('state,expected',[
    ({'StartedAt':'old','Error':''},InfrastructureError),
    ({'StartedAt':'new','Error':'OCI startup failed'},InfrastructureError),
    ({'StartedAt':'new','Error':''},RuntimeError),
])
def test_docker_start_failure_is_distinct_from_agent_exit(state,expected):
    from triad_uno.event_runner import AgentProcess
    process = AgentProcess.__new__(AgentProcess)
    process.command = ['docker','start','--attach','--interactive','retained']
    process.proc = Mock()
    process.proc.stdout.read.return_value = b''
    process.proc.wait.return_value = 1
    process.previous_start = 'old'
    process.container_state = Mock(return_value=state)
    process.failure = None
    process._budget_lock = threading.RLock()
    process._read()
    assert type(process.failure) is expected


def test_restart_construction_failure_keeps_cleanup_ownership():
    from triad_uno.event_runner import AgentProcess
    process = AgentProcess.__new__(AgentProcess)
    process.proc = Mock()
    process.container_name = 'retained'
    process.container_state = Mock(return_value={'Running':False,'StartedAt':'old'})
    process._close_process = Mock()
    process.closed = False
    with patch('triad_uno.event_runner.AgentProcess',side_effect=InfrastructureError('cannot launch')):
        with pytest.raises(InfrastructureError):
            process.restart_container(1024,None)
    assert not process.closed


def test_transport_eof_cannot_hide_a_cuda_failure():
    from triad_uno.event_runner import AgentProcess
    process = AgentProcess.__new__(AgentProcess)
    process._budget_lock = threading.RLock()
    process.failure = None
    error = InfrastructureError('CUDA error')
    process._record_failure(error)
    process._record_failure(RuntimeError('agent exited'))
    process._record_failure(ValueError('stderr budget exceeded'))
    assert process.failure is error
