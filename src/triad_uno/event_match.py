"""Reserve the entire table before launch; retain leases after uncertain cleanup."""
import time
from .event_submissions import docker_run_command
from .event_runner import run_commands, CleanupError, Cancelled


def run_match(submissions, seed, config, pool, admission=None, cancel=None, game_id=None,
              allocation_timeout=600., execution_id=None, **runtime):
    if set(submissions) != set(range(config.players)):
        raise ValueError("one inspected image per configured seat is required")
    requirements = [submissions[s].limits for s in range(config.players)]
    pool.check_capacity(requirements)
    deadline = time.monotonic() + allocation_timeout
    lease = None
    while lease is None:
        if cancel is not None and cancel.is_set():
            raise Cancelled("allocation cancelled")
        if time.monotonic() >= deadline:
            raise TimeoutError("table allocation deadline exceeded")
        lease = pool.acquire(requirements)
        if lease is None:
            time.sleep(.05)
    token, devices = lease
    cleaned = True
    try:
        commands = {seat: docker_run_command(item.image, seat, item.limits,
                    bool(item.limits.gpu_bytes), devices[seat], execution_id=execution_id)
                    for seat, item in submissions.items()}
        return run_commands(commands, seed, config, admission=admission, cancel=cancel,
                            game_id=game_id, **runtime)
    except CleanupError as exc:
        cleaned = False
        pool.quarantine(token, exc)
        raise
    finally:
        if cleaned:
            pool.release(token)
