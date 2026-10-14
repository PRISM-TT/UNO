"""Reserve the entire table before launch; retain leases after uncertain cleanup."""
import time
from .event_submissions import docker_run_command
from .event_runner import run_commands, CleanupError, Cancelled


def run_match(submissions, seed, config, pool, admission=None, cancel=None, game_id=None,
              allocation_timeout=600., execution_id=None, persistent_pool=None,
              reclaim_idle=None, **runtime):
    if set(submissions) != set(range(config.players)):
        raise ValueError("one inspected image per configured seat is required")
    requirements = [submissions[s].limits for s in range(config.players)]
    pool.check_capacity(requirements)
    if persistent_pool is not None:
        if persistent_pool.cleanup_failed:
            raise CleanupError("persistent table has uncertain cleanup")
        available = list(persistent_pool.submissions)
        remap = {}
        for seat, item in submissions.items():
            old = next((s for s in available if persistent_pool.submissions[s] == item), None)
            if old is None:
                break
            available.remove(old)
            remap[seat] = old
        if (len(remap) == len(submissions) == len(persistent_pool.submissions)
                and persistent_pool.resource_pool is pool
                and persistent_pool.resource_token is not None):
            commands = {seat: persistent_pool.commands[old] for seat, old in remap.items()}
            previous = dict(persistent_pool.processes)
            persistent_pool.processes.clear()
            persistent_pool.processes.update({seat: previous[old] for seat, old in remap.items() if old in previous})
            persistent_pool.commands = commands
            persistent_pool.submissions = dict(submissions)
            try:
                return run_commands(commands, seed, config, admission=admission, cancel=cancel,
                                    game_id=game_id, persistent_pool=persistent_pool, **runtime)
            except CleanupError as exc:
                persistent_pool.cleanup_failed = True
                pool.quarantine(persistent_pool.resource_token, exc)
                raise
            except BaseException:
                persistent_pool.close()
                raise
        persistent_pool.close()
    deadline = time.monotonic() + allocation_timeout
    lease = None
    while lease is None:
        if cancel is not None and cancel.is_set():
            raise Cancelled("allocation cancelled")
        if time.monotonic() >= deadline:
            raise TimeoutError("table allocation deadline exceeded")
        lease = pool.acquire(requirements)
        if lease is None and reclaim_idle is not None:
            reclaim_idle()
            lease = pool.acquire(requirements)
        if lease is None:
            time.sleep(.05)
    token, devices = lease
    cleaned = True
    if persistent_pool is not None:
        persistent_pool.resource_pool = pool
        persistent_pool.resource_token = token
        persistent_pool.submissions = dict(submissions)
    try:
        commands = {seat: docker_run_command(item.image, seat, item.limits,
                    bool(item.limits.gpu_bytes), devices[seat], execution_id=execution_id)
                    for seat, item in submissions.items()}
        if persistent_pool is not None:
            commands = {seat: [arg for arg in command if arg != "--rm"]
                        for seat, command in commands.items()}
            persistent_pool.commands = commands
        return run_commands(commands, seed, config, admission=admission, cancel=cancel,
                            game_id=game_id, persistent_pool=persistent_pool, **runtime)
    except CleanupError as exc:
        cleaned = False
        if persistent_pool is not None:
            persistent_pool.cleanup_failed = True
        pool.quarantine(token, exc)
        raise
    except BaseException:
        if persistent_pool is not None:
            persistent_pool.close()
        raise
    finally:
        if cleaned and persistent_pool is None:
            pool.release(token)
