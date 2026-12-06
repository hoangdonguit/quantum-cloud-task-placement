"""Reference-scale, non-preemptive event scheduler for assigned tasks.

Inputs contain fixed node assignments, not a learned placement policy. Downtime
blocks new starts, lets running work finish, and retains queued work. No migration.
Future arrivals are used only to advance the event clock, never to rank the queue.
This offline kernel is NOT yet a Gym environment or a multi-agent algorithm.
"""
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class Task:
    identity: int
    arrival: float
    duration: float
    node: int
    quality: float = 1.0


@dataclass(frozen=True)
class Completion:
    identity: int
    node: int
    arrival: float
    start: float
    finish: float
    duration: float
    quality: float

    @property
    def flow(self):
        return self.finish - self.arrival

    @property
    def wait(self):
        return self.start - self.arrival


def simulate(tasks, nodes, discipline='fifo', downtime=None):
    """Return completions sorted by task ID; true duration equals SJF estimate here.

    At equal timestamps: arrivals are enqueued, completions free nodes, then all
    idle available nodes start work. Ties use arrival then task ID. Intervals are
    half-open [start,end). Queue choice sees only tasks that have already arrived.
    """
    if nodes < 1 or discipline not in ['fifo', 'sjf']:
        raise ValueError('Positive node count and fifo/sjf discipline required')
    tasks = sorted(tasks, key=lambda x: (x.arrival, x.identity))
    if len({x.identity for x in tasks}) != len(tasks):
        raise ValueError('Task IDs must be unique')
    for task in tasks:
        if (not 0 <= task.node < nodes or not math.isfinite(task.arrival)
                or task.arrival < 0 or not math.isfinite(task.duration)
                or task.duration <= 0 or not math.isfinite(task.quality)
                or not 0 <= task.quality <= 1):
            raise ValueError('Invalid task input')
    downtime = downtime or {}
    if any(node not in range(nodes) for node in downtime):
        raise ValueError('Unknown downtime node')
    intervals = {}
    for node in range(nodes):
        intervals[node] = sorted(downtime.get(node, []))
        previous_end = -1
        for start, end in intervals[node]:
            if not (math.isfinite(start) and math.isfinite(end) and 0 <= start < end) or start < previous_end:
                raise ValueError('Downtime must be finite, positive and non-overlapping')
            previous_end = end
    queues = [[] for _ in range(nodes)]
    running = [None] * nodes
    completed = []
    index = 0
    now = 0.0
    while index < len(tasks) or any(queues) or any(x is not None for x in running):
        while index < len(tasks) and tasks[index].arrival <= now:
            task = tasks[index]
            queues[task.node].append(task)
            index += 1
        for node in range(nodes):
            job = running[node]
            if job is not None and job.finish <= now:
                completed.append(job)
                running[node] = None
            blocked = any(start <= now < end for start, end in intervals[node])
            if running[node] is None and queues[node] and not blocked:
                key = (lambda task: (task.duration, task.arrival, task.identity)) if discipline == 'sjf' else (lambda task: (task.arrival, task.identity))
                task = min(queues[node], key=key)
                queues[node].remove(task)
                running[node] = Completion(task.identity, node, task.arrival, now,
                                           now + task.duration, task.duration, task.quality)
        events = [tasks[index].arrival] if index < len(tasks) else []
        events += [job.finish for job in running if job is not None]
        events += [end for node in range(nodes) if queues[node] and running[node] is None
                   for start, end in intervals[node] if start <= now < end]
        if events:
            now = min(value for value in events if value > now)
        elif any(queues) or any(x is not None for x in running):
            raise RuntimeError('No event can advance unfinished work')
    return sorted(completed, key=lambda x: x.identity)


def metrics(completions, beta=1.0, time_scale=120.0):
    """Episode metrics after draining queues; quality supplied by input, not Aer."""
    if not completions or not math.isfinite(time_scale) or time_scale <= 0 or not math.isfinite(beta) or beta < 0:
        raise ValueError('Nonempty completions, nonnegative beta and positive scale required')
    count = len(completions)
    return {'completed_tasks': count,
            'mean_T': sum(x.flow for x in completions)/count,
            'mean_wait': sum(x.wait for x in completions)/count,
            'mean_exec': sum(x.duration for x in completions)/count,
            'max_wait': max(x.wait for x in completions),
            'score': sum(x.quality-beta*math.log1p(x.flow/time_scale)/math.log(2)
                         for x in completions)/count}


def resolve_bids(bids, feasible):
    """Deterministic arbiter foundation only, NOT a trained multi-agent policy.

    Each node supplies one finite scalar; infeasible nodes are excluded. None
    means WAIT must be handled by a future online environment.
    """
    if len(bids) != len(feasible) or not all(math.isfinite(x) for x in bids):
        raise ValueError('Aligned finite bids and masks required')
    candidates = [i for i, allowed in enumerate(feasible) if allowed]
    return max(candidates, key=lambda i: (bids[i], -i)) if candidates else None
