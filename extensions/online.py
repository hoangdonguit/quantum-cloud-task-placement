"""Online placement foundation with actual completion rewards and explicit WAIT.

Separate environment version: no historical checkpoint compatibility. Current
estimates are exact synthetic/model inputs; future jobs and outage calendars are
not part of observations. This class is not yet a Gym or MARL training adapter.
"""
from dataclasses import dataclass
import copy
import math

from extensions.event_queue import Completion, Task, metrics


@dataclass(frozen=True)
class Request:
    identity: int
    arrival: float
    durations: tuple
    qualities: tuple
    feasible: tuple


class OnlinePlacement:
    def __init__(self, requests, nodes, discipline='fifo', downtime=None,
                 beta=1.0, time_scale=120.0):
        if nodes < 1 or discipline not in ['fifo', 'sjf']:
            raise ValueError('Positive nodes and fifo/sjf required')
        if not math.isfinite(beta) or beta < 0 or not math.isfinite(time_scale) or time_scale <= 0:
            raise ValueError('Invalid reward parameters')
        self._requests = sorted(requests, key=lambda item: (item.arrival, item.identity))
        if not self._requests or len({r.identity for r in self._requests}) != len(self._requests):
            raise ValueError('Nonempty uniquely identified requests required')
        if any(a.arrival == b.arrival for a, b in zip(self._requests, self._requests[1:])):
            raise ValueError('v1 requires distinct arrivals; batch-arrival semantics not implemented')
        for r in self._requests:
            if not math.isfinite(r.arrival) or r.arrival < 0 or not all(len(x) == nodes for x in [r.durations, r.qualities, r.feasible]) or not any(r.feasible):
                raise ValueError('Invalid request shape, arrival or feasibility')
            if not all(math.isfinite(x) and x > 0 for x in r.durations) or not all(math.isfinite(x) and 0 <= x <= 1 for x in r.qualities):
                raise ValueError('Invalid duration/quality')
        self.nodes, self.discipline = nodes, discipline
        self.beta, self.time_scale = beta, time_scale
        self._downtime = copy.deepcopy(downtime or {})
        if any(node not in range(nodes) for node in self._downtime):
            raise ValueError('Unknown downtime node')
        for node, intervals in self._downtime.items():
            intervals.sort()
            previous = -1
            for start, end in intervals:
                if not (math.isfinite(start) and math.isfinite(end) and 0 <= start < end) or start < previous:
                    raise ValueError('Invalid downtime intervals')
                previous = end
        self.now = self._requests[0].arrival
        self.index = 0
        self.queues = [[] for _ in range(nodes)]
        self.running = [None] * nodes
        self.completed = []
        self.done = False
        self._earned = 0.0

    def _up(self, node):
        return not any(start <= self.now < end for start, end in self._downtime.get(node, []))

    def action_mask(self):
        if self.done:
            return [False] * (self.nodes + 1)
        request = self._requests[self.index]
        allowed = [bool(request.feasible[n] and self._up(n)) for n in range(self.nodes)]
        return allowed + [not any(allowed)]  # WAIT is only legal when placement is blocked.

    def observe(self):
        if self.done:
            return {'done': True}
        request = self._requests[self.index]
        return {'done': False, 'time': self.now, 'task_id': request.identity,
                'task_age': self.now-request.arrival,
                'durations': list(request.durations), 'qualities': list(request.qualities),
                'available': [self._up(n) for n in range(self.nodes)],
                'running_remaining': [max(0., x.finish-self.now) if x else 0. for x in self.running],
                'queued_durations': [[task.duration for task in queue] for queue in self.queues],
                'mask': self.action_mask()}

    def _service(self):
        for node in range(self.nodes):
            current = self.running[node]
            if current is not None and current.finish <= self.now:
                self.completed.append(current)
                self._earned += (current.quality-self.beta*math.log1p(current.flow/self.time_scale)/math.log(2))/len(self._requests)
                self.running[node] = None
            if self.running[node] is None and self.queues[node] and self._up(node):
                key = (lambda t: (t.duration, t.arrival, t.identity)) if self.discipline == 'sjf' else (lambda t: (t.arrival, t.identity))
                task = min(self.queues[node], key=key)
                self.queues[node].remove(task)
                self.running[node] = Completion(task.identity, node, task.arrival, self.now,
                                                self.now+task.duration, task.duration, task.quality)

    def _events(self):
        values = [x.finish for x in self.running if x is not None and x.finish > self.now]
        values += [point for intervals in self._downtime.values() for pair in intervals
                   for point in pair if point > self.now]
        return values

    def _advance(self, until):
        self._service()
        while True:
            events = self._events()
            if not events or min(events) > until:
                self.now = until
                self._service()
                return
            self.now = min(events)
            self._service()
            if self.now == until:
                return

    def step(self, action):
        if self.done or not isinstance(action, int) or not 0 <= action <= self.nodes or not self.action_mask()[action]:
            raise ValueError('Invalid or masked action')
        before = self._earned
        if action == self.nodes:
            events = self._events()
            if not events:
                raise RuntimeError('Blocked task has no recovery event')
            self._advance(min(events))
        else:
            request = self._requests[self.index]
            self.queues[action].append(Task(request.identity, request.arrival,
                                           request.durations[action], action, request.qualities[action]))
            self._service()
            self.index += 1
            if self.index < len(self._requests):
                self._advance(max(self.now, self._requests[self.index].arrival))
            else:
                while any(self.queues) or any(x is not None for x in self.running):
                    events = self._events()
                    if not events:
                        raise RuntimeError('Unfinished work has no completion/recovery event')
                    self._advance(min(events))
                self.done = True
        return self.observe(), self._earned-before, self.done

    def metrics(self):
        if not self.done:
            raise RuntimeError('Metrics require fully drained episode')
        return metrics(self.completed, self.beta, self.time_scale)

    def snapshot(self):
        """In-memory full state for deterministic engineering resume tests."""
        return copy.deepcopy(self)
