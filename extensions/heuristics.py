"""Online heuristic controls with identical current information, no outage forecast.

SJF flow estimate accounts for currently queued jobs shorter than the incoming
job; future arrivals/outage recovery times are excluded. Estimates remain model
proxies, not actual future completion times. Tie-break is always node ID.
"""
import math


def candidates():
    fixed = [{'name': name} for name in ['FastestNode', 'LeastQueue', 'BestFidelity', 'GreedyFlow']]
    tuned = [{'name': 'GreedyScoreTuned', 'm': m, 'lambda': penalty}
             for m in [.5, 1., 2., 4.] for penalty in [0., .5, 1.]]
    return fixed+tuned


def choose(sim, policy):
    view = sim.observe()
    allowed = [i for i, yes in enumerate(view['mask'][:sim.nodes]) if yes]
    if not allowed:
        return sim.nodes
    def estimated_flow(node):
        queue = view['queued_durations'][node]
        duration = view['durations'][node]
        waiting = sum(queue if sim.discipline == 'fifo' else [x for x in queue if x <= duration])
        return view['task_age']+view['running_remaining'][node]+waiting+duration
    name = policy['name']
    if name == 'FastestNode':key = lambda i: view['durations'][i]
    elif name == 'LeastQueue':key = lambda i: len(view['queued_durations'][i])+int(view['running_remaining'][i] > 0)
    elif name == 'BestFidelity':key = lambda i: -view['qualities'][i]
    elif name == 'GreedyFlow':key = estimated_flow
    elif name == 'GreedyScoreTuned':
        key = lambda i: -(view['qualities'][i]-policy['m']*sim.beta*math.log1p(estimated_flow(i)/sim.time_scale)/math.log(2)-policy['lambda']*view['durations'][i]/sim.time_scale)
    else:raise ValueError(f'Unknown policy: {name}')
    return min(allowed, key=lambda i: (key(i), i))
