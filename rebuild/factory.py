"""Explicit versioned environment selection; never infer a profile from weights."""


def simulator(config, split, corpus, confirmation_authorized=False):
    version = config.get('observation_version', 'full-fifo-fixed600')
    if version == 'compact58-v1':
        from rebuild.research_environment import ResearchSim
        cls = ResearchSim
    elif version == 'full-fifo-fixed600':
        from rebuild.environment import PlacementSim
        cls = PlacementSim
    else:
        raise ValueError(f'Unknown observation version: {version}')
    return cls(config, split, corpus, confirmation_authorized)


def environment(config, split, corpus):
    version = config.get('observation_version', 'full-fifo-fixed600')
    if version == 'compact58-v1':
        from rebuild.research_environment import ResearchEnv
        cls = ResearchEnv
    elif version == 'full-fifo-fixed600':
        from rebuild.environment import PlacementEnv
        cls = PlacementEnv
    else:
        raise ValueError(f'Unknown observation version: {version}')
    return cls(config, split, corpus)
