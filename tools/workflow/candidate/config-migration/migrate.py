def migrate(config):
    if config.get('schema') == 2:
        return config
    for project in config['projects']:
        project['workspace'] = project.pop('root')
    config['schema'] = 2
    return config
