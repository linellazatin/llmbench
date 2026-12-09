from copy import deepcopy

def migrate(config):
    if not isinstance(config, dict):
        raise ValueError('config must be an object')
    schema = config.get('schema')
    if type(schema) is not int or schema not in (1, 2):
        raise ValueError('invalid schema')
    projects = config.get('projects')
    if not isinstance(projects, list):
        raise ValueError('invalid projects')
    field, forbidden = ('root', 'workspace') if schema == 1 else ('workspace', 'root')
    seen = set()
    for project in projects:
        if not isinstance(project, dict):
            raise ValueError('invalid project')
        ident, path = project.get('id'), project.get(field)
        if not isinstance(ident, str) or not ident or ident in seen:
            raise ValueError('invalid id')
        if not isinstance(path, str) or not path or forbidden in project:
            raise ValueError('invalid workspace')
        if type(project.get('enabled')) is not bool:
            raise ValueError('invalid enabled')
        seen.add(ident)
    result = deepcopy(config)
    if schema == 1:
        result['schema'] = 2
        for project in result['projects']:
            project['workspace'] = project.pop('root')
    return result
