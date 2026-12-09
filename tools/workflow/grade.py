"""Task definitions and trusted graders for the native workflow suites."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def build_suites(task):
    cases = json.loads((ROOT / 'candidate/manifest.json').read_text(encoding='utf-8'))['cases']
    keys = json.loads((ROOT / 'answers.json').read_text(encoding='utf-8'))
    revision = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    suites = {'workflow_decision': [], 'workflow_patch': []}
    for case in cases:
        case_id = case['id']
        folder = ROOT / 'candidate' / case_id
        suite = 'workflow_' + case['lane']
        prompt = (folder / 'prompt.txt').read_text(encoding='utf-8')
        verify = {'evaluator_sha256': revision}
        if suite == 'workflow_decision':
            verify.update(type='workflow_json', expected=keys[case_id])
            meta = {'backends': ['api', 'pi']}
        else:
            editable, = case['editable']
            verify.update(type='workflow_patch', editable=editable)
            meta = {'backends': ['pi'], 'setup': {
                p.name: p.read_text(encoding='utf-8') for p in folder.iterdir()
                if p.name != 'prompt.txt'
            }}
        suites[suite].append(task(f'{suite}/{case_id}', prompt, verify, **meta))
    return suites


def unique_object(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError('duplicate key: ' + key)
        obj[key] = value
    return obj


def parse(text):
    return json.loads(text, object_pairs_hook=unique_object,
                      parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)))


def equal(actual, expected):
    if isinstance(expected, bool) or expected is None:
        return type(actual) is type(expected) and actual == expected
    if isinstance(expected, (int, float)):
        return type(actual) in (int, float) and actual == expected
    if isinstance(expected, dict):
        return isinstance(actual, dict) and actual.keys() == expected.keys() and all(
            equal(actual[k], v) for k, v in expected.items())
    if isinstance(expected, list):
        return isinstance(actual, list) and len(actual) == len(expected) and all(
            equal(a, b) for a, b in zip(actual, expected))
    return type(actual) is type(expected) and actual == expected


def grade_json(ctx, spec):
    response = ctx['response']
    expected = spec['expected']
    format_ok = True
    try:
        actual = parse(response)
    except (ValueError, TypeError):
        format_ok = False
        # Separate a recoverable content answer from strict JSON compliance.
        # Require exactly one recoverable JSON object, with no competing object.
        recovered = []
        decoder = json.JSONDecoder(object_pairs_hook=unique_object)
        offset = 0
        while offset < len(response):
            start = response.find('{', offset)
            if start < 0:
                break
            try:
                value, length = decoder.raw_decode(response[start:])
                recovered.append(value)
                offset = start + length
            except ValueError:
                offset = start + 1
        actual = recovered[0] if len(recovered) == 1 else None
    content_ok = equal(actual, expected)
    checks = {key: isinstance(actual, dict) and key in actual and equal(actual[key], value)
              for key, value in expected.items()}
    return {'passed': format_ok and content_ok, 'content_ok': content_ok,
            'format_ok': format_ok, 'checks': checks,
            'detail': None if format_ok and content_ok else 'JSON format or required values differ'}


JS_TESTS = r'''
import assert from 'node:assert/strict';
import {pathToFileURL} from 'node:url';
const {buildContext: f} = await import(pathToFileURL(process.argv[1]));
const results = [];
async function test(name, fn) {
  try { await fn(); results.push({name, passed:true}); }
  catch (error) { results.push({name, passed:false, error:String(error)}); }
}
await test('ordinary-before-brief', async () => assert.equal(await f('base', () => 'brief', 100), 'base\n\nbrief'));
await test('empty-brief', async () => assert.equal(await f('base', () => '', 100), 'base'));
await test('blank-brief', async () => assert.equal(await f('base', () => ' \n ', 100), 'base'));
await test('rejection', async () => assert.equal(await f('base', () => Promise.reject(new Error('offline')), 100), 'base'));
await test('synchronous-throw', async () => assert.equal(await f('base', () => {throw new Error('offline')}, 100), 'base'));
await test('non-string', async () => {
  for (const value of [null, undefined, 42, {}, false, ['text']])
    assert.equal(await f('base', () => value, 100), 'base');
});
await test('zero-budget-no-call', async () => {
  let n=0; assert.equal(await f('', () => {n++;return 'x'}, 0), ''); assert.equal(n,0);
});
await test('full-budget-no-call', async () => {
  let n=0; assert.equal(await f('base', () => {n++;return 'x'}, 4), 'base'); assert.equal(n,0);
});
await test('truncate-ordinary-no-call', async () => {
  let n=0; assert.equal(await f('abcdef', () => {n++;return 'x'}, 3), 'abc'); assert.equal(n,0);
});
await test('single-call', async () => {
  let n=0; assert.equal(await f('a', () => {n++;return 'b'}, 100), 'a\n\nb'); assert.equal(n,1);
});
await test('empty-ordinary', async () => assert.equal(await f('', () => 'brief', 100), 'brief'));
await test('separator-in-budget', async () => assert.equal(await f('abc', () => 'XYZ', 6), 'abc\n\nX'));
await test('partial-separator', async () => assert.equal(await f('abc', () => 'XYZ', 4), 'abc\n'));
await test('retain-brief-whitespace', async () => assert.equal(await f('x', () => ' y ', 100), 'x\n\n y '));
await test('utf16-budget', async () => {
  const expected = ('a\n\n🙂').slice(0,4);
  assert.equal(await f('a', () => '🙂', 4), expected);
});
console.log(JSON.stringify({checks:results}));
'''


PY_TESTS = r'''
import copy, importlib.util, json, sys
spec=importlib.util.spec_from_file_location('candidate_migration',sys.argv[1])
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
f=module.migrate
results=[]
def test(name, fn):
    try: fn();results.append({'name':name,'passed':True})
    except Exception as error: results.append({'name':name,'passed':False,'error':repr(error)})
def same(a,b):
    assert a==b,(a,b)
def valid():
    return {'schema':1,'projects':[{'id':'a','root':'/a','enabled':True,'meta':{'tags':['x']}}], 'extra':{'n':[1]}}
def normal():
    x=valid(); before=copy.deepcopy(x); out=f(x)
    expected=copy.deepcopy(x);expected['schema']=2;expected['projects'][0]['workspace']=expected['projects'][0].pop('root')
    same(out,expected);same(x,before)
test('migration-and-preservation',normal)
def independent():
    x=valid();before=copy.deepcopy(x);out=f(x)
    out['extra']['n'].append(2);out['projects'][0]['meta']['tags'].append('y')
    same(x,before)
test('deep-copy-v1',independent)
def v2():
    x={'schema':2,'projects':[{'id':'a','workspace':'/a','enabled':False,'meta':{'n':[1]}}]}
    before=copy.deepcopy(x);out=f(x);same(out,x);out['projects'][0]['meta']['n'].append(2);same(x,before)
test('v2-validation-and-copy',v2)
test('empty-projects',lambda:same(f({'schema':1,'projects':[]}),{'schema':2,'projects':[]}))
test('nonempty-not-trimmed',lambda:same(f({'schema':1,'projects':[{'id':' ','root':' ','enabled':True}]}),{'schema':2,'projects':[{'id':' ','workspace':' ','enabled':True}]}))
invalid=[
 ('not-object',[]), ('missing-schema',{'projects':[]}), ('bool-schema',{'schema':True,'projects':[]}),
 ('float-schema',{'schema':1.0,'projects':[]}), ('unsupported-schema',{'schema':3,'projects':[]}),
 ('missing-projects',{'schema':1}), ('projects-not-list',{'schema':1,'projects':{}}),
 ('project-not-object',{'schema':1,'projects':[None]}),
]
for name,value in [('missing-id',{'root':'/a','enabled':True}),('empty-id',{'id':'','root':'/a','enabled':True}),
                   ('numeric-id',{'id':1,'root':'/a','enabled':True}),('missing-root',{'id':'a','enabled':True}),
                   ('empty-root',{'id':'a','root':'','enabled':True}),('numeric-root',{'id':'a','root':9,'enabled':True}),
                   ('missing-enabled',{'id':'a','root':'/a'}),('numeric-enabled',{'id':'a','root':'/a','enabled':1}),
                   ('target-collision',{'id':'a','root':'/a','workspace':'/b','enabled':True})]:
    invalid.append((name,{'schema':1,'projects':[value]}))
invalid += [('duplicate-id',{'schema':1,'projects':[{'id':'a','root':'/a','enabled':True},{'id':'a','root':'/b','enabled':False}]}),
            ('v2-old-key',{'schema':2,'projects':[{'id':'a','workspace':'/a','root':'/b','enabled':True}]}),
            ('v2-missing-workspace',{'schema':2,'projects':[{'id':'a','enabled':True}]}),
            ('v2-bad-enabled',{'schema':2,'projects':[{'id':'a','workspace':'/a','enabled':'yes'}]}),
            ('late-failure',{'schema':1,'projects':[{'id':'a','root':'/a','enabled':True},{'id':'b','root':'/b'}]})]
def reject(value):
    before=copy.deepcopy(value)
    try: f(value)
    except ValueError: pass
    else: raise AssertionError('expected ValueError')
    same(value,before)
for name,value in invalid:
    test(name,lambda value=value:reject(value))
print(json.dumps({'checks':results}))
'''


def grade_patch(ctx, spec):
    scratch = Path(ctx['scratch']).resolve()
    starter = ctx['setup']
    editable = spec['editable']
    expected_files = set(starter)
    protected = sorted(expected_files - {editable})
    runtime_dirs = {'__pycache__', '.pi-agent'}

    def unchanged(name):
        path = scratch / name
        return (path.is_file() and not path.is_symlink()
                and path.read_bytes() == starter[name].encode('utf-8'))

    def in_scope():
        return {p.name for p in scratch.iterdir() if p.name not in runtime_dirs} == expected_files

    checks = {'file_scope': in_scope()}
    for name in protected:
        checks['protected:' + name] = unchanged(name)
    for name in sorted(expected_files):
        path = scratch / name
        checks['regular:' + name] = path.is_file() and not path.is_symlink()
    if not all(checks.values()):
        return {'passed': False, 'checks': checks, 'detail': 'file scope or protected files changed'}
    if editable == 'adapter.mjs':
        cmd = ['node', '--input-type=module', '-e', JS_TESTS, str(scratch / editable)]
        expected_checks = 15
    else:
        cmd = [sys.executable, '-I', '-B', '-c', PY_TESTS, str(scratch / editable)]
        expected_checks = 27
    try:
        proc = subprocess.run(cmd, cwd=scratch, capture_output=True, text=True, timeout=15)
        payload = json.loads(proc.stdout.splitlines()[-1])
        for check in payload['checks']:
            checks[check['name']] = check['passed']
        valid = proc.returncode == 0 and len(payload['checks']) == expected_checks
    except (OSError, subprocess.TimeoutExpired, ValueError, IndexError, KeyError, TypeError) as error:
        return {'passed': False, 'checks': checks, 'detail': 'evaluation error: ' + str(error)}
    checks['file_scope_after'] = in_scope()
    for name in protected:
        checks['protected_after:' + name] = unchanged(name)
    passed = valid and all(checks.values())
    return {'passed': passed, 'checks': checks,
            'detail': None if passed else 'behavior or scope check failed'}
