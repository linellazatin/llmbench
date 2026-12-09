import assert from 'node:assert/strict';
import {buildContext} from './adapter.mjs';
assert.equal(await buildContext('context', async () => 'brief', 100), 'context\n\nbrief');
assert.equal(await buildContext('context', async () => '', 100), 'context');
console.log('visible checks passed');
