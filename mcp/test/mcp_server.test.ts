// SPDX-License-Identifier: MIT
import assert from 'node:assert/strict';
import { existsSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import test from 'node:test';
import { fileURLToPath } from 'node:url';
import { handleRpcMessage } from '../src/mcp_server.ts';

const HERE = dirname(fileURLToPath(import.meta.url));
function resolvePglibDir(): string {
  if (process.env.PGLIB_DIR && existsSync(process.env.PGLIB_DIR)) return process.env.PGLIB_DIR;
  const local = resolve(HERE, '..', '..', 'data', 'pglib-opf');
  if (existsSync(local)) return local;
  return resolve(HERE, '..', '..', '..', 'дослідження_AC-OPF', 'код_github', 'pglib-opf');
}
const PGLIB_DIR = resolvePglibDir();
const CASE14 = resolve(PGLIB_DIR, 'pglib_opf_case14_ieee.m');

test('MCP initialize, ping, and tools/list expose all 7 acopf tools', async () => {
  const init = await handleRpcMessage({ jsonrpc: '2.0', id: 1, method: 'initialize' });
  assert.equal((init?.result as Record<string, unknown>).protocolVersion, '2024-11-05');

  const ping = await handleRpcMessage({ jsonrpc: '2.0', id: 10, method: 'ping' });
  assert.deepEqual(ping?.result, {});

  const list = await handleRpcMessage({ jsonrpc: '2.0', id: 2, method: 'tools/list' });
  const tools = ((list?.result as Record<string, unknown>).tools as Array<{ name: string }>).map((t) => t.name);
  assert.deepEqual(tools, [
    'acopf_solve', 'acopf_verify_physics', 'acopf_certify',
    'acopf_bench', 'acopf_screen_n1', 'acopf_series', 'acopf_gpu_info',
  ]);

  const gpuResp = await handleRpcMessage({ jsonrpc: '2.0', id: 11, method: 'tools/call', params: { name: 'acopf_gpu_info', arguments: {} } });
  const gpuPayload = JSON.parse((gpuResp?.result as { content: Array<{ text: string }> }).content[0].text);
  assert.equal(typeof gpuPayload.available, 'boolean');
  assert.ok(typeof gpuPayload.backend === 'string' && gpuPayload.backend.length > 0);
});

test('MCP acopf_solve and acopf_verify_physics pass GS-1 on pglib case14', async () => {
  const resp = await handleRpcMessage({
    jsonrpc: '2.0',
    id: 3,
    method: 'tools/call',
    params: { name: 'acopf_solve', arguments: { grid_path: CASE14 } },
  });
  const result = resp?.result as { content: Array<{ text: string }>; isError?: boolean };
  assert.notEqual(result.isError, true);
  const payload = JSON.parse(result.content[0].text) as {
    ok: boolean;
    solution: Record<string, unknown>;
    verification: { feasible: boolean; total_cost: number; max_p_mismatch: number };
  };
  assert.equal(payload.ok, true);
  assert.equal(payload.verification.feasible, true);
  assert.ok(payload.verification.max_p_mismatch < 1e-9);
  assert.ok(Math.abs(payload.verification.total_cost - 2178.1) / 2178.1 < 5e-3);

  const verResp = await handleRpcMessage({
    jsonrpc: '2.0',
    id: 4,
    method: 'tools/call',
    params: { name: 'acopf_verify_physics', arguments: { grid_path: CASE14, solution: payload.solution } },
  });
  const verPayload = JSON.parse((verResp?.result as { content: Array<{ text: string }> }).content[0].text);
  assert.equal(verPayload.feasible, true);

  const certResp = await handleRpcMessage({
    jsonrpc: '2.0',
    id: 6,
    method: 'tools/call',
    params: { name: 'acopf_certify', arguments: { grid_path: CASE14, solution: payload.solution } },
  });
  const certPayload = JSON.parse((certResp?.result as { content: Array<{ text: string }> }).content[0].text);
  assert.equal(certPayload.valid_lower_bound, true);
  assert.ok(certPayload.optimality_gap_pct < 1.0);
});

test('MCP acopf_screen_n1 screens N-1 contingencies on case14', async () => {
  const resp = await handleRpcMessage({
    jsonrpc: '2.0',
    id: 5,
    method: 'tools/call',
    params: { name: 'acopf_screen_n1', arguments: { grid_path: CASE14, limit: 3 } },
  });
  const payload = JSON.parse((resp?.result as { content: Array<{ text: string }> }).content[0].text) as {
    tested_contingencies: number;
    results: Array<{ feasible: boolean }>;
  };
  assert.equal(payload.tested_contingencies, 3);
  // Branch 0 (1->2) is thermally infeasible (187 MW < 259 MW); branches 1 & 2 are feasible
  assert.equal(payload.results[0].feasible, false);
  assert.equal(payload.results[1].feasible, true);
  assert.equal(payload.results[2].feasible, true);
});
