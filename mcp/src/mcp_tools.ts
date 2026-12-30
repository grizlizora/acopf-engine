// SPDX-License-Identifier: MIT
import { randomUUID } from 'node:crypto';
import { writeFileSync, unlinkSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { runAcopfCli } from './engine_bridge.ts';

export interface McpToolDef {
  readonly name: string;
  readonly description: string;
  readonly inputSchema: Record<string, unknown>;
}

export const MCP_TOOLS: readonly McpToolDef[] = [
  {
    name: 'acopf_solve',
    description: 'Solve an AC-OPF grid (.m MATPOWER, .json, or PSS/E .raw) and verify GS-1 physics.',
    inputSchema: {
      type: 'object',
      properties: {
        grid_path: { type: 'string' },
        no_warmstart: { type: 'boolean' },
        no_td: { type: 'boolean' },
        no_pdas: { type: 'boolean' },
        certify: { type: 'boolean' },
      },
      required: ['grid_path'],
      additionalProperties: false,
    },
  },
  {
    name: 'acopf_verify_physics',
    description: 'Run independent solver-agnostic GS-1 Kirchhoff P/Q/|V|/S_ij verification on a solution JSON.',
    inputSchema: {
      type: 'object',
      properties: { grid_path: { type: 'string' }, solution: { type: 'object' } },
      required: ['grid_path', 'solution'],
      additionalProperties: false,
    },
  },
  {
    name: 'acopf_certify',
    description: 'Compute Plugin P1+H1 rigorous Neumaier-Shcherbina safe dual optimality certificate.',
    inputSchema: {
      type: 'object',
      properties: { grid_path: { type: 'string' }, solution: { type: 'object' } },
      required: ['grid_path', 'solution'],
      additionalProperties: false,
    },
  },
  {
    name: 'acopf_bench',
    description: 'Run a PGLib-OPF benchmark suite and return atomic metrics JSON.',
    inputSchema: {
      type: 'object',
      properties: { pglib_dir: { type: 'string' }, suite: { type: 'string', default: 'pglib-fast' } },
      required: ['pglib_dir'],
      additionalProperties: false,
    },
  },
  {
    name: 'acopf_screen_n1',
    description: 'Screen N-1 branch outage contingencies on a grid and verify GS-1 AC feasibility.',
    inputSchema: {
      type: 'object',
      properties: { grid_path: { type: 'string' }, limit: { type: 'integer', default: 4 } },
      required: ['grid_path'],
      additionalProperties: false,
    },
  },
  {
    name: 'acopf_series',
    description: 'Solve a multi-period AC-OPF series with optional coupled storage JSON.',
    inputSchema: {
      type: 'object',
      properties: {
        grid_paths: { type: 'array', items: { type: 'string' } },
        storage_path: { type: 'string' },
        undamped: { type: 'boolean' },
      },
      required: ['grid_paths'],
      additionalProperties: false,
    },
  },
  {
    name: 'acopf_gpu_info',
    description: 'Probe cross-vendor hardware GPU capabilities (Metal / Vulkan / DX12 / WebGPU).',
    inputSchema: { type: 'object', properties: {}, additionalProperties: false },
  },
];

function safePathArg(val: unknown, label: string): string {
  const s = String(val ?? '').trim();
  if (!s || s.startsWith('-')) throw new Error(`Invalid ${label}: positional path must not be empty or start with '-'`);
  return s;
}

export async function dispatchTool(
  name: string,
  rawArgs: unknown,
): Promise<{ content: Array<{ type: 'text'; text: string }>; isError?: boolean }> {
  const args = (rawArgs && typeof rawArgs === 'object' ? rawArgs : {}) as Record<string, unknown>;
  try {
    let data: unknown;
    if (name === 'acopf_solve') {
      const cli = ['solve', safePathArg(args.grid_path, 'grid_path')];
      if (args.no_warmstart) cli.push('--no-warmstart');
      if (args.no_td) cli.push('--no-td');
      if (args.no_pdas) cli.push('--no-pdas');
      if (args.certify) cli.push('--certify');
      data = await runAcopfCli(cli);
    } else if (name === 'acopf_verify_physics' || name === 'acopf_certify') {
      const gridPath = safePathArg(args.grid_path, 'grid_path');
      const tmp = join(tmpdir(), `acopf_${name}_${process.pid}_${randomUUID()}.json`);
      writeFileSync(tmp, JSON.stringify(args.solution ?? {}), 'utf-8');
      const sub = name === 'acopf_verify_physics' ? 'verify' : 'certify';
      try { data = await runAcopfCli([sub, gridPath, tmp]); }
      finally { unlinkSync(tmp); }
    } else if (name === 'acopf_bench') {
      const suite = typeof args.suite === 'string' ? args.suite : 'pglib-fast';
      data = await runAcopfCli(['bench', '--suite', suite, '--pglib-dir', safePathArg(args.pglib_dir, 'pglib_dir')]);
    } else if (name === 'acopf_screen_n1') {
      const limit = Number.isInteger(args.limit) ? String(args.limit) : '4';
      data = await runAcopfCli(['screen-n1', safePathArg(args.grid_path, 'grid_path'), '--limit', limit]);
    } else if (name === 'acopf_series') {
      const paths = Array.isArray(args.grid_paths) ? args.grid_paths.map((p) => safePathArg(p, 'grid_paths')) : [];
      const cli = ['series', ...paths];
      if (typeof args.storage_path === 'string' && args.storage_path) cli.push('--storage', safePathArg(args.storage_path, 'storage_path'));
      if (args.undamped) cli.push('--undamped');
      data = await runAcopfCli(cli);
    } else if (name === 'acopf_gpu_info') {
      data = await runAcopfCli(['gpu-info']);
    } else {
      return { content: [{ type: 'text', text: JSON.stringify({ error: `Unknown tool: ${name}` }) }], isError: true };
    }
    return { content: [{ type: 'text', text: JSON.stringify(data) }] };
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    return { content: [{ type: 'text', text: JSON.stringify({ error: msg }) }], isError: true };
  }
}
