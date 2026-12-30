// SPDX-License-Identifier: MIT
import { createInterface } from 'node:readline';
import { resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { dispatchTool, MCP_TOOLS } from './mcp_tools.ts';

interface JsonRpcReq {
  readonly jsonrpc?: string;
  readonly id?: string | number | null;
  readonly method?: string;
  readonly params?: Record<string, unknown>;
}

export async function handleRpcMessage(msg: JsonRpcReq): Promise<Record<string, unknown> | null> {
  // Per JSON-RPC 2.0, notifications omit `id` and MUST NOT receive a response.
  if (msg.id === undefined) {
    return null;
  }
  const id = msg.id;
  if (msg.method === 'initialize') {
    return {
      jsonrpc: '2.0',
      id,
      result: {
        protocolVersion: '2024-11-05',
        capabilities: { tools: {} },
        serverInfo: { name: 'acopf-mcp', version: '0.1.0' },
      },
    };
  }
  if (msg.method === 'ping') {
    return { jsonrpc: '2.0', id, result: {} };
  }
  if (msg.method === 'tools/list') {
    return { jsonrpc: '2.0', id, result: { tools: MCP_TOOLS } };
  }
  if (msg.method === 'tools/call') {
    const toolName = String(msg.params?.name ?? '');
    const res = await dispatchTool(toolName, msg.params?.arguments);
    return { jsonrpc: '2.0', id, result: res };
  }
  return {
    jsonrpc: '2.0',
    id,
    error: { code: -32601, message: `Method not found: ${msg.method ?? ''}` },
  };
}

export function startStdioMcpServer(): void {
  const rl = createInterface({ input: process.stdin, crlfDelay: Infinity });
  let pending = Promise.resolve();
  rl.on('line', (line) => {
    pending = pending.then(async () => {
      const trimmed = line.trim();
      if (!trimmed) return;
      try {
        const req = JSON.parse(trimmed) as JsonRpcReq;
        const resp = await handleRpcMessage(req);
        if (resp !== null) {
          process.stdout.write(`${JSON.stringify(resp)}\n`);
        }
      } catch (err) {
        const msg = err instanceof Error ? err.message : String(err);
        process.stdout.write(`${JSON.stringify({ jsonrpc: '2.0', id: null, error: { code: -32700, message: msg } })}\n`);
      }
    });
  });
}

const isDirectRun = fileURLToPath(import.meta.url) === resolve(process.argv[1] ?? '');
if (isDirectRun) {
  startStdioMcpServer();
}
