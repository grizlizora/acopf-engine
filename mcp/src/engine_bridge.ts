// SPDX-License-Identifier: MIT
import { spawn } from 'node:child_process';
import { existsSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

export function resolveAcopfBinary(env: NodeJS.ProcessEnv = process.env): string {
  if (env.ACOPF_BIN && existsSync(env.ACOPF_BIN)) {
    return env.ACOPF_BIN;
  }
  const here = dirname(fileURLToPath(import.meta.url));
  const engineRoot = resolve(here, '..', '..');
  const ext = process.platform === 'win32' ? '.exe' : '';
  for (const profile of ['release', 'debug']) {
    const candidate = resolve(engineRoot, 'target', profile, `acopf${ext}`);
    if (existsSync(candidate)) {
      return candidate;
    }
  }
  throw new Error(`acopf binary not found under ${resolve(engineRoot, 'target')}. Run cargo build --release.`);
}

export async function runAcopfCli(args: readonly string[]): Promise<unknown> {
  const bin = resolveAcopfBinary();
  return new Promise((resolvePromise, rejectPromise) => {
    const child = spawn(bin, [...args], { stdio: ['ignore', 'pipe', 'pipe'] });
    const outChunks: Buffer[] = [];
    const errChunks: Buffer[] = [];
    child.stdout.on('data', (c: Buffer) => outChunks.push(c));
    child.stderr.on('data', (c: Buffer) => errChunks.push(c));
    child.on('error', rejectPromise);
    child.on('close', (code) => {
      const stdout = Buffer.concat(outChunks).toString('utf8');
      if (code !== 0) {
        const trimmed = stdout.trim();
        if (trimmed.startsWith('{') || trimmed.startsWith('[')) {
          try {
            resolvePromise(JSON.parse(trimmed));
            return;
          } catch {
            // Fall through to error below when stdout is not valid JSON.
          }
        }
        const stderr = Buffer.concat(errChunks).toString('utf8');
        rejectPromise(new Error(`acopf exited with code ${code}: ${stderr || stdout}`));
        return;
      }
      try {
        resolvePromise(JSON.parse(stdout));
      } catch (err) {
        rejectPromise(err);
      }
    });
  });
}
