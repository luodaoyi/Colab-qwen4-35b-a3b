import { spawn } from 'node:child_process';
import http from 'node:http';
import os from 'node:os';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import test from 'node:test';
import { fileURLToPath } from 'node:url';
import { buildChatMessages, mergeConfig, parseCliArgs } from '../launcher.mjs';
import { extractLauncherResult } from '../lib/colab-client.mjs';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');

test('parseCliArgs parses command, positionals, and flags', () => {
  const res = parseCliArgs(['chat', 'hello', 'world', '--image', 'a.png', '--max-tokens=256', '--mtp']);
  assert.equal(res.command, 'chat');
  assert.deepEqual(res.positionals, ['hello', 'world']);
  assert.equal(res.flags.image, 'a.png');
  assert.equal(res.flags['max-tokens'], '256');
  assert.equal(res.flags.mtp, true);
});

test('mergeConfig layers example, local, and CLI flags and locks G4', () => {
  const example = JSON.parse(fs.readFileSync(path.join(ROOT, 'config.example.json'), 'utf8'));
  const merged = mergeConfig(
    example,
    { quant: 'Q8_0', cloudflared_public_url: 'https://llm.test.dev' },
    { gpu: 'g4', alias: 'Qwen4-Custom', ctx: '262144', 'cf-token': 'tok123', 'wait-min': '90' }
  );
  assert.equal(merged.model_repo, 'yanauto/Qwen4-35B-A3B-Heretic-NVFP4-Dense8-Infernix');
  assert.equal(merged.model_alias, 'Qwen4-Custom');
  assert.equal(merged.quant, 'Q8_0');
  assert.equal(merged.accelerator, 'G4');
  assert.equal(merged.ctx_size, 262144);
  assert.equal(merged.cloudflared_token, 'tok123');
  assert.equal(merged.cloudflared_public_url, 'https://llm.test.dev');
  assert.equal(merged.wait_minutes, 90);

  assert.throws(
    () => mergeConfig(example, {}, { gpu: 'L4' }),
    /锁定仅使用 G4/
  );
});

test('extractLauncherResult extracts last marker line JSON', () => {
  const out = [
    '[12:00:00] downloading...',
    '__COLAB_LAUNCHER_RESULT__={"ok":true,"engine":"llama.cpp","ctx_size":1048576}',
  ].join('\n');
  const parsed = extractLauncherResult(out);
  assert.equal(parsed.ok, true);
  assert.equal(parsed.engine, 'llama.cpp');
  assert.equal(parsed.ctx_size, 1048576);
});

test('buildChatMessages builds text and base64 image payloads', () => {
  const textOnly = buildChatMessages({ prompt: 'hi' });
  assert.deepEqual(textOnly, [{ role: 'user', content: 'hi' }]);

  const tmpPng = path.join(ROOT, 'test', '_tmp_tiny.png');
  fs.writeFileSync(tmpPng, Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]));
  try {
    const mm = buildChatMessages({ prompt: 'describe', image: tmpPng });
    assert.equal(mm[0].role, 'user');
    assert.equal(mm[0].content[0].type, 'image_url');
    assert.match(mm[0].content[0].image_url.url, /^data:image\/png;base64,/);
    assert.deepEqual(mm[0].content[1], { type: 'text', text: 'describe' });
  } finally {
    fs.unlinkSync(tmpPng);
  }
});

test('colab_llm_launcher.ipynb is valid nbformat 4 and synced with remote/bootstrap.py', () => {
  const nb = JSON.parse(fs.readFileSync(path.join(ROOT, 'colab_llm_launcher.ipynb'), 'utf8'));
  const bootPy = fs.readFileSync(path.join(ROOT, 'remote', 'bootstrap.py'), 'utf8');

  assert.equal(nb.nbformat, 4);
  assert.ok(Array.isArray(nb.cells) && nb.cells.length >= 3);
  const cell1 = nb.cells[0].source.join('');
  const cell2 = nb.cells[1].source.join('');
  assert.match(cell1, /MODEL_REPO/);
  assert.match(cell1, /CTX_SIZE/);
  assert.match(cell1, /CLOUDFLARED_TOKEN/);
  assert.match(cell1, /INFERNIX_LOOP_ENABLED/);
  assert.match(cell1, /INFERNIX_LOOP_PASSES/);
  assert.match(cell1, /INFERNIX_KV_CAPACITY/);
  assert.match(cell2, /"infernix_loop_enabled"/);
  assert.match(cell2, /"infernix_kv_capacity"/);
  assert.ok(cell2.includes('base64.b64decode'));

  const m = cell2.match(/BOOT_B64\s*=\s*"([^"]+)"/);
  assert.ok(m, 'Notebook Cell 2 must embed BOOT_B64');
  const decoded = Buffer.from(m[1], 'base64').toString('utf8');
  assert.equal(decoded, bootPy);
});

test('bootstrap.py configures infernix, CUDA 13.4+, parallel=1, auth, /metrics block, and reasoning_effort mapping', () => {
  const bootPy = fs.readFileSync(path.join(ROOT, 'remote', 'bootstrap.py'), 'utf8');
  assert.match(bootPy, /def ensure_cuda_13_4_plus/);
  assert.match(bootPy, /def start_infernix_server/);
  assert.match(bootPy, /"--max-concurrency"/);
  assert.match(bootPy, /"--kv-capacity"/);
  assert.match(bootPy, /CMAKE_CUDA_ARCHITECTURES=120a/);
  assert.match(bootPy, /COLAB_PROXY_API_KEY/);
  assert.match(bootPy, /COLAB_PROXY_ENGINE/);
  assert.match(bootPy, /COLAB_PROXY_MODEL_ALIAS/);
  assert.match(bootPy, /def rewrite_response_json/);
  assert.match(bootPy, /max_output_tokens/);
  assert.match(bootPy, /max_completion_tokens/);
  assert.match(bootPy, /def collect_snapshot/);
  assert.match(bootPy, /def compute_prom_analytics/);
  assert.match(bootPy, /def _prom_quantile/);
  assert.match(bootPy, /def read_prom_metrics/);
  assert.match(bootPy, /def read_host_info/);
  assert.match(bootPy, /延迟分位与管道状态/);
  assert.match(bootPy, /并发 Batch 效率分布/);
  assert.match(bootPy, /\/api\/panel\/login/);
  assert.match(bootPy, /\/api\/panel\/snapshot/);
  assert.match(bootPy, /\/api\/panel\/stream/);
  assert.match(bootPy, /text\/event-stream/);
  assert.match(bootPy, /Colab LLM 实时推理监控台/);
  assert.match(bootPy, /prefers-color-scheme/);
  assert.match(bootPy, /"off":\s*"low"/);
  assert.match(bootPy, /path_only == "\/metrics"/);
  assert.match(bootPy, /"--parallel"/);
  assert.match(bootPy, /"medium":\s*"high"/);
  assert.match(bootPy, /"max":\s*"xhigh"/);
  assert.match(bootPy, /"minimal":\s*"low"/);
  assert.match(bootPy, /"none":\s*"low"/);
  assert.match(bootPy, /"--loop-adapter"/);
  assert.match(bootPy, /"--loop-passes"/);
  assert.match(bootPy, /id="liveFloat"/);
  assert.match(bootPy, /id="loopStrip"/);
});

test('mergeConfig parses loop flags and PANEL_HTML embedded JavaScript parses cleanly', () => {
  const example = JSON.parse(fs.readFileSync(path.join(ROOT, 'config.example.json'), 'utf8'));
  const mLoop = mergeConfig(example, {}, { loop: 'on', 'loop-passes': '3', 'kv-capacity': '3670016' });
  assert.equal(mLoop.infernix_loop_enabled, true);
  assert.equal(mLoop.infernix_loop_passes, 3);
  assert.equal(mLoop.infernix_kv_capacity, '3670016');

  const bootPy = fs.readFileSync(path.join(ROOT, 'remote', 'bootstrap.py'), 'utf8');
  const htmlMatch = bootPy.match(/PANEL_HTML = """([\s\S]*?)"""/);
  assert.ok(htmlMatch, 'PANEL_HTML should exist in bootstrap.py');
  assert.ok(!htmlMatch[1].includes('epKeysBody'), 'PANEL_HTML must not embed Key Manager table');
  assert.ok(htmlMatch[1].includes('href="/manager"'), 'PANEL_HTML should link to /manager');
  const scriptMatch = htmlMatch[1].match(/<script>([\s\S]*?)<\/script>/);
  assert.ok(scriptMatch, '<script> block should exist in PANEL_HTML');
  assert.doesNotThrow(() => new Function(scriptMatch[1]));

  const mgrMatch = bootPy.match(/MANAGER_HTML = """([\s\S]*?)"""/);
  assert.ok(mgrMatch, 'MANAGER_HTML should exist in bootstrap.py');
  assert.ok(mgrMatch[1].includes('epKeysBody'), 'MANAGER_HTML must contain epKeysBody');
  const mgrScriptMatch = mgrMatch[1].match(/<script>([\s\S]*?)<\/script>/);
  assert.ok(mgrScriptMatch, '<script> block should exist in MANAGER_HTML');
  assert.doesNotThrow(() => new Function(mgrScriptMatch[1]));
});

test('mergeConfig preserves endpoint_keys array and parses sync-keys / --endpoint-key', () => {
  const example = JSON.parse(fs.readFileSync(path.join(ROOT, 'config.example.json'), 'utf8'));
  const merged = mergeConfig(example, { endpoint_keys: [{ id: 'k_1', name: 'cli', key: 'sk-ep-12345678', enabled: true }] }, {});
  assert.equal(merged.endpoint_keys.length, 1);
  assert.equal(merged.endpoint_keys[0].name, 'cli');

  const parsed = parseCliArgs(['chat', 'hello', '--endpoint-key', 'sk-ep-abc']);
  assert.equal(parsed.command, 'chat');
  assert.equal(parsed.flags['endpoint-key'], 'sk-ep-abc');

  const syncParsed = parseCliArgs(['sync-keys']);
  assert.equal(syncParsed.command, 'sync-keys');
});

function getFreePort() {
  return new Promise((resolve, reject) => {
    const srv = http.createServer();
    srv.listen(0, '127.0.0.1', () => {
      const addr = srv.address();
      srv.close(() => resolve(addr.port));
    });
    srv.on('error', reject);
  });
}

function extractProxySource(bootPy) {
  const m = bootPy.match(/PROXY_SOURCE = r'''([\s\S]*?)'''(?:\r?\n)+def detect_backend_model_id/);
  assert.ok(m, 'PROXY_SOURCE must exist in remote/bootstrap.py');
  return m[1];
}

function resolvePythonBin() {
  return process.platform === 'win32' ? { cmd: 'py', prefixArgs: ['-3'] } : { cmd: 'python3', prefixArgs: [] };
}

async function startProxyInstance(proxyScriptPath, listenPort, backendPort, adminKey, keysFilePath, seedKeys = []) {
  const { cmd, prefixArgs } = resolvePythonBin();
  const proc = spawn(cmd, [...prefixArgs, '-u', proxyScriptPath, String(listenPort), String(backendPort)], {
    env: {
      ...process.env,
      COLAB_PROXY_API_KEY: adminKey,
      COLAB_PROXY_ENGINE: 'infernix',
      COLAB_PROXY_MODEL_ALIAS: 'Qwen4-35B-A3B',
      COLAB_PROXY_BACKEND_MODEL: 'backend-qwen4',
      COLAB_PROXY_ENDPOINT_KEYS_PATH: keysFilePath,
      COLAB_PROXY_ENDPOINT_KEYS_SEED: JSON.stringify(seedKeys),
    },
    stdio: ['ignore', 'pipe', 'pipe'],
  });
  const deadline = Date.now() + 8000;
  while (Date.now() < deadline) {
    if (proc.exitCode !== null) {
      throw new Error(`Proxy exited early with code ${proc.exitCode}`);
    }
    try {
      const r = await fetch(`http://127.0.0.1:${listenPort}/__proxy_health`);
      if (r.ok) return proc;
    } catch {
      // retry
    }
    await new Promise((r) => setTimeout(r, 100));
  }
  proc.kill();
  throw new Error('Proxy did not become ready in time');
}

test('proxy strictly isolates Panel Admin Key from /v1/* and supports Endpoint Key CRUD + persistence', async () => {
  const bootPy = fs.readFileSync(path.join(ROOT, 'remote', 'bootstrap.py'), 'utf8');
  const proxySource = extractProxySource(bootPy);
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'qwen4-proxy-test-'));
  const proxyScript = path.join(tmpDir, 'proxy.py');
  const keysFile = path.join(tmpDir, 'endpoint_keys.json');
  fs.writeFileSync(proxyScript, proxySource, 'utf8');

  const backendPort = await getFreePort();
  const mockBackend = http.createServer((req, res) => {
    let raw = '';
    req.on('data', (c) => { raw += c; });
    req.on('end', () => {
      if (req.url === '/v1/models') {
        res.writeHead(200, { 'Content-Type': 'application/json' });
        res.end(JSON.stringify({ object: 'list', data: [{ id: 'backend-qwen4', object: 'model' }] }));
        return;
      }
      if (req.url === '/v1/chat/completions') {
        res.writeHead(200, { 'Content-Type': 'application/json' });
        res.end(JSON.stringify({ id: 'chatcmpl-1', model: 'backend-qwen4', choices: [{ message: { role: 'assistant', content: 'ok' } }], usage: { completion_tokens: 2 } }));
        return;
      }
      if (req.url === '/props') {
        res.writeHead(200, { 'Content-Type': 'application/json' });
        res.end(JSON.stringify({ ok: true }));
        return;
      }
      res.writeHead(404);
      res.end('{}');
    });
  });
  await new Promise((resolve) => mockBackend.listen(backendPort, '127.0.0.1', resolve));

  const adminKey = 'sk-admin-secret-panel-only-1234';
  let listenPort = await getFreePort();
  let proc = await startProxyInstance(proxyScript, listenPort, backendPort, adminKey, keysFile);
  const baseUrl = () => `http://127.0.0.1:${listenPort}`;

  try {
    // 1. Login with Panel Admin Key and get session cookie
    const loginRes = await fetch(`${baseUrl()}/api/panel/login`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ token: adminKey }),
    });
    assert.equal(loginRes.status, 200);
    const cookieHeader = (loginRes.headers.get('set-cookie') || '').split(';')[0];
    assert.ok(cookieHeader.startsWith('colab_panel_auth='));

    // 2. Panel Admin Key (Bearer, x-api-key, and Cookie) MUST be rejected with 401 on /v1/* and /props
    for (const headers of [
      { Authorization: `Bearer ${adminKey}` },
      { 'x-api-key': adminKey },
      { Cookie: cookieHeader },
    ]) {
      const rModels = await fetch(`${baseUrl()}/v1/models`, { headers });
      assert.equal(rModels.status, 401, `GET /v1/models body: ${await rModels.text()}`);
      const rChat = await fetch(`${baseUrl()}/v1/chat/completions`, {
        method: 'POST',
        headers: { ...headers, 'Content-Type': 'application/json' },
        body: JSON.stringify({ model: 'Qwen4-35B-A3B', messages: [{ role: 'user', content: 'hi' }] }),
      });
      assert.equal(rChat.status, 401);
      const rProps = await fetch(`${baseUrl()}/props`, { headers });
      assert.equal(rProps.status, 401);
    }

    // 3. Panel Admin Key can access /api/panel/keys and /api/panel/quick-test
    const qtRes = await fetch(`${baseUrl()}/api/panel/quick-test`, {
      method: 'POST',
      headers: { Cookie: cookieHeader },
    });
    assert.equal(qtRes.status, 200);
    const qtJson = await qtRes.json();
    assert.equal(qtJson.model, 'Qwen4-35B-A3B');

    // 4. Reject creating an Endpoint Key equal to Panel Admin Key
    const sameKeyRes = await fetch(`${baseUrl()}/api/panel/keys`, {
      method: 'POST',
      headers: { Authorization: `Bearer ${adminKey}`, 'Content-Type': 'application/json' },
      body: JSON.stringify({ name: 'bad', key: adminKey }),
    });
    assert.equal(sameKeyRes.status, 400);

    // 5. Create an Endpoint Key, verify it accesses /v1/* (200) and CANNOT access /api/panel/keys (401)
    const createRes = await fetch(`${baseUrl()}/api/panel/keys`, {
      method: 'POST',
      headers: { Authorization: `Bearer ${adminKey}`, 'Content-Type': 'application/json' },
      body: JSON.stringify({ name: 'claude-code' }),
    });
    assert.equal(createRes.status, 201);
    const created = (await createRes.json()).item;
    assert.ok(created.key.startsWith('sk-ep-'));

    const epModels = await fetch(`${baseUrl()}/v1/models`, {
      headers: { Authorization: `Bearer ${created.key}` },
    });
    assert.equal(epModels.status, 200);

    const epChat = await fetch(`${baseUrl()}/v1/chat/completions`, {
      method: 'POST',
      headers: { Authorization: `Bearer ${created.key}`, 'Content-Type': 'application/json' },
      body: JSON.stringify({ model: 'Qwen4-35B-A3B', messages: [{ role: 'user', content: 'hi' }] }),
    });
    assert.equal(epChat.status, 200);

    const mgrPage = await fetch(`${baseUrl()}/manager`);
    assert.equal(mgrPage.status, 200);
    assert.match(await mgrPage.text(), /epKeysBody/);

    const snapRes = await fetch(`${baseUrl()}/api/panel/snapshot`, {
      headers: { Authorization: `Bearer ${adminKey}` },
    });
    assert.equal(snapRes.status, 200);
    const snapJson = await snapRes.json();
    assert.ok(
      (snapJson.proxy_access_logs || []).some((x) => x.key_alias === 'claude-code' && x.path === '/v1/chat/completions'),
      'proxy_access_logs should record key_alias for /v1/chat/completions'
    );

    const epPanel = await fetch(`${baseUrl()}/api/panel/keys`, {
      headers: { Authorization: `Bearer ${created.key}` },
    });
    assert.equal(epPanel.status, 401);

    // 6. Disable -> 401; re-enable -> 200; rotate -> old 401, new 200
    const disRes = await fetch(`${baseUrl()}/api/panel/keys/${created.id}`, {
      method: 'PATCH',
      headers: { Authorization: `Bearer ${adminKey}`, 'Content-Type': 'application/json' },
      body: JSON.stringify({ enabled: false }),
    });
    assert.equal(disRes.status, 200);
    assert.equal((await fetch(`${baseUrl()}/v1/models`, { headers: { Authorization: `Bearer ${created.key}` } })).status, 401);

    const rotRes = await fetch(`${baseUrl()}/api/panel/keys/${created.id}`, {
      method: 'PATCH',
      headers: { Authorization: `Bearer ${adminKey}`, 'Content-Type': 'application/json' },
      body: JSON.stringify({ enabled: true, rotate: true }),
    });
    assert.equal(rotRes.status, 200);
    const rotated = (await rotRes.json()).item;
    assert.notEqual(rotated.key, created.key);
    assert.equal((await fetch(`${baseUrl()}/v1/models`, { headers: { Authorization: `Bearer ${created.key}` } })).status, 401);
    assert.equal((await fetch(`${baseUrl()}/v1/models`, { headers: { Authorization: `Bearer ${rotated.key}` } })).status, 200);

    // 7. Persistence across proxy restart
    proc.kill();
    await new Promise((r) => setTimeout(r, 200));
    listenPort = await getFreePort();
    proc = await startProxyInstance(proxyScript, listenPort, backendPort, adminKey, keysFile);
    assert.equal((await fetch(`${baseUrl()}/v1/models`, { headers: { Authorization: `Bearer ${rotated.key}` } })).status, 200);

    // 8. Delete -> 401
    const delRes = await fetch(`${baseUrl()}/api/panel/keys/${created.id}`, {
      method: 'DELETE',
      headers: { Authorization: `Bearer ${adminKey}` },
    });
    assert.equal(delRes.status, 200);
    assert.equal((await fetch(`${baseUrl()}/v1/models`, { headers: { Authorization: `Bearer ${rotated.key}` } })).status, 401);
  } finally {
    try { proc.kill(); } catch {}
    mockBackend.close();
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});
