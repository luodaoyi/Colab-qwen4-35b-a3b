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
  if (process.env.PYTHON) return { cmd: process.env.PYTHON, prefixArgs: [] };
  return process.platform === 'win32' ? { cmd: 'py', prefixArgs: ['-3'] } : { cmd: 'python3', prefixArgs: [] };
}

async function runProxyPython(code) {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'qwen4-proxy-unit-'));
  const proxyScript = path.join(tmpDir, 'proxy.py');
  fs.writeFileSync(proxyScript, extractProxySource(fs.readFileSync(path.join(ROOT, 'remote', 'bootstrap.py'), 'utf8')));
  const { cmd, prefixArgs } = resolvePythonBin();
  try {
    const proc = spawn(cmd, [...prefixArgs, '-c', `import runpy, sys\nsys.argv = sys.argv[1:]\np = runpy.run_path(sys.argv[0])\n${code}`, proxyScript, '0', '0'], {
      env: {
        ...process.env,
        COLAB_PROXY_API_KEY: 'unit-admin',
        COLAB_PROXY_ENGINE: 'infernix',
        COLAB_PROXY_ENDPOINT_KEYS_PATH: path.join(tmpDir, 'keys.json'),
        COLAB_PROXY_ENDPOINT_KEYS_SEED: '[]',
        COLAB_PROXY_MAX_IMAGES: '2',
        COLAB_PROXY_WATCHDOG: '0',
      },
      stdio: ['ignore', 'pipe', 'pipe'],
    });
    let output = '';
    proc.stdout.on('data', (chunk) => { output += chunk; });
    proc.stderr.on('data', (chunk) => { output += chunk; });
    const exitCode = await new Promise((resolve, reject) => {
      proc.once('error', reject);
      proc.once('exit', resolve);
    });
    assert.equal(exitCode, 0, output);
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
}

test('proxy prunes five historical images to the latest two for chat, messages, and responses', async () => {
  await runProxyPython(`
import json
normalize = p['normalize_payload_with_meta']
marker = '[历史图片已自动省略以保护 GPU 稳定性]'
for route, key, kinds, text_type in (
    ('/v1/chat/completions', 'messages', ('image_url', 'input_image', 'image'), 'text'),
    ('/v1/messages', 'messages', ('image', 'image_url'), 'text'),
    ('/v1/responses', 'input', ('input_image', 'image_url', 'image'), 'input_text'),
):
    for kind in kinds:
        images = [{'type': kind, 'image_url': {'url': f'image-{i}'}} for i in range(5)]
        messages = [{'role': 'user', 'content': [image, {'type': text_type, 'text': str(i)}]} for i, image in enumerate(images)]
        raw = json.dumps({key: messages}).encode()
        body, has_media = normalize(raw, route)
        assert has_media
        data = json.loads(body)
        blocks = [m['content'][0] for m in data[key]]
        assert blocks[:3] == [{'type': text_type, 'text': marker}] * 3, blocks
        assert blocks[3:] == images[3:], blocks
        assert [m['content'][1]['text'] for m in data[key]] == list(map(str, range(5)))
        assert p['normalize_payload'](raw, route) == body
        again, still_media = normalize(body, route)
        assert again == body and still_media
        for limit in (0, -1):
            normalize.__globals__['MAX_IMAGES'] = limit
            unlimited, media = normalize(raw, route)
            assert media and [m['content'][0] for m in json.loads(unlimited)[key]] == images
        normalize.__globals__['MAX_IMAGES'] = 2
for raw in (b'invalid json', b'[]', b'null'):
    assert normalize(raw, '/v1/chat/completions') == (raw, False)
text = b'{"messages":[{"role":"user","content":"hello"}]}'
assert not normalize(text, '/v1/chat/completions')[1]
assert not normalize(b'{"input":"hello"}', '/v1/responses')[1]
`);
});

test('MediaConcurrencyGate allows concurrent text and gives waiting media exclusive access', async () => {
  await runProxyPython(`
import threading
from concurrent.futures import ThreadPoolExecutor
gate = p['MediaConcurrencyGate']()
text_a, text_b, media_a, media_b, late_text = [threading.Event() for _ in range(5)]
release_text, release_media_a, release_media_b = [threading.Event() for _ in range(3)]
order = []
def hold(name, is_media, entered, release):
    with gate.hold(is_media):
        order.append(name)
        entered.set()
        assert release.wait(5), name
with ThreadPoolExecutor(max_workers=5) as pool:
    a = pool.submit(hold, 'text-a', False, text_a, release_text)
    assert text_a.wait(3)
    b = pool.submit(hold, 'text-b', False, text_b, release_text)
    assert text_b.wait(3), 'text requests must overlap'
    m = pool.submit(hold, 'media-a', True, media_a, release_media_a)
    with gate.condition:
        assert gate.condition.wait_for(lambda: gate.waiting_media == 1, timeout=3)
    late = pool.submit(hold, 'late-text', False, late_text, release_text)
    assert not media_a.is_set() and not late_text.is_set()
    release_text.set()
    assert media_a.wait(3)
    assert not late_text.is_set()
    n = pool.submit(hold, 'media-b', True, media_b, release_media_b)
    with gate.condition:
        assert gate.condition.wait_for(lambda: gate.waiting_media == 1, timeout=3)
    assert not media_b.is_set()
    release_media_a.set()
    assert media_b.wait(3)
    assert not late_text.is_set()
    release_media_b.set()
    assert late_text.wait(3)
    for future in (a, b, m, n, late):
        future.result(timeout=3)
assert order[2:] == ['media-a', 'media-b', 'late-text'], order
for is_media in (True, False):
    try:
        with gate.hold(is_media):
            raise ValueError('release on failure')
    except ValueError:
        pass
assert gate.active_text == 0 and not gate.active_media and gate.waiting_media == 0
`);
});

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
      COLAB_PROXY_MAX_IMAGES: '2',
      COLAB_PROXY_WATCHDOG: '0',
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

test('proxy returns clean 503 JSON for closed and disconnected backends and remains usable', async () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'qwen4-proxy-503-'));
  const proxyScript = path.join(tmpDir, 'proxy.py');
  fs.writeFileSync(proxyScript, extractProxySource(fs.readFileSync(path.join(ROOT, 'remote', 'bootstrap.py'), 'utf8')));
  const backendPort = await getFreePort();
  const listenPort = await getFreePort();
  const key = 'sk-ep-stability-test';
  let disconnect = true;
  const backend = http.createServer((req, res) => {
    if (disconnect) {
      req.socket.destroy();
      return;
    }
    let body = '';
    req.on('data', (chunk) => { body += chunk; });
    req.on('end', () => {
      res.writeHead(200, { 'Content-Type': 'application/json', 'Content-Length': Buffer.byteLength(body) });
      res.end(body);
    });
  });
  let proc;
  try {
    proc = await startProxyInstance(proxyScript, listenPort, backendPort, 'admin-test', path.join(tmpDir, 'keys.json'), [
      { id: 'stability', name: 'stability', key, enabled: true },
    ]);
    const images = Array.from({ length: 5 }, (_, i) => ({ type: 'image_url', image_url: { url: `image-${i}` } }));
    const request = (route = '/v1/chat/completions') => fetch(`http://127.0.0.1:${listenPort}${route}`, {
      method: 'POST',
      headers: { Authorization: `Bearer ${key}`, 'Content-Type': 'application/json' },
      body: JSON.stringify({ [route === '/v1/responses' ? 'input' : 'messages']: [{ role: 'user', content: images }] }),
      signal: AbortSignal.timeout(5000),
    });
    const check503 = async () => {
      const res = await request();
      assert.equal(res.status, 503);
      assert.match(res.headers.get('content-type'), /application\/json/);
      const body = await res.json();
      assert.equal(body.error.code, 503);
      assert.equal(body.error.type, 'backend_unavailable');
      assert.ok(body.error.message);
    };
    await check503();
    await new Promise((resolve) => backend.listen(backendPort, '127.0.0.1', resolve));
    await check503();
    disconnect = false;
    for (const route of ['/v1/chat/completions', '/v1/messages', '/v1/responses']) {
      const recovered = await request(route);
      assert.equal(recovered.status, 200);
      const body = await recovered.json();
      const blocks = (body.input || body.messages)[0].content;
      assert.deepEqual(blocks.slice(3), images.slice(3));
      assert.deepEqual(blocks.slice(0, 3), Array(3).fill({
        type: route === '/v1/responses' ? 'input_text' : 'text',
        text: '[历史图片已自动省略以保护 GPU 稳定性]',
      }));
    }
    const health = await (await fetch(`http://127.0.0.1:${listenPort}/__proxy_health`)).json();
    assert.equal(health.backend_restarting, false);
    assert.equal(health.backend_restart_count, 0);
  } finally {
    if (proc) {
      proc.kill();
      await new Promise((resolve) => proc.once('exit', resolve));
    }
    backend.closeAllConnections();
    if (backend.listening) await new Promise((resolve) => backend.close(resolve));
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test('backend watchdog restores the launch spec, authenticates readiness, and respects restart cooldown', async () => {
  await runProxyPython(`
import json, tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
watchdog = p['backend_watchdog_loop']
g = watchdog.__globals__
clock = [0]
launches = []
probes = []
class StopWatchdog(BaseException):
    pass
def sleep(seconds):
    if len(launches) == 2 and seconds == 5:
        raise StopWatchdog()
    clock[0] += seconds
def tcp_probe(address, timeout):
    probes.append(clock[0])
    assert address == ('127.0.0.1', 0)
    raise ConnectionRefusedError()
class Process:
    def __init__(self):
        self.polls = 0
    def poll(self):
        self.polls += 1
        return None if self.polls <= 2 else 1
class Connection:
    def __init__(self, *args, **kwargs):
        self.status = 503 if len(launches) == 1 and clock[0] == 10 else 200
    def request(self, method, path, headers):
        assert g['BACKEND_RESTARTING']
        assert (method, path) == ('GET', '/v1/models')
        assert headers == {'Authorization': 'Bearer unit-admin'}
    def getresponse(self):
        return SimpleNamespace(status=self.status)
    def close(self):
        pass
def launch(cmd, **kwargs):
    assert cmd == ['backend', '--port', '0']
    assert kwargs['env']['LD_LIBRARY_PATH'] == '/test/cuda'
    assert kwargs['stdout'].mode == 'a'
    assert kwargs['stderr'] == g['subprocess'].STDOUT
    assert kwargs['start_new_session']
    launches.append(clock[0])
    return Process()
with tempfile.TemporaryDirectory() as tmp:
    g['BACKEND_SPEC_PATH'] = Path(tmp) / 'spec.json'
    g['SERVER_LOG_PATH'] = Path(tmp) / 'server.log'
    g['SERVER_LOG_PATH'].write_text('previous log\\n')
    writer = runpy.run_path(${JSON.stringify(path.join(ROOT, 'remote', 'bootstrap.py'))})['write_backend_spec']
    writer.__globals__['BACKEND_SPEC_PATH'] = g['BACKEND_SPEC_PATH']
    writer(['old-backend'], {})
    assert json.loads(g['BACKEND_SPEC_PATH'].read_text()) == {'cmd': ['old-backend'], 'ld_library_path': ''}
    writer(['backend', '--port', '0'], {'LD_LIBRARY_PATH': '/test/cuda'})
    assert json.loads(g['BACKEND_SPEC_PATH'].read_text()) == {'cmd': ['backend', '--port', '0'], 'ld_library_path': '/test/cuda'}
    assert not g['BACKEND_SPEC_PATH'].with_suffix('.tmp').exists()
    with patch.object(g['time'], 'sleep', sleep), patch.object(g['time'], 'monotonic', lambda: clock[0]), patch.object(g['socket'], 'create_connection', tcp_probe), patch.object(g['http'].client, 'HTTPConnection', Connection), patch.object(g['subprocess'], 'Popen', launch):
        try:
            watchdog()
        except StopWatchdog:
            pass
    assert g['SERVER_LOG_PATH'].read_text() == 'previous log\\n'
assert launches[0] == 10, launches
assert launches[1] - launches[0] >= 30, launches
assert probes[:2] == [5, 10]
assert g['BACKEND_RESTART_COUNT'] == 2
assert not g['BACKEND_RESTARTING']
`);
});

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
