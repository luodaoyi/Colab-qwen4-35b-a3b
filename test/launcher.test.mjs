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
  const scriptMatch = htmlMatch[1].match(/<script>([\s\S]*?)<\/script>/);
  assert.ok(scriptMatch, '<script> block should exist in PANEL_HTML');
  assert.doesNotThrow(() => new Function(scriptMatch[1]));
});
