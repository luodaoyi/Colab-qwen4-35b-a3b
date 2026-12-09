#!/usr/bin/env node
import fs from 'node:fs';
import path from 'node:path';
import readline from 'node:readline/promises';
import { stdin as input, stdout as output } from 'node:process';
import { fileURLToPath } from 'node:url';
import { colabPanel, executeRemoteBootstrap, extractLauncherResult } from './lib/colab-client.mjs';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const EXAMPLE_CFG_PATH = path.join(__dirname, 'config.example.json');
const LOCAL_CFG_PATH = path.join(__dirname, 'config.local.json');
const STATE_PATH = path.join(__dirname, 'state.json');
const BOOTSTRAP_PATH = path.join(__dirname, 'remote', 'bootstrap.py');

export function parseCliArgs(argv) {
  const args = [...argv];
  const command = args.shift() || 'help';
  const positionals = [];
  const flags = {};

  for (let i = 0; i < args.length; i += 1) {
    const token = args[i];
    if (!token.startsWith('--')) {
      positionals.push(token);
      continue;
    }
    const eqIdx = token.indexOf('=');
    if (eqIdx !== -1) {
      const k = token.slice(2, eqIdx);
      flags[k] = token.slice(eqIdx + 1);
      continue;
    }
    const key = token.slice(2);
    const next = args[i + 1];
    if (next !== undefined && !next.startsWith('--')) {
      flags[key] = next;
      i += 1;
    } else {
      flags[key] = true;
    }
  }
  return { command, positionals, flags };
}

export function mergeConfig(exampleCfg, localCfg = {}, flags = {}) {
  const merged = { ...exampleCfg, ...localCfg };
  const flagMap = {
    repo: ['model_repo', String],
    alias: ['model_alias', String],
    engine: ['engine', String],
    quant: ['quant', String],
    mmproj: ['mmproj', String],
    'fallback-mmproj': ['fallback_mmproj_repo', String],
    ctx: ['ctx_size', (v) => Number(v)],
    kv: ['kv_cache_type', String],
    concurrency: ['infernix_max_concurrency', (v) => Number(v)],
    'kv-capacity': ['infernix_kv_capacity', String],
    loop: ['infernix_loop_enabled', (v) => {
      if (v === true) return true;
      const s = String(v).trim().toLowerCase();
      if (s === 'true' || s === 'on' || s === 'yes' || s === '1') return true;
      if (s === 'false' || s === 'off' || s === 'no' || s === '0') return false;
      return 'ask';
    }],
    'loop-passes': ['infernix_loop_passes', (v) => Math.max(1, Math.min(8, Number(v) || 2))],
    'loop-repo': ['infernix_loop_repo', String],
    'loop-file': ['infernix_loop_file', String],
    'loop-prompt-split': ['infernix_loop_prompt_split', (v) => v === true || String(v).toLowerCase() === 'true'],
    gpu: ['accelerator', (v) => String(v).toUpperCase()],
    shape: ['shape', (v) => String(v).toUpperCase()],
    port: ['port', (v) => Number(v)],
    'hf-token': ['hf_token', String],
    tunnel: ['tunnel', String],
    'cf-token': ['cloudflared_token', String],
    'cf-url': ['cloudflared_public_url', String],
    'ngrok-token': ['ngrok_authtoken', String],
    'ngrok-domain': ['ngrok_domain', String],
    'api-key': ['api_key', String],
    'wait-min': ['wait_minutes', (v) => Number(v)],
    mtp: ['enable_mtp', (v) => v === true || String(v).toLowerCase() === 'true'],
  };

  for (const [flagKey, [cfgKey, coerce]] of Object.entries(flagMap)) {
    if (flags[flagKey] !== undefined) {
      merged[cfgKey] = coerce(flags[flagKey]);
    }
  }
  if (String(merged.accelerator || '').toUpperCase() !== 'G4') {
    throw new Error(`本项目已锁定仅使用 G4 (96GB) 实例，拒绝使用 ${merged.accelerator}`);
  }
  merged.endpoint_keys = Array.isArray(merged.endpoint_keys) ? merged.endpoint_keys : [];
  return merged;
}

export function buildChatMessages({ prompt, image }) {
  if (!image) {
    return [{ role: 'user', content: prompt }];
  }
  let imageUrl = image;
  if (!/^https?:\/\//i.test(image) && !image.startsWith('data:')) {
    const abs = path.resolve(image);
    const ext = path.extname(abs).toLowerCase().replace('.', '');
    const mimeMap = {
      png: 'image/png',
      jpg: 'image/jpeg',
      jpeg: 'image/jpeg',
      webp: 'image/webp',
      gif: 'image/gif',
    };
    const mime = mimeMap[ext] || 'image/png';
    const b64 = fs.readFileSync(abs).toString('base64');
    imageUrl = `data:${mime};base64,${b64}`;
  }
  return [
    {
      role: 'user',
      content: [
        { type: 'image_url', image_url: { url: imageUrl } },
        { type: 'text', text: prompt },
      ],
    },
  ];
}

function readJsonIfExists(filePath, fallback = {}) {
  if (!fs.existsSync(filePath)) return fallback;
  return JSON.parse(fs.readFileSync(filePath, 'utf8'));
}

function sleep(ms) {
  return new Promise((r) => setTimeout(r, ms));
}

function matchRuntimeAccelerator(rt, targetAcc) {
  const acc = String(rt?.runtimeSpec?.accelerator || rt?.accelerator || '').toUpperCase();
  return acc === String(targetAcc).toUpperCase();
}

async function acquireRuntime(cfg) {
  const ov = await colabPanel.overview(true);
  const runtimes = Array.isArray(ov?.runtimes) ? ov.runtimes : [];
  const existing = runtimes.find((rt) => matchRuntimeAccelerator(rt, cfg.accelerator));
  if (existing && existing.connectionInfo?.url) {
    console.log(`[colab] 复用已有 ${cfg.accelerator} 实例: ${existing.name}`);
    return existing;
  }

  console.log(`[colab] 正在排队申请 ${cfg.accelerator} (${cfg.shape}) 实例，间隔 ${cfg.sniper_interval}s...`);
  await colabPanel.sniperStart({
    accelerator: cfg.accelerator,
    shape: cfg.shape,
    interval: cfg.sniper_interval,
  });

  const onSigInt = async () => {
    console.log('\n[colab] 收到中断信号，停止排队...');
    try { await colabPanel.sniperStop(); } catch {}
    process.exit(130);
  };
  process.once('SIGINT', onSigInt);

  try {
    const waitMinutes = Math.max(1, Number(cfg.wait_minutes || 120));
    const deadline = Date.now() + waitMinutes * 60 * 1000;
    let lastMsg = '';
    while (Date.now() < deadline) {
      const st = await colabPanel.sniperStatus();
      const q = st?.queue || st;
      if (q?.acquired_runtime?.connectionInfo?.url && !q?.running) {
        console.log(`[colab] 成功抢到实例: ${q.acquired_runtime.name}`);
        return q.acquired_runtime;
      }
      if (q?.status_text && q.status_text !== lastMsg) {
        lastMsg = q.status_text;
        console.log(`[colab] 队列状态 (第 ${q.attempts || 0} 次): ${lastMsg}`);
      }
      if (!q?.running) {
        // Double check overview in case acquired runtime appears there
        const ov2 = await colabPanel.overview(true);
        const rt2 = (ov2?.runtimes || []).find((r) => matchRuntimeAccelerator(r, cfg.accelerator));
        if (rt2?.connectionInfo?.url) return rt2;
        throw new Error(`抢卡队列已停止: ${q?.last_error || q?.status_text || '未知原因'}`);
      }
      await sleep(5000);
    }
    throw new Error(`排队抢卡超时 (${waitMinutes} 分钟)`);
  } finally {
    process.removeListener('SIGINT', onSigInt);
  }
}

async function promptLoopChoiceIfNeeded(cfg, flags) {
  const mode = cfg.infernix_loop_enabled;
  if (mode !== 'ask') return;
  if (!input.isTTY) {
    cfg.infernix_loop_enabled = false;
    console.log('[loop] 非交互终端，默认关闭 Loop 外挂（可通过 --loop on --loop-passes 2 开启）');
    return;
  }
  const rl = readline.createInterface({ input, output });
  try {
    console.log('\n[loop] 是否开启 Loop 隐空间循环深度外挂 (sliderforthewin/Looped-Qwen4-35B-A3B v2.2)?');
    console.log('  [0] 关闭 Loop（标准模式，6M KV，最高吞吐）');
    console.log('  [2] 开启 Loop T=2（推荐：平衡深度与速度，4M KV，~540 tok/s）');
    console.log('  [3] 开启 Loop T=3（最深循环：最强编码/推理深度，3.25M KV）');
    const ans = (await rl.question('请选择 [0/2/3] (默认 2): ')).trim();
    if (ans === '0' || ans.toLowerCase() === 'n' || ans.toLowerCase() === 'no') {
      cfg.infernix_loop_enabled = false;
      if (!flags['kv-capacity']) cfg.infernix_kv_capacity = '6291456';
      console.log('[loop] 已选择：关闭 Loop（KV 容量 6M）');
    } else if (ans === '3') {
      cfg.infernix_loop_enabled = true;
      cfg.infernix_loop_passes = 3;
      if (!flags['kv-capacity']) cfg.infernix_kv_capacity = '3407872';
      console.log('[loop] 已选择：开启 Loop T=3 最深循环（KV 容量自动调整为 3.25M）');
    } else {
      cfg.infernix_loop_enabled = true;
      cfg.infernix_loop_passes = 2;
      if (!flags['kv-capacity']) cfg.infernix_kv_capacity = '4194304';
      console.log('[loop] 已选择：开启 Loop T=2（KV 容量 4M）');
    }
  } finally {
    rl.close();
  }
}

async function cmdStart(flags) {
  const exampleCfg = readJsonIfExists(EXAMPLE_CFG_PATH);
  const localCfg = readJsonIfExists(LOCAL_CFG_PATH, {});
  const cfg = mergeConfig(exampleCfg, localCfg, flags);
  await promptLoopChoiceIfNeeded(cfg, flags);

  const runtime = await acquireRuntime(cfg);
  try {
    await colabPanel.keepalive({ enabled: true, trigger: true });
  } catch {
    // non-fatal
  }

  console.log(`[start] 推送引导脚本并启动 ${cfg.model_repo} (engine=${cfg.engine}, quant=${cfg.quant}, ctx=${cfg.ctx_size})...`);
  const bootstrapSource = fs.readFileSync(BOOTSTRAP_PATH, 'utf8');
  const { result } = await executeRemoteBootstrap({
    conn: runtime.connectionInfo,
    bootstrapSource,
    configObj: cfg,
  });

  const state = {
    runtime_name: runtime.name,
    accelerator: cfg.accelerator,
    ...result,
    started_at: new Date().toISOString(),
  };
  fs.writeFileSync(STATE_PATH, JSON.stringify(state, null, 2), 'utf8');

  console.log('\n================ 部署成功 ================');
  console.log(`GPU        : ${state.gpu_info}`);
  console.log(`Engine     : ${state.engine}`);
  console.log(`Model      : ${state.model_repo} (${state.model_file})`);
  console.log(`Loop       : ${state.loop_enabled ? `开启 (${state.loop_repo} / ${state.loop_file}, T=${state.loop_passes})` : '关闭'}`);
  console.log(`Multimodal : ${state.multimodal ? `是 (${state.mmproj_file})` : '否'}`);
  console.log(`Context    : ${state.ctx_size}`);
  console.log(`API Base   : ${state.public_url}/v1`);
  console.log(`Panel URL  : ${state.public_url}/`);
  console.log(`Admin Key  : ${state.api_key} (仅用于管理面板，禁止访问 /v1/*)`);
  console.log('==========================================');
  console.log(`创建推理Key: 请登录 ${state.public_url}/ 在面板中新增 Endpoint Key`);
  console.log(`同步到本地 : node launcher.mjs sync-keys`);
  console.log(`本地测试   : node launcher.mjs chat "你好，介绍一下你自己"`);
  console.log(`释放实例   : node launcher.mjs stop`);
}

async function resolveEndpointKeyForChat(state, flags) {
  if (flags['endpoint-key']) {
    return String(flags['endpoint-key']).trim();
  }
  const localCfg = readJsonIfExists(LOCAL_CFG_PATH, {});
  const localList = Array.isArray(localCfg.endpoint_keys) ? localCfg.endpoint_keys : [];
  const localActive = localList.find((k) => k && k.enabled !== false && String(k.key || '').trim());
  if (localActive) {
    return String(localActive.key).trim();
  }
  if (state.api_key && state.public_url) {
    const res = await fetch(`${state.public_url}/api/panel/keys`, {
      headers: { Authorization: `Bearer ${state.api_key}` },
      signal: AbortSignal.timeout(10_000),
    });
    if (res.ok) {
      const data = await res.json();
      const remoteActive = (data?.keys || []).find((k) => k && k.enabled !== false && String(k.key || '').trim());
      if (remoteActive) {
        return String(remoteActive.key).trim();
      }
    }
  }
  throw new Error('未找到可用的 Endpoint Key。Panel Admin Key 禁止访问 /v1/*，请先在后台面板新增 Endpoint Key 或通过 --endpoint-key 指定。');
}

async function cmdChat(positionals, flags) {
  const prompt = positionals.join(' ').trim();
  if (!prompt) {
    throw new Error('请提供提问内容，例如: node launcher.mjs chat "你好" [--image test.png]');
  }
  if (!fs.existsSync(STATE_PATH)) {
    throw new Error('未找到 state.json，请先运行 node launcher.mjs start');
  }
  const state = JSON.parse(fs.readFileSync(STATE_PATH, 'utf8'));
  const endpointKey = await resolveEndpointKeyForChat(state, flags);
  const messages = buildChatMessages({ prompt, image: flags.image });

  const body = {
    model: state.model_alias || state.model_repo.split('/').pop(),
    messages,
    max_tokens: Number(flags['max-tokens'] || 512),
    stream: false,
  };
  if (flags.reasoning) {
    body.reasoning_effort = String(flags.reasoning);
  }

  const t0 = Date.now();
  const res = await fetch(`${state.public_url}/v1/chat/completions`, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      Authorization: `Bearer ${endpointKey}`,
    },
    body: JSON.stringify(body),
    signal: AbortSignal.timeout(180_000),
  });
  const text = await res.text();
  if (!res.ok) {
    throw new Error(`API 请求失败 HTTP ${res.status}: ${text}`);
  }
  const data = JSON.parse(text);
  const elapsed = ((Date.now() - t0) / 1000).toFixed(2);
  const choice = data?.choices?.[0]?.message || {};
  if (choice.reasoning_content) {
    console.log(`[Thinking]\n${choice.reasoning_content}\n`);
  }
  console.log(choice.content || '');
  if (data.usage) {
    console.log(`\n[usage] prompt=${data.usage.prompt_tokens}, completion=${data.usage.completion_tokens}, total=${data.usage.total_tokens}, elapsed=${elapsed}s`);
  }
}

async function cmdStatus() {
  const ov = await colabPanel.overview(true);
  const balance = ov?.ccu_info?.balance;
  const runtimes = ov?.runtimes || [];
  console.log(`CU 余额    : ${typeof balance === 'number' ? balance.toFixed(2) : '未知'}`);
  console.log(`活跃实例数 : ${runtimes.length}`);
  for (const rt of runtimes) {
    console.log(`  - ${rt.name} (${rt?.runtimeSpec?.accelerator || 'unknown'})`);
  }
  if (fs.existsSync(STATE_PATH)) {
    const state = JSON.parse(fs.readFileSync(STATE_PATH, 'utf8'));
    console.log(`当前端点   : ${state.public_url}/v1 (${state.model_repo})`);
    try {
      const r = await fetch(`${state.public_url}/api/panel/snapshot`, {
        headers: { Authorization: `Bearer ${state.api_key}` },
        signal: AbortSignal.timeout(10_000),
      });
      console.log(`隧道探活   : ${r.ok ? '在线 (200)' : `异常 (${r.status})`}`);
      if (r.ok) {
        const kr = await fetch(`${state.public_url}/api/panel/keys`, {
          headers: { Authorization: `Bearer ${state.api_key}` },
          signal: AbortSignal.timeout(10_000),
        });
        if (kr.ok) {
          const kd = await kr.json();
          const list = Array.isArray(kd?.keys) ? kd.keys : [];
          const enabledCnt = list.filter((k) => k?.enabled).length;
          console.log(`EndpointKey: ${enabledCnt} 启用 / ${list.length} 总计`);
        }
      }
    } catch (err) {
      console.log(`隧道探活   : 不可达 (${err.message})`);
    }
  } else {
    console.log('当前端点   : 无本地 state.json');
  }
}

async function cmdSyncKeys() {
  if (!fs.existsSync(STATE_PATH)) {
    throw new Error('未找到 state.json，请先运行 node launcher.mjs start');
  }
  const state = JSON.parse(fs.readFileSync(STATE_PATH, 'utf8'));
  const res = await fetch(`${state.public_url}/api/panel/keys`, {
    headers: { Authorization: `Bearer ${state.api_key}` },
    signal: AbortSignal.timeout(15_000),
  });
  const text = await res.text();
  if (!res.ok) {
    throw new Error(`拉取 Endpoint Keys 失败 HTTP ${res.status}: ${text}`);
  }
  const data = JSON.parse(text);
  const keys = Array.isArray(data?.keys) ? data.keys : [];
  const sanitized = keys.map((k) => ({
    id: k.id,
    name: k.name,
    key: k.key,
    enabled: Boolean(k.enabled),
    created_at: k.created_at,
  }));
  const localCfg = readJsonIfExists(LOCAL_CFG_PATH, {});
  localCfg.endpoint_keys = sanitized;
  fs.writeFileSync(LOCAL_CFG_PATH, JSON.stringify(localCfg, null, 2) + '\n', 'utf8');
  const enabledCnt = sanitized.filter((k) => k.enabled).length;
  console.log(`[sync-keys] 已同步 ${sanitized.length} 条 Endpoint Keys (${enabledCnt} 启用) 到 config.local.json`);
}

async function cmdStop() {
  const ov = await colabPanel.overview(true);
  const runtimes = ov?.runtimes || [];
  let deleted = 0;

  if (fs.existsSync(STATE_PATH)) {
    const state = JSON.parse(fs.readFileSync(STATE_PATH, 'utf8'));
    if (state.runtime_name && runtimes.some((r) => r.name === state.runtime_name)) {
      await colabPanel.runtimeDelete(state.runtime_name);
      console.log(`[stop] 已释放实例: ${state.runtime_name}`);
      deleted += 1;
    }
    fs.unlinkSync(STATE_PATH);
  }
  if (deleted === 0 && runtimes.length > 0) {
    for (const rt of runtimes) {
      await colabPanel.runtimeDelete(rt.name);
      console.log(`[stop] 已释放实例: ${rt.name}`);
      deleted += 1;
    }
  }
  if (deleted === 0) {
    console.log('[stop] 当前无活跃实例，已清理本地状态。');
  }
}

async function main() {
  const { command, positionals, flags } = parseCliArgs(process.argv.slice(2));
  switch (command) {
    case 'start':
      await cmdStart(flags);
      break;
    case 'chat':
      await cmdChat(positionals, flags);
      break;
    case 'status':
      await cmdStatus();
      break;
    case 'sync-keys':
      await cmdSyncKeys();
      break;
    case 'stop':
      await cmdStop();
      break;
    default:
      console.log(
        [
          '用法: node launcher.mjs <start|chat|status|sync-keys|stop> [选项]',
          '  start     [--repo <hf_repo>] [--quant Q6_K] [--ctx 1048576] [--gpu G4] [--cf-token ...] [--cf-url ...]',
          '  chat      "<prompt>" [--image <local_file_or_url>] [--endpoint-key <key>] [--max-tokens 512] [--reasoning off|low|high]',
          '  status    查看 CU 余额、活跃实例、隧道探活与 Endpoint Keys 统计',
          '  sync-keys 从远端面板同步 Endpoint Keys 到 config.local.json（持久化方案 A）',
          '  stop      释放当前 Colab 实例并清理 state.json',
        ].join('\n')
      );
  }
}

const isEntry = process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url);
if (isEntry) {
  main().catch((err) => {
    console.error(`[error] ${err.message}`);
    process.exit(1);
  });
}
