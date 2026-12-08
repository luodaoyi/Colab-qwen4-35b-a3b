import crypto from 'node:crypto';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { pathToFileURL } from 'node:url';

const PLUGIN_PROXY_PATH = path.join(
  os.homedir(),
  '.gemini',
  'config',
  'plugins',
  'agy-colab-panel',
  'sidecars',
  'colab',
  'proxy.mjs'
);

const SIDECAR_DATA_DIR = path.join(
  os.homedir(),
  '.gemini',
  'antigravity',
  'sidecar_data',
  'agy-colab-panel',
  'colab',
  'data'
);

export function resolveBridgePath() {
  const candidates = [
    process.env.AGY_COLAB_BRIDGE_PATH,
    path.join(SIDECAR_DATA_DIR, 'bridge.json'),
    path.join(os.homedir(), '.gemini', 'antigravity', 'plugin_data', 'agy-colab-panel', 'bridge.json'),
  ].filter(Boolean);

  for (const filePath of candidates) {
    try {
      if (fs.existsSync(filePath)) {
        const parsed = JSON.parse(fs.readFileSync(filePath, 'utf8'));
        if (parsed && parsed.url) {
          return { ...parsed, filePath };
        }
      }
    } catch {
      // ignore invalid bridge candidate
    }
  }
  return null;
}

export async function callSidecar(endpoint, body = {}) {
  const bridge = resolveBridgePath();
  if (!bridge) {
    throw new Error('未找到 agy-colab-panel bridge.json，请确认 Colab 算力面板插件已启用并运行。');
  }
  const url = `${String(bridge.url).replace(/\/$/, '')}${endpoint}`;
  const headers = { 'Content-Type': 'application/json' };
  if (bridge.token) {
    headers['x-sidecar-token'] = bridge.token;
  }
  const res = await fetch(url, {
    method: 'POST',
    headers,
    body: JSON.stringify(body || {}),
    signal: AbortSignal.timeout(25_000),
  });
  const text = await res.text();
  let json;
  try {
    json = text ? JSON.parse(text) : {};
  } catch {
    json = { raw: text };
  }
  if (!res.ok || json?.ok === false) {
    throw new Error(json?.error || `Sidecar HTTP ${res.status}`);
  }
  return json;
}

export function loadSidecarColabConfig() {
  const cfgPath = path.join(SIDECAR_DATA_DIR, 'config.json');
  try {
    if (fs.existsSync(cfgPath)) {
      return JSON.parse(fs.readFileSync(cfgPath, 'utf8'));
    }
  } catch {
    // ignore
  }
  return {};
}

export async function createColabTransport() {
  try {
    if (fs.existsSync(PLUGIN_PROXY_PATH)) {
      const mod = await import(pathToFileURL(PLUGIN_PROXY_PATH).href);
      const getConfig = () => loadSidecarColabConfig();
      const proxyFetch = mod.createColabProxyFetcher({ getConfig });
      const openWs = (wsUrl, opts = {}) =>
        mod.openColabWebSocket(wsUrl, { ...opts, getConfig });
      return { proxyFetch, openWs };
    }
  } catch {
    // fallback to native fetch / WebSocket
  }

  return {
    proxyFetch: (url, opts) => fetch(url, opts),
    openWs: async (wsUrl, opts = {}) => {
      const ws = new WebSocket(wsUrl, opts.headers ? { headers: opts.headers } : undefined);
      return ws;
    },
  };
}

export const colabPanel = {
  overview: (manual = true) => callSidecar('/api/ai/overview', { manual }),
  specs: () => callSidecar('/api/ai/specs', {}),
  sniperStart: ({ accelerator, shape = 'STANDARD', variant = 'DEFAULT', interval = 30 }) =>
    callSidecar('/api/ai/queue/start', { accelerator, shape, variant, interval }),
  sniperStatus: () => callSidecar('/api/ai/queue/status', {}),
  sniperStop: () => callSidecar('/api/ai/queue/stop', {}),
  keepalive: (opts = {}) => callSidecar('/api/ai/runtime/keepalive', opts),
  runtimeDelete: (name) => callSidecar('/api/ai/runtime/delete', { name }),
};

export async function ensureKernel(conn, proxyFetch) {
  if (!conn?.url || !conn?.token) {
    throw new Error('Runtime connectionInfo 缺失 url 或 token');
  }
  const base = String(conn.url).replace(/\/$/, '');
  const headers = {
    'X-Colab-Runtime-Proxy-Token': conn.token,
    'Content-Type': 'application/json',
  };

  const listRes = await proxyFetch(`${base}/api/kernels`, {
    headers,
    signal: AbortSignal.timeout(15_000),
  });
  if (!listRes.ok) {
    throw new Error(`查询 /api/kernels 失败: HTTP ${listRes.status}`);
  }
  const kernels = await listRes.json().catch(() => []);
  if (Array.isArray(kernels) && kernels.length > 0 && kernels[0]?.id) {
    return kernels[0];
  }

  const createRes = await proxyFetch(`${base}/api/kernels`, {
    method: 'POST',
    headers,
    body: JSON.stringify({ name: 'python3' }),
    signal: AbortSignal.timeout(20_000),
  });
  if (!createRes.ok) {
    throw new Error(`创建 python3 kernel 失败: HTTP ${createRes.status}`);
  }
  const created = await createRes.json();
  if (!created?.id) {
    throw new Error('创建 kernel 返回空 id');
  }
  return created;
}

export function extractLauncherResult(outputText) {
  const marker = '__COLAB_LAUNCHER_RESULT__=';
  const lines = String(outputText || '').split(/\r?\n/);
  for (let i = lines.length - 1; i >= 0; i -= 1) {
    const line = lines[i].trim();
    if (line.startsWith(marker)) {
      const payload = line.slice(marker.length);
      return JSON.parse(payload);
    }
  }
  return null;
}

export async function executeRemoteBootstrap({
  conn,
  bootstrapSource,
  configObj,
  onOutput = (chunk) => process.stdout.write(chunk),
  timeoutMs = 20 * 60 * 1000,
}) {
  const { proxyFetch, openWs } = await createColabTransport();
  const kernel = await ensureKernel(conn, proxyFetch);
  const base = String(conn.url).replace(/\/$/, '');
  const wsBase = base.replace(/^http/i, 'ws');
  const sessionId = crypto.randomUUID();
  const wsUrl = `${wsBase}/api/kernels/${encodeURIComponent(kernel.id)}/channels?session_id=${encodeURIComponent(sessionId)}`;

  const bootB64 = Buffer.from(bootstrapSource, 'utf8').toString('base64');
  const cfgB64 = Buffer.from(JSON.stringify(configObj), 'utf8').toString('base64');

  const runnerPy = [
    'import base64, os, subprocess, sys',
    `boot_b64 = ${JSON.stringify(bootB64)}`,
    `cfg_b64 = ${JSON.stringify(cfgB64)}`,
    'with open("/tmp/colab_llm_bootstrap.py", "wb") as f: f.write(base64.b64decode(boot_b64))',
    'with open("/tmp/colab_llm_cfg.json", "wb") as f: f.write(base64.b64decode(cfg_b64))',
    'os.chmod("/tmp/colab_llm_bootstrap.py", 0o700)',
    'os.chmod("/tmp/colab_llm_cfg.json", 0o600)',
    'env = os.environ.copy()',
    'env["COLAB_LLM_CFG_PATH"] = "/tmp/colab_llm_cfg.json"',
    'proc = subprocess.Popen([sys.executable, "-u", "/tmp/colab_llm_bootstrap.py"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, env=env)',
    'for line in proc.stdout:',
    '    print(line, end="", flush=True)',
    'rc = proc.wait()',
    'if rc != 0:',
    '    raise RuntimeError(f"bootstrap exited with code {rc}")',
  ].join('\n');

  const socket = await openWs(wsUrl, {
    headers: { 'X-Colab-Runtime-Proxy-Token': conn.token },
    timeoutMs: 15_000,
  });

  return await new Promise((resolve, reject) => {
    let settled = false;
    const msgId = crypto.randomUUID();
    let collected = '';
    let execReplyOk = null;
    let iopubIdle = false;
    let execError = null;

    const cleanup = () => {
      clearTimeout(timer);
      try { socket.close(); } catch {}
    };
    const finishOk = (val) => {
      if (settled) return;
      settled = true;
      cleanup();
      resolve(val);
    };
    const finishErr = (err) => {
      if (settled) return;
      settled = true;
      cleanup();
      reject(err instanceof Error ? err : new Error(String(err)));
    };

    const timer = setTimeout(() => {
      finishErr(new Error(`远端执行超时 (${Math.round(timeoutMs / 1000)}s)`));
    }, timeoutMs);

    const maybeComplete = (force = false) => {
      if (execReplyOk === null) return;
      const parsed = extractLauncherResult(collected);
      if (parsed && parsed.ok) {
        finishOk({ result: parsed, output: collected });
        return;
      }
      if (!force && !iopubIdle) return;
      if (parsed && parsed.ok === false) {
        finishErr(new Error(parsed.error || '远端引导脚本返回失败'));
        return;
      }
      if (!execReplyOk) {
        finishErr(new Error(execError || '远端 Python 执行失败'));
        return;
      }
      finishErr(new Error('远端执行结束但未输出 __COLAB_LAUNCHER_RESULT__'));
    };

    socket.addEventListener('open', () => {
      const msg = {
        header: {
          msg_id: msgId,
          session: sessionId,
          username: 'qwen4-launcher',
          date: new Date().toISOString(),
          msg_type: 'execute_request',
          version: '5.3',
        },
        parent_header: {},
        metadata: {},
        content: {
          code: runnerPy,
          silent: false,
          store_history: false,
          user_expressions: {},
          allow_stdin: false,
          stop_on_error: true,
        },
        channel: 'shell',
      };
      socket.send(JSON.stringify(msg));
    });

    socket.addEventListener('message', (event) => {
      try {
        const payload = JSON.parse(String(event.data || '{}'));
        if (payload?.parent_header?.msg_id !== msgId) return;
        const msgType = payload.msg_type;
        if (msgType === 'stream') {
          const txt = String(payload?.content?.text || '');
          collected += txt;
          onOutput(txt);
        } else if (msgType === 'error') {
          const tb = Array.isArray(payload?.content?.traceback)
            ? payload.content.traceback.join('\n')
            : `${payload?.content?.ename || 'Error'}: ${payload?.content?.evalue || ''}`;
          collected += `\n${tb}\n`;
          execError = `${payload?.content?.ename || 'Error'}: ${payload?.content?.evalue || ''}`;
        } else if (msgType === 'status' && payload?.content?.execution_state === 'idle') {
          iopubIdle = true;
          maybeComplete();
        } else if (msgType === 'execute_reply') {
          execReplyOk = payload?.content?.status === 'ok';
          maybeComplete();
        }
      } catch {
        // ignore malformed websocket frame
      }
    });

    socket.addEventListener('error', () => {
      finishErr(new Error('Jupyter Kernel WebSocket 连接错误'));
    });
    socket.addEventListener('close', () => {
      if (!settled) {
        maybeComplete(true);
        if (!settled) {
          finishErr(new Error('Jupyter Kernel WebSocket 意外断开'));
        }
      }
    });
  });
}
