#!/usr/bin/env python3
"""Universal Colab dual-engine (llama.cpp / vLLM) multimodal LLM bootstrapper."""

from __future__ import annotations

import json
import os
import re
import secrets
import shutil
import signal
import subprocess
import sys
import tarfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any


RESULT_PREFIX = "__COLAB_LAUNCHER_RESULT__="
LLAMA_ROOT = Path("/opt/llama.cpp")
INFERNIX_ROOT = Path("/opt/Infernix")
MODEL_ROOT = Path("/content/models")
SERVER_LOG = Path("/tmp/llm_server.log")
PROXY_SCRIPT = Path("/tmp/colab_llm_proxy.py")
PROXY_LOG = Path("/tmp/llm_proxy.log")
TUNNEL_LOG = Path("/tmp/llm_tunnel.log")
CLOUDFLARED_BIN = Path("/usr/local/bin/cloudflared")
NGROK_BIN = Path("/usr/local/bin/ngrok")


def log(msg: str) -> None:
    ts = time.strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def http_get_json(url: str, headers: dict[str, str] | None = None, timeout: int = 30) -> Any:
    req_headers = {"User-Agent": "colab-llm-launcher/1.0"}
    if headers:
        req_headers.update(headers)
    req = urllib.request.Request(url, headers=req_headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def download_file(url: str, dest: Path, headers: dict[str, str] | None = None) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    req_headers = {"User-Agent": "colab-llm-launcher/1.0"}
    if headers:
        req_headers.update(headers)
    req = urllib.request.Request(url, headers=req_headers)
    with urllib.request.urlopen(req, timeout=300) as resp, open(tmp, "wb") as f:
        shutil.copyfileobj(resp, f, length=1024 * 1024)
    tmp.replace(dest)


def run_cmd(cmd: list[str], env: dict[str, str] | None = None, check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, env=env, text=True, capture_output=True, check=check)


def kill_existing_processes() -> None:
    patterns = ["infernix-serve", "llama-server", "vllm serve", "colab_llm_proxy.py", "cloudflared tunnel", "ngrok http"]
    for pat in patterns:
        subprocess.run(["pkill", "-f", pat], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    deadline = time.time() + 12.0
    while time.time() < deadline:
        alive = False
        for pat in patterns:
            chk = subprocess.run(["pgrep", "-f", pat], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            if chk.returncode == 0:
                alive = True
                break
        if not alive:
            break
        time.sleep(0.5)
    else:
        for pat in patterns:
            subprocess.run(["pkill", "-9", "-f", pat], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        time.sleep(0.5)


def detect_gpu_and_cuda() -> tuple[str, str, int]:
    res = run_cmd(
        ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
        check=False,
    )
    gpu_info = res.stdout.strip().replace("\n", "; ") if res.returncode == 0 else "Unknown GPU"
    vram_mb = 0
    m_vram = re.search(r"(\d+)\s*MiB", gpu_info)
    if m_vram:
        vram_mb = int(m_vram.group(1))

    full = run_cmd(["nvidia-smi"], check=False)
    cuda_ver = "12.8"
    m = re.search(r"CUDA Version:\s*(\d+)\.(\d+)", full.stdout)
    if m:
        major, minor = int(m.group(1)), int(m.group(2))
        if (major, minor) >= (13, 5):
            cuda_ver = "13.5"
        else:
            cuda_ver = "12.8"
    return gpu_info, cuda_ver, vram_mb


def hf_tree(repo_id: str, hf_token: str) -> list[dict[str, Any]]:
    headers = {}
    if hf_token:
        headers["Authorization"] = f"Bearer {hf_token}"
    url = f"https://huggingface.co/api/models/{repo_id}/tree/main"
    data = http_get_json(url, headers=headers, timeout=30)
    if not isinstance(data, list):
        raise RuntimeError(f"Unexpected HF API response for {repo_id}")
    return data


def detect_engine(repo_id: str, configured: str, hf_token: str) -> tuple[str, list[dict[str, Any]]]:
    files = hf_tree(repo_id, hf_token)
    if configured in ("infernix", "llama.cpp", "vllm"):
        return configured, files
    paths = [str(item.get("path", "")).lower() for item in files]
    if any(p.endswith(".infernix") or p.endswith(".ninfer") for p in paths):
        return "infernix", files
    if any(p.endswith(".gguf") for p in paths):
        return "llama.cpp", files
    return "vllm", files


def ensure_pip_package(pkg: str, import_name: str | None = None) -> None:
    mod = import_name or pkg.replace("-", "_")
    probe = subprocess.run([sys.executable, "-c", f"import {mod}"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if probe.returncode == 0:
        return
    log(f"Installing Python package: {pkg}...")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", pkg], check=True)


def install_llama_cpp(cuda_ver: str) -> tuple[Path, Path]:
    releases = http_get_json("https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=10", timeout=30)
    target_rel = None
    for rel in releases:
        tag = str(rel.get("tag_name", ""))
        if re.fullmatch(r"b\d+", tag):
            target_rel = rel
            break
    if not target_rel:
        raise RuntimeError("No matching b<num> llama.cpp release found on GitHub")

    tag = target_rel["tag_name"]
    version_file = LLAMA_ROOT / ".tag"
    if version_file.exists() and version_file.read_text().strip() == f"{tag}:{cuda_ver}":
        bin_path = find_llama_server(LLAMA_ROOT)
        if bin_path:
            log(f"Using cached llama.cpp {tag} (CUDA {cuda_ver})")
            return bin_path, bin_path.parent

    if LLAMA_ROOT.exists():
        shutil.rmtree(LLAMA_ROOT, ignore_errors=True)
    LLAMA_ROOT.mkdir(parents=True, exist_ok=True)

    assets = {a["name"]: a["browser_download_url"] for a in target_rel.get("assets", [])}
    llama_name = f"llama-{tag}-bin-ubuntu-cuda-{cuda_ver}-x64.tar.gz"
    cudart_name = f"cudart-llama-{tag}-bin-ubuntu-cuda-{cuda_ver}-x64.tar.gz"

    if llama_name not in assets:
        # Fallback to cuda-12.8 if 13.5 asset missing
        alt_ver = "12.8" if cuda_ver != "12.8" else "13.5"
        alt_llama = f"llama-{tag}-bin-ubuntu-cuda-{alt_ver}-x64.tar.gz"
        alt_cudart = f"cudart-llama-{tag}-bin-ubuntu-cuda-{alt_ver}-x64.tar.gz"
        if alt_llama in assets:
            cuda_ver = alt_ver
            llama_name = alt_llama
            cudart_name = alt_cudart
        else:
            raise RuntimeError(f"Release {tag} missing {llama_name}")

    for name in [llama_name, cudart_name]:
        if name not in assets:
            log(f"Optional runtime archive {name} not present, skipping.")
            continue
        arc_path = Path("/tmp") / name
        log(f"Downloading {name}...")
        download_file(assets[name], arc_path)
        log(f"Extracting {name}...")
        with tarfile.open(arc_path, "r:gz") as tf:
            tf.extractall(LLAMA_ROOT)
        arc_path.unlink(missing_ok=True)

    bin_path = find_llama_server(LLAMA_ROOT)
    if not bin_path:
        raise RuntimeError("llama-server binary not found after extraction")
    bin_path.chmod(0o755)
    version_file.write_text(f"{tag}:{cuda_ver}")
    log(f"Installed llama.cpp {tag} (CUDA {cuda_ver}) at {bin_path}")
    return bin_path, bin_path.parent


def find_llama_server(root: Path) -> Path | None:
    for p in root.rglob("llama-server"):
        if p.is_file():
            return p
    return None


def select_gguf_files(
    files: list[dict[str, Any]],
    quant: str,
    mmproj_cfg: str,
    enable_mtp: bool,
) -> tuple[str, str | None, str | None]:
    ggufs = [
        str(item["path"])
        for item in files
        if str(item.get("path", "")).lower().endswith(".gguf")
    ]
    main_candidates = [
        p for p in ggufs
        if "mmproj" not in p.lower()
        and not Path(p).name.lower().startswith("mtp-")
        and "imatrix" not in p.lower()
    ]
    if not main_candidates:
        raise RuntimeError("No main GGUF weight file found in repository")

    q_lower = quant.strip().lower()
    exact = [p for p in main_candidates if Path(p).name.lower() == q_lower or p.lower() == q_lower]
    if exact:
        main_file = sorted(exact)[0]
    else:
        matched = [p for p in main_candidates if q_lower in p.lower()]
        if not matched:
            raise RuntimeError(f"No GGUF matching quant '{quant}'. Available: {', '.join(main_candidates[:10])}")
        # If split shards exist (e.g. -00001-of-00002.gguf), pick 00001 first
        shard_first = [p for p in matched if "-00001-of-" in p.lower()]
        main_file = sorted(shard_first)[0] if shard_first else sorted(matched)[0]

    mmproj_file: str | None = None
    if mmproj_cfg.lower() != "off":
        mm_candidates = [p for p in ggufs if "mmproj" in p.lower()]
        if mmproj_cfg.lower() == "auto":
            bf16 = [p for p in mm_candidates if "bf16" in p.lower()]
            f16 = [p for p in mm_candidates if "f16" in p.lower()]
            mmproj_file = sorted(bf16 or f16 or mm_candidates)[0] if mm_candidates else None
        else:
            mm_exact = [p for p in mm_candidates if mmproj_cfg.lower() in p.lower()]
            if not mm_exact:
                raise RuntimeError(f"Requested mmproj '{mmproj_cfg}' not found in repo")
            mmproj_file = sorted(mm_exact)[0]

    mtp_file: str | None = None
    if enable_mtp:
        mtp_candidates = [p for p in ggufs if Path(p).name.lower().startswith("mtp-")]
        if mtp_candidates:
            q_match = [p for p in mtp_candidates if q_lower in p.lower()]
            bf16_match = [p for p in mtp_candidates if "bf16" in p.lower()]
            mtp_file = sorted(q_match or bf16_match or mtp_candidates)[0]

    return main_file, mmproj_file, mtp_file


def hf_download_file(repo_id: str, filename: str, local_dir: Path, hf_token: str) -> Path:
    from huggingface_hub import hf_hub_download

    kwargs: dict[str, Any] = {
        "repo_id": repo_id,
        "filename": filename,
        "local_dir": str(local_dir),
    }
    if hf_token:
        kwargs["token"] = hf_token
    log(f"Downloading {repo_id}/{filename}...")
    path = hf_hub_download(**kwargs)
    return Path(path)


def download_gguf_and_shards(
    repo_id: str,
    main_file: str,
    files: list[dict[str, Any]],
    local_dir: Path,
    hf_token: str,
) -> Path:
    m = re.match(r"^(.*)-00001-of-(\d+)\.gguf$", main_file, re.IGNORECASE)
    if not m:
        return hf_download_file(repo_id, main_file, local_dir, hf_token)

    prefix = m.group(1)
    shards = sorted(
        str(item["path"])
        for item in files
        if str(item.get("path", "")).startswith(prefix + "-") and "-of-" in str(item.get("path", ""))
    )
    first_path: Path | None = None
    for shard in shards:
        p = hf_download_file(repo_id, shard, local_dir, hf_token)
        if first_path is None:
            first_path = p
    assert first_path is not None
    return first_path


def probe_llama_flags(llama_bin: Path, lib_dir: Path) -> str:
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = f"{lib_dir}:{env.get('LD_LIBRARY_PATH', '')}"
    res = run_cmd([str(llama_bin), "--help"], env=env, check=False)
    return (res.stdout or "") + "\n" + (res.stderr or "")


def start_llama_server(cfg: dict[str, Any], files: list[dict[str, Any]], cuda_ver: str, vram_mb: int, backend_port: int) -> tuple[subprocess.Popen[str], dict[str, Any]]:
    ensure_pip_package("huggingface_hub")
    llama_bin, lib_dir = install_llama_cpp(cuda_ver)

    repo_id = cfg["model_repo"]
    hf_token = cfg.get("hf_token", "")
    quant = cfg.get("quant", "Q6_K")
    mmproj_cfg = cfg.get("mmproj", "auto")
    fallback_mmproj_repo = cfg.get("fallback_mmproj_repo", "").strip()
    enable_mtp = bool(cfg.get("enable_mtp", False))

    main_file, mmproj_file, mtp_file = select_gguf_files(files, quant, mmproj_cfg, enable_mtp)
    repo_dir = MODEL_ROOT / repo_id.replace("/", "__")
    repo_dir.mkdir(parents=True, exist_ok=True)

    main_path = download_gguf_and_shards(repo_id, main_file, files, repo_dir, hf_token)

    mmproj_path: Path | None = None
    if mmproj_file:
        mmproj_path = hf_download_file(repo_id, mmproj_file, repo_dir, hf_token)
    elif mmproj_cfg.lower() == "auto" and fallback_mmproj_repo:
        fb_files = hf_tree(fallback_mmproj_repo, hf_token)
        fb_mm = [
            str(item["path"])
            for item in fb_files
            if "mmproj" in str(item.get("path", "")).lower() and str(item.get("path", "")).lower().endswith(".gguf")
        ]
        if fb_mm:
            chosen = sorted([p for p in fb_mm if "bf16" in p.lower()] or fb_mm)[0]
            mmproj_file = f"{fallback_mmproj_repo}/{chosen}"
            mmproj_path = hf_download_file(fallback_mmproj_repo, chosen, repo_dir, hf_token)

    mtp_path: Path | None = None
    if mtp_file:
        mtp_path = hf_download_file(repo_id, mtp_file, repo_dir, hf_token)

    help_text = probe_llama_flags(llama_bin, lib_dir)
    ctx_size = int(cfg.get("ctx_size", 1048576))
    kv_type = str(cfg.get("kv_cache_type", "q8_0") or "q8_0")
    parallel = max(1, int(cfg.get("parallel", 1)))
    api_key = cfg["api_key"]
    alias = repo_id.split("/")[-1]

    cmd = [
        str(llama_bin),
        "--model", str(main_path),
        "--host", "127.0.0.1",
        "--port", str(backend_port),
        "--ctx-size", str(ctx_size),
        "--parallel", str(parallel),
        "--n-gpu-layers", "99",
        "--cache-type-k", kv_type,
        "--cache-type-v", kv_type,
        "--alias", alias,
        "--api-key", api_key,
    ]
    if "--flash-attn" in help_text:
        cmd.extend(["--flash-attn", "on"])
    elif "-fa" in help_text:
        cmd.extend(["-fa", "on"])
    if "--jinja" in help_text:
        cmd.append("--jinja")
    if "--fit" in help_text:
        cmd.extend(["--fit", "off" if vram_mb >= 45000 else "on"])
    if mmproj_path:
        cmd.extend(["--mmproj", str(mmproj_path)])
    if mtp_path and "--spec-type" in help_text:
        cmd.extend(["--spec-type", "draft-mtp", "--spec-draft-n-max", "3", "--model-draft", str(mtp_path)])

    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = f"{lib_dir}:{env.get('LD_LIBRARY_PATH', '')}"

    log(f"Starting llama-server (ctx={ctx_size}, kv={kv_type}, multimodal={bool(mmproj_path)})...")
    log_f = open(SERVER_LOG, "w", encoding="utf-8")
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.DEVNULL,
        stdout=log_f,
        stderr=subprocess.STDOUT,
        env=env,
        text=True,
        start_new_session=True,
    )
    return proc, {
        "engine": "llama.cpp",
        "model_file": main_file,
        "mmproj_file": mmproj_file or "",
        "multimodal": bool(mmproj_path),
        "ctx_size": ctx_size,
    }


def find_infernix_serve(root: Path) -> Path | None:
    build_dir = root / "build"
    if not build_dir.exists():
        return None
    for p in build_dir.rglob("infernix-serve"):
        if p.is_file():
            return p
    return None


def find_cuda_13_4_plus() -> tuple[Path, Path] | None:
    candidates: list[Path] = []
    for p in sorted(Path("/usr/local").glob("cuda-13.*/bin/nvcc"), reverse=True):
        if p.is_file():
            candidates.append(p)
    default_nvcc = Path("/usr/local/cuda/bin/nvcc")
    if default_nvcc.is_file():
        candidates.append(default_nvcc)
    which_nvcc = shutil.which("nvcc")
    if which_nvcc:
        candidates.append(Path(which_nvcc))

    for nvcc in candidates:
        res = run_cmd([str(nvcc), "--version"], check=False)
        m = re.search(r"release\s+(\d+)\.(\d+)", res.stdout or "")
        if m:
            maj, min_v = int(m.group(1)), int(m.group(2))
            if (maj, min_v) >= (13, 4):
                return nvcc, nvcc.parent.parent
    return None


def ensure_cuda_13_4_plus() -> tuple[Path, Path]:
    found = find_cuda_13_4_plus()
    if found:
        log(f"Found CUDA >= 13.4 at {found[1]}")
        return found

    log("CUDA < 13.4 detected; installing CUDA 13.4+ Toolkit from NVIDIA Ubuntu 24.04 repo...")
    keyring_deb = Path("/tmp/cuda-keyring.deb")
    download_file(
        "https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/cuda-keyring_1.1-1_all.deb",
        keyring_deb,
    )
    subprocess.run(["dpkg", "-i", str(keyring_deb)], check=True)
    keyring_deb.unlink(missing_ok=True)
    subprocess.run(["apt-get", "update", "-qq"], check=True)

    search_res = run_cmd(["apt-cache", "search", "^cuda-toolkit-13-"], check=False)
    pkgs = []
    for line in (search_res.stdout or "").splitlines():
        m = re.match(r"^(cuda-toolkit-13-(\d+))\b", line.strip())
        if m and int(m.group(2)) >= 4:
            pkgs.append((int(m.group(2)), m.group(1)))
    if not pkgs:
        raise RuntimeError("No cuda-toolkit-13-4+ package found in apt repository")
    pkgs.sort(reverse=True)
    target_pkg = pkgs[0][1]
    log(f"Installing {target_pkg} (non-interactive)...")
    subprocess.run(
        ["bash", "-lc", f"DEBIAN_FRONTEND=noninteractive apt-get install -y -qq {target_pkg}"],
        check=True,
    )

    found = find_cuda_13_4_plus()
    if not found:
        raise RuntimeError(f"Installed {target_pkg}, but nvcc >= 13.4 not found")
    log(f"Installed CUDA >= 13.4 at {found[1]}")
    return found


def build_infernix(repo_url: str) -> tuple[Path, Path]:
    cuda_nvcc, cuda_root = ensure_cuda_13_4_plus()
    existing = find_infernix_serve(INFERNIX_ROOT)
    if existing:
        log(f"Using cached infernix-serve at {existing}")
        return existing, cuda_root

    log("Installing Infernix build dependencies (cmake, ninja, liburing, ffmpeg, jpeg, curl)...")
    subprocess.run(
        [
            "bash",
            "-lc",
            "apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq "
            "ninja-build cmake git pkg-config liburing-dev "
            "libavformat-dev libavcodec-dev libavutil-dev libswscale-dev "
            "libjpeg-dev libcurl4-openssl-dev",
        ],
        check=True,
    )

    if INFERNIX_ROOT.exists():
        shutil.rmtree(INFERNIX_ROOT, ignore_errors=True)
    log(f"Cloning {repo_url} (main)...")
    subprocess.run(["git", "clone", "--depth", "1", repo_url, str(INFERNIX_ROOT)], check=True)

    env = os.environ.copy()
    env["PATH"] = f"{cuda_root / 'bin'}:{env.get('PATH', '')}"
    env["LD_LIBRARY_PATH"] = f"{cuda_root / 'lib64'}:{env.get('LD_LIBRARY_PATH', '')}"

    nvcc_res = run_cmd([str(cuda_nvcc), "--version"], env=env, check=False)
    log(f"CUDA compiler: {nvcc_res.stdout.strip().splitlines()[-1] if nvcc_res.stdout.strip() else str(cuda_nvcc)}")

    log("Configuring Infernix CMake release preset (sm_120a)...")
    subprocess.run(
        [
            "cmake",
            "--preset", "release",
            f"-DCMAKE_CUDA_COMPILER={cuda_nvcc}",
            f"-DCUDAToolkit_ROOT={cuda_root}",
            "-DCMAKE_CUDA_ARCHITECTURES=120a",
            "-S", str(INFERNIX_ROOT),
        ],
        env=env,
        check=True,
    )
    log("Building infernix-serve (Release)...")
    subprocess.run(
        ["cmake", "--build", "--preset", "release", "--target", "infernix-serve", "-j"],
        cwd=str(INFERNIX_ROOT),
        env=env,
        check=True,
    )

    bin_path = find_infernix_serve(INFERNIX_ROOT)
    if not bin_path:
        raise RuntimeError("infernix-serve binary not found after CMake build")
    bin_path.chmod(0o755)
    log(f"Built infernix-serve at {bin_path}")
    return bin_path, cuda_root


def start_infernix_server(cfg: dict[str, Any], files: list[dict[str, Any]], backend_port: int) -> tuple[subprocess.Popen[str], dict[str, Any]]:
    ensure_pip_package("huggingface_hub")
    repo_url = str(cfg.get("infernix_repo") or "https://github.com/Wallawalla47/Infernix.git")
    infernix_bin, cuda_root = build_infernix(repo_url)

    repo_id = cfg["model_repo"]
    hf_token = cfg.get("hf_token", "")
    all_paths = [str(item.get("path", "")) for item in files]
    model_files = sorted(p for p in all_paths if p.lower().endswith((".infernix", ".ninfer")))
    if not model_files:
        raise RuntimeError(f"No .infernix or .ninfer weight file found in {repo_id}")
    model_file = model_files[0]
    ngram_files = sorted(p for p in all_paths if p.lower().endswith(".ngram"))
    ngram_file = ngram_files[0] if ngram_files else ""

    repo_dir = MODEL_ROOT / repo_id.replace("/", "__")
    repo_dir.mkdir(parents=True, exist_ok=True)
    model_path = hf_download_file(repo_id, model_file, repo_dir, hf_token)
    ngram_path = hf_download_file(repo_id, ngram_file, repo_dir, hf_token) if ngram_file else None

    help_res = run_cmd([str(infernix_bin), "--help"], check=False)
    help_text = (help_res.stdout or "") + "\n" + (help_res.stderr or "")

    max_ctx = str(cfg.get("infernix_max_context", "auto"))
    max_conc = max(1, min(8, int(cfg.get("infernix_max_concurrency", 8))))
    kv_dtype = str(cfg.get("infernix_kv_dtype", "int8"))
    spec_mode = str(cfg.get("infernix_spec", "dflash2"))
    ngram_residency = str(cfg.get("infernix_ngram_residency", "ram"))
    use_vision = bool(cfg.get("infernix_vision", True))

    cmd = [str(infernix_bin), str(model_path)]
    if "--host" in help_text and "--port" in help_text:
        cmd.extend(["--host", "127.0.0.1", "--port", str(backend_port)])
    elif "--listen" in help_text:
        cmd.extend(["--listen", f"127.0.0.1:{backend_port}"])
    else:
        cmd.extend(["--port", str(backend_port)])

    if ngram_path and "--ngram-volume" in help_text:
        cmd.extend(["--ngram-volume", str(ngram_path)])
    if "--ngram-residency" in help_text:
        cmd.extend(["--ngram-residency", ngram_residency])
    if "--max-context" in help_text:
        cmd.extend(["--max-context", max_ctx])
    if "--max-concurrency" in help_text:
        cmd.extend(["--max-concurrency", str(max_conc)])
    if "--kv-dtype" in help_text:
        cmd.extend(["--kv-dtype", kv_dtype])
    if "--spec" in help_text and spec_mode:
        cmd.extend(["--spec", spec_mode])
    if "--draft-tokens" in help_text and spec_mode and spec_mode != "off":
        cmd.extend(["--draft-tokens", "auto"])
    if "--lm-head-draft" in help_text and spec_mode and spec_mode != "off":
        cmd.append("--lm-head-draft")
    if use_vision and "--vision" in help_text:
        cmd.append("--vision")

    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = f"{cuda_root / 'lib64'}:{env.get('LD_LIBRARY_PATH', '')}"

    log(f"Starting infernix-serve (kv={kv_dtype}, spec={spec_mode}, ctx={max_ctx}, conc={max_conc}, vision={use_vision})...")
    log_f = open(SERVER_LOG, "w", encoding="utf-8")
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.DEVNULL,
        stdout=log_f,
        stderr=subprocess.STDOUT,
        env=env,
        text=True,
        start_new_session=True,
    )
    return proc, {
        "engine": "infernix",
        "model_file": model_file,
        "mmproj_file": ngram_file or "bundled-vision",
        "multimodal": use_vision,
        "ctx_size": max_ctx,
    }


def start_vllm_server(cfg: dict[str, Any], backend_port: int) -> tuple[subprocess.Popen[str], dict[str, Any]]:
    ensure_pip_package("vllm")
    ctx_size = int(cfg.get("ctx_size", 1048576))
    repo_id = cfg["model_repo"]
    api_key = cfg["api_key"]

    cmd = [
        sys.executable, "-m", "vllm.entrypoints.openai.api_server",
        "--model", repo_id,
        "--host", "127.0.0.1",
        "--port", str(backend_port),
        "--max-model-len", str(ctx_size),
        "--api-key", api_key,
        "--trust-remote-code",
    ]
    env = os.environ.copy()
    if cfg.get("hf_token"):
        env["HF_TOKEN"] = cfg["hf_token"]

    log(f"Starting vLLM server for {repo_id} (max_model_len={ctx_size})...")
    log_f = open(SERVER_LOG, "w", encoding="utf-8")
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.DEVNULL,
        stdout=log_f,
        stderr=subprocess.STDOUT,
        env=env,
        text=True,
        start_new_session=True,
    )
    return proc, {
        "engine": "vllm",
        "model_file": repo_id,
        "mmproj_file": "",
        "multimodal": True,
        "ctx_size": ctx_size,
    }


def wait_for_server_ready(proc: subprocess.Popen[str], port: int, api_key: str, timeout_sec: int = 900) -> None:
    deadline = time.time() + timeout_sec
    last_pos = 0
    while time.time() < deadline:
        if SERVER_LOG.exists():
            with open(SERVER_LOG, "r", encoding="utf-8", errors="replace") as f:
                f.seek(last_pos)
                chunk = f.read()
                last_pos = f.tell()
                if chunk:
                    for line in chunk.splitlines():
                        if any(k in line for k in ("load_tensors", "context", "KV", "listening", "error", "CUDA", "mmproj", "clip")):
                            print(f"  [server] {line}", flush=True)

        if proc.poll() is not None:
            tail = ""
            if SERVER_LOG.exists():
                lines = SERVER_LOG.read_text(encoding="utf-8", errors="replace").splitlines()
                tail = "\n".join(lines[-80:])
            raise RuntimeError(f"Inference server exited early (code={proc.returncode}):\n{tail}")

        for path in ("/health", "/v1/models"):
            try:
                req = urllib.request.Request(
                    f"http://127.0.0.1:{port}{path}",
                    headers={"Authorization": f"Bearer {api_key}"},
                )
                with urllib.request.urlopen(req, timeout=3) as resp:
                    if resp.status == 200:
                        log("Inference server is ready.")
                        return
            except Exception:
                pass
        time.sleep(2)

    raise TimeoutError(f"Inference server did not become ready within {timeout_sec}s")


def start_tunnel(cfg: dict[str, Any]) -> str:
    tunnel = str(cfg.get("tunnel", "cloudflare")).lower()
    port = int(cfg.get("port", 8000))
    if tunnel == "none":
        return f"http://127.0.0.1:{port}"

    if tunnel == "cloudflare":
        if not CLOUDFLARED_BIN.exists():
            log("Downloading cloudflared...")
            download_file(
                "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64",
                CLOUDFLARED_BIN,
            )
            CLOUDFLARED_BIN.chmod(0o755)

        cf_token = str(cfg.get("cloudflared_token", "")).strip()
        cf_public = str(cfg.get("cloudflared_public_url", "")).strip().rstrip("/")
        log_f = open(TUNNEL_LOG, "w", encoding="utf-8")

        if cf_token:
            log("Starting named Cloudflare tunnel...")
            proc = subprocess.Popen(
                [str(CLOUDFLARED_BIN), "tunnel", "--no-autoupdate", "run", "--token", cf_token],
                stdin=subprocess.DEVNULL,
                stdout=log_f,
                stderr=subprocess.STDOUT,
                text=True,
                start_new_session=True,
            )
            time.sleep(4)
            if proc.poll() is not None:
                tail = "\n".join(TUNNEL_LOG.read_text(errors="replace").splitlines()[-40:])
                raise RuntimeError(f"cloudflared exited early:\n{tail}")
            if not cf_public:
                raise RuntimeError("cloudflared_token was provided, but cloudflared_public_url is empty")
            return cf_public

        log("Starting quick Cloudflare tunnel (trycloudflare.com)...")
        proc = subprocess.Popen(
            [str(CLOUDFLARED_BIN), "tunnel", "--no-autoupdate", "--url", f"http://127.0.0.1:{port}"],
            stdin=subprocess.DEVNULL,
            stdout=log_f,
            stderr=subprocess.STDOUT,
            text=True,
            start_new_session=True,
        )
        deadline = time.time() + 45
        while time.time() < deadline:
            if proc.poll() is not None:
                tail = "\n".join(TUNNEL_LOG.read_text(errors="replace").splitlines()[-40:])
                raise RuntimeError(f"cloudflared exited early:\n{tail}")
            if TUNNEL_LOG.exists():
                txt = TUNNEL_LOG.read_text(encoding="utf-8", errors="replace")
                m = re.search(r"https://[a-z0-9-]+\.trycloudflare\.com", txt)
                if m:
                    return m.group(0)
            time.sleep(1)
        raise TimeoutError("Timed out waiting for trycloudflare.com URL")

    if tunnel == "ngrok":
        if not NGROK_BIN.exists():
            log("Downloading ngrok...")
            arc = Path("/tmp/ngrok.tgz")
            download_file("https://bin.equinox.io/c/bNyj1mQVY4c/ngrok-v3-stable-linux-amd64.tgz", arc)
            with tarfile.open(arc, "r:gz") as tf:
                tf.extractall(NGROK_BIN.parent)
            arc.unlink(missing_ok=True)
            NGROK_BIN.chmod(0o755)
        token = str(cfg.get("ngrok_authtoken", "")).strip()
        if not token:
            raise RuntimeError("ngrok_authtoken is required when tunnel=ngrok")
        subprocess.run([str(NGROK_BIN), "config", "add-authtoken", token], check=True, stdout=subprocess.DEVNULL)
        cmd = [str(NGROK_BIN), "http", str(port)]
        domain = str(cfg.get("ngrok_domain", "")).strip()
        if domain:
            cmd.extend(["--domain", domain])
        log_f = open(TUNNEL_LOG, "w", encoding="utf-8")
        subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT, text=True)
        deadline = time.time() + 30
        while time.time() < deadline:
            try:
                data = http_get_json("http://127.0.0.1:4040/api/tunnels", timeout=3)
                for t in data.get("tunnels", []):
                    pub = str(t.get("public_url", ""))
                    if pub.startswith("https://"):
                        return pub.rstrip("/")
            except Exception:
                pass
            time.sleep(1)
        raise TimeoutError("Timed out waiting for ngrok public URL")

    raise ValueError(f"Unsupported tunnel mode: {tunnel}")


def load_config() -> dict[str, Any]:
    cfg_path = os.environ.get("COLAB_LLM_CFG_PATH") or (sys.argv[1] if len(sys.argv) > 1 else "")
    if not cfg_path:
        raise RuntimeError("Missing config file path (COLAB_LLM_CFG_PATH or argv[1])")
    p = Path(cfg_path)
    cfg = json.loads(p.read_text(encoding="utf-8"))
    if not str(cfg.get("api_key", "")).strip():
        cfg["api_key"] = "sk-colab-" + secrets.token_urlsafe(18)
    return cfg


PROXY_SOURCE = r'''#!/usr/bin/env python3
"""Lightweight streaming proxy with auth, /metrics block, and reasoning effort normalization."""

import hashlib
import hmac
import http.client
import json
import os
import re
import subprocess
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

LISTEN_PORT = int(sys.argv[1])
BACKEND_PORT = int(sys.argv[2])
API_KEY = os.environ.get("COLAB_PROXY_API_KEY", "")
BACKEND_ENGINE = os.environ.get("COLAB_PROXY_ENGINE", "llama.cpp")
MODEL_ALIAS = os.environ.get("COLAB_PROXY_MODEL_ALIAS", "").strip()
BACKEND_MODEL = os.environ.get("COLAB_PROXY_BACKEND_MODEL", "").strip()
SERVER_LOG_PATH = Path("/tmp/llm_server.log")
SESSION_COOKIE_NAME = "colab_panel_auth"
SESSION_TOKEN = (
    hmac.new(API_KEY.encode("utf-8"), b"colab-panel-session", hashlib.sha256).hexdigest()
    if API_KEY
    else ""
)

INFERNIX_EFFORT_MAP = {
    "": "low",
    "off": "low",
    "none": "low",
    "disabled": "low",
    "minimal": "low",
    "min": "low",
    "low": "low",
    "medium": "medium",
    "med": "medium",
    "default": "medium",
    "auto": "medium",
    "high": "high",
    "xhigh": "xhigh",
    "max": "xhigh",
    "maximum": "xhigh",
    "ultra": "xhigh",
    "extreme": "xhigh",
}

LLAMA_EFFORT_MAP = {
    "": "low",
    "off": "low",
    "none": "low",
    "disabled": "low",
    "minimal": "low",
    "min": "low",
    "low": "low",
    "medium": "high",
    "med": "high",
    "default": "high",
    "auto": "high",
    "high": "high",
    "xhigh": "xhigh",
    "max": "xhigh",
    "maximum": "xhigh",
    "ultra": "xhigh",
    "extreme": "xhigh",
}

EFFORT_MAP = INFERNIX_EFFORT_MAP if BACKEND_ENGINE == "infernix" else LLAMA_EFFORT_MAP

TARGET_PATHS = ("/v1/chat/completions", "/v1/responses", "/v1/messages", "/v1/completions")
HOP_HEADERS = {
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailers",
    "transfer-encoding",
    "upgrade",
    "host",
}


def map_effort(val):
    if not isinstance(val, str):
        return "low"
    return EFFORT_MAP.get(val.strip().lower(), "low")


def normalize_payload(raw_bytes, path_only=""):
    try:
        data = json.loads(raw_bytes.decode("utf-8"))
    except Exception:
        return raw_bytes
    if not isinstance(data, dict):
        return raw_bytes

    changed = False
    raw_effort = None
    if isinstance(data.get("reasoning"), dict) and "effort" in data["reasoning"]:
        raw_effort = data["reasoning"]["effort"]
    elif "reasoning_effort" in data:
        raw_effort = data["reasoning_effort"]
    elif isinstance(data.get("output_config"), dict) and "effort" in data["output_config"]:
        raw_effort = data["output_config"]["effort"]

    target_effort = map_effort(raw_effort)

    if path_only == "/v1/chat/completions":
        if data.get("reasoning_effort") != target_effort:
            data["reasoning_effort"] = target_effort
            changed = True
    elif path_only == "/v1/responses":
        r_obj = data.get("reasoning") if isinstance(data.get("reasoning"), dict) else {}
        if r_obj.get("effort") != target_effort or not isinstance(data.get("reasoning"), dict):
            r_obj = dict(r_obj)
            r_obj["effort"] = target_effort
            data["reasoning"] = r_obj
            changed = True
        if "reasoning_effort" in data:
            data.pop("reasoning_effort", None)
            changed = True
    elif path_only == "/v1/messages":
        oc_obj = data.get("output_config") if isinstance(data.get("output_config"), dict) else {}
        if oc_obj.get("effort") != target_effort or not isinstance(data.get("output_config"), dict):
            oc_obj = dict(oc_obj)
            oc_obj["effort"] = target_effort
            data["output_config"] = oc_obj
            changed = True
        if isinstance(data.get("thinking"), dict) and data["thinking"].get("type") == "disabled":
            data["thinking"] = {"type": "enabled", "budget_tokens": 1024}
            changed = True

    if BACKEND_MODEL and MODEL_ALIAS:
        req_model = data.get("model")
        if not req_model or req_model == MODEL_ALIAS:
            data["model"] = BACKEND_MODEL
            changed = True

    if not changed:
        return raw_bytes
    return json.dumps(data, ensure_ascii=False).encode("utf-8")


def rewrite_response_json(path_only, raw_bytes):
    if not MODEL_ALIAS or not raw_bytes:
        return raw_bytes
    try:
        data = json.loads(raw_bytes.decode("utf-8"))
    except Exception:
        return raw_bytes
    if not isinstance(data, dict):
        return raw_bytes

    changed = False
    if path_only == "/v1/models":
        for list_key in ("data", "models"):
            if isinstance(data.get(list_key), list):
                for item in data[list_key]:
                    if isinstance(item, dict):
                        if "id" in item and item["id"] != MODEL_ALIAS:
                            item["id"] = MODEL_ALIAS
                            changed = True
                        if "name" in item and item["name"] != MODEL_ALIAS:
                            item["name"] = MODEL_ALIAS
                            changed = True
    elif path_only.startswith("/v1/") and isinstance(data.get("model"), str) and data["model"] != MODEL_ALIAS:
        data["model"] = MODEL_ALIAS
        changed = True

    if not changed:
        return raw_bytes
    return json.dumps(data, ensure_ascii=False).encode("utf-8")


def read_gpu_info():
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,utilization.gpu,utilization.memory,memory.used,memory.total,power.draw,clocks.sm,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=3,
        ).strip().splitlines()
        if out:
            parts = [x.strip() for x in out[0].split(",")]
            if len(parts) >= 8:
                return {
                    "name": parts[0],
                    "util_gpu": float(parts[1]),
                    "util_mem": float(parts[2]),
                    "mem_used_mib": float(parts[3]),
                    "mem_total_mib": float(parts[4]),
                    "power_w": float(parts[5]),
                    "clock_mhz": float(parts[6]),
                    "temp_c": float(parts[7]),
                }
    except Exception:
        pass
    return None


def read_ram_info():
    try:
        info = {}
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            k, _, rest = line.partition(":")
            val = rest.strip().split(" ")[0]
            if val.isdigit():
                info[k] = int(val) * 1024
        total = info.get("MemTotal", 0)
        avail = info.get("MemAvailable", 0)
        used = max(0, total - avail)
        gb = 1024 ** 3
        return {
            "total_gib": round(total / gb, 1),
            "used_gib": round(used / gb, 1),
            "avail_gib": round(avail / gb, 1),
        }
    except Exception:
        return None


def collect_snapshot():
    lines = []
    if SERVER_LOG_PATH.exists():
        try:
            raw_lines = SERVER_LOG_PATH.read_text(encoding="utf-8", errors="replace").splitlines()
            lines = raw_lines[-800:]
        except Exception:
            lines = []

    engine_meta = {
        "engine": BACKEND_ENGINE,
        "model_alias": MODEL_ALIAS or BACKEND_MODEL,
        "backend_model": BACKEND_MODEL,
        "ctx_capacity": "",
        "vram_detail": "",
        "prefix_cache": "",
    }
    started = {}
    recent_requests = []
    throughput_series = []

    for line in lines:
        if "INFO  engine | VRAM:" in line:
            engine_meta["vram_detail"] = line.split("VRAM:", 1)[1].strip()
        elif "INFO  capacity |" in line:
            engine_meta["ctx_capacity"] = line.split("capacity |", 1)[1].strip()
        elif "INFO  prefix cache |" in line:
            engine_meta["prefix_cache"] = line.split("prefix cache |", 1)[1].strip()

        m_start = re.match(r"^\d{4}-\d{2}-\d{2}\s+(\d{2}:\d{2}:\d{2})\.\d+\s+INFO\s+req#(\d+)\s+started\s+\|\s+(.*)$", line)
        if m_start:
            started[m_start.group(2)] = {"id": int(m_start.group(2)), "time": m_start.group(1), "info": m_start.group(3)}
            continue

        m_done = re.match(r"^\d{4}-\d{2}-\d{2}\s+(\d{2}:\d{2}:\d{2})\.\d+\s+INFO\s+req#(\d+)\s+done\s+\|\s+(.*)$", line)
        if m_done:
            rid = m_done.group(2)
            started.pop(rid, None)
            rest = m_done.group(3)
            parts = [p.strip() for p in rest.split("|")]
            item = {
                "id": int(rid),
                "time": m_done.group(1),
                "protocol": parts[0] if len(parts) > 0 else "",
                "finish": parts[1] if len(parts) > 1 else "",
                "raw": rest,
            }
            for p in parts[2:]:
                if p.startswith("prompt "):
                    item["prompt"] = p[7:]
                elif p.startswith("output "):
                    item["output"] = p[7:]
                elif p.startswith("cache "):
                    item["cache"] = p[6:]
                elif p.startswith("TTFT "):
                    item["ttft"] = p[5:]
                elif p.startswith("total "):
                    item["total"] = p[6:]
                elif p.startswith("prefill "):
                    item["prefill"] = p[8:]
                elif p.startswith("decode "):
                    item["decode"] = p[7:]
                elif p.startswith("dflash2 accepted "):
                    item["dflash2"] = p[17:]
                elif p.startswith("thinking "):
                    item["thinking"] = p[9:]
            recent_requests.append(item)
            continue

        m_tp = re.match(r"^\d{4}-\d{2}-\d{2}\s+(\d{2}:\d{2}:\d{2})\.\d+\s+INFO\s+throughput\s+\|\s+(.*)$", line)
        if m_tp:
            rest = m_tp.group(2)
            m_dec = re.search(r"decode\s+([\d.]+)\s+tok/s", rest)
            m_pre = re.search(r"prefill\s+([\d.]+)\s+tok/s", rest)
            m_run = re.search(r"running\s+(\d+)", rest)
            throughput_series.append({
                "time": m_tp.group(1),
                "decode_tps": float(m_dec.group(1)) if m_dec else 0.0,
                "prefill_tps": float(m_pre.group(1)) if m_pre else 0.0,
                "running": int(m_run.group(1)) if m_run else 0,
            })

    return {
        "ok": True,
        "gpu": read_gpu_info(),
        "ram": read_ram_info(),
        "engine": engine_meta,
        "active_requests": list(started.values()),
        "recent_requests": list(reversed(recent_requests[-30:])),
        "throughput_series": throughput_series[-30:],
        "logs": lines[-60:],
    }


PANEL_HTML = """<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Qwen4 G4 实时推理监控台</title>
<style>
  :root { --bg:#0b0f17; --card:#131a26; --bd:#232f44; --tx:#e6edf7; --mut:#8b9bb4; --acc:#38bdf8; --ok:#34d399; --warn:#fbbf24; --err:#f87171; }
  * { box-sizing:border-box; }
  body { margin:0; font-family:ui-sans-serif,system-ui,-apple-system,Segoe UI,Roboto,sans-serif; background:var(--bg); color:var(--tx); }
  .wrap { max-width:1280px; margin:0 auto; padding:20px; }
  .top { display:flex; justify-content:space-between; align-items:center; gap:12px; flex-wrap:wrap; margin-bottom:18px; }
  .title { font-size:20px; font-weight:700; display:flex; align-items:center; gap:10px; }
  .badge { font-size:12px; padding:3px 9px; border-radius:999px; background:#102a43; color:var(--acc); border:1px solid #1e4976; }
  .btn { background:#1e293b; color:var(--tx); border:1px solid var(--bd); padding:7px 14px; border-radius:8px; cursor:pointer; font-size:13px; }
  .btn:hover { border-color:var(--acc); }
  .btn-pri { background:#0284c7; border-color:#0284c7; color:#fff; }
  .grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(250px,1fr)); gap:14px; margin-bottom:16px; }
  .card { background:var(--card); border:1px solid var(--bd); border-radius:12px; padding:16px; }
  .lbl { color:var(--mut); font-size:12px; margin-bottom:6px; }
  .val { font-size:24px; font-weight:700; letter-spacing:-0.3px; }
  .sub { color:var(--mut); font-size:12px; margin-top:6px; line-height:1.5; }
  .bar { height:6px; background:#1e293b; border-radius:4px; overflow:hidden; margin-top:8px; }
  .bar > div { height:100%; background:linear-gradient(90deg,var(--acc),var(--ok)); transition:width .3s; }
  table { width:100%; border-collapse:collapse; font-size:12px; }
  th, td { text-align:left; padding:8px 10px; border-bottom:1px solid var(--bd); white-space:nowrap; }
  th { color:var(--mut); font-weight:600; }
  .scroll { overflow-x:auto; }
  pre { margin:0; font-family:ui-monospace,SFMono-Regular,Consolas,monospace; font-size:11.5px; line-height:1.5; max-height:260px; overflow:auto; color:#cbd5e1; white-space:pre-wrap; word-break:break-all; }
  .login-box { max-width:400px; margin:12vh auto; background:var(--card); border:1px solid var(--bd); border-radius:14px; padding:26px; }
  input[type=password] { width:100%; padding:10px 12px; border-radius:8px; border:1px solid var(--bd); background:#0b0f17; color:var(--tx); font-size:14px; margin:12px 0; }
  .hide { display:none !important; }
  .ok { color:var(--ok); } .warn { color:var(--warn); } .err { color:var(--err); }
</style>
</head>
<body>
<div id="loginView" class="login-box hide">
  <div style="font-size:18px;font-weight:700;margin-bottom:6px;">Qwen4 G4 实时监控台</div>
  <div class="lbl">请输入 Endpoint API Token 登录查看 GPU、速度与会话详情</div>
  <input id="tokInput" type="password" placeholder="sk-colab-..." onkeydown="if(event.key==='Enter')doLogin()">
  <button class="btn btn-pri" style="width:100%;padding:10px;" onclick="doLogin()">登录面板</button>
  <div id="loginErr" class="sub err"></div>
</div>

<div id="appView" class="wrap hide">
  <div class="top">
    <div class="title">
      <span>Qwen4 G4 实时监控台</span>
      <span id="mAlias" class="badge">Qwen4-35B-A3B</span>
      <span id="mEngine" class="badge">infernix</span>
    </div>
    <div style="display:flex;gap:8px;align-items:center;">
      <span id="syncStat" class="lbl" style="margin:0;">自动刷新 2s</span>
      <button id="pauseBtn" class="btn" onclick="togglePause()">暂停</button>
      <button class="btn" onclick="doLogout()">退出</button>
    </div>
  </div>

  <div class="grid">
    <div class="card">
      <div class="lbl">GPU 显存与利用率</div>
      <div id="gpuMem" class="val">--</div>
      <div class="bar"><div id="gpuBar" style="width:0%"></div></div>
      <div id="gpuSub" class="sub">--</div>
    </div>
    <div class="card">
      <div class="lbl">最新推理 Decode 速度</div>
      <div id="lastSpeed" class="val ok">--</div>
      <div id="lastSub" class="sub">--</div>
    </div>
    <div class="card">
      <div class="lbl">上下文容量 &amp; Prefix Cache</div>
      <div id="ctxInfo" class="val">--</div>
      <div id="ctxSub" class="sub">--</div>
    </div>
    <div class="card">
      <div class="lbl">主机 RAM &amp; 进行中请求</div>
      <div id="ramInfo" class="val">--</div>
      <div id="activeSub" class="sub">--</div>
    </div>
  </div>

  <div class="card" style="margin-bottom:16px;">
    <div class="lbl" style="display:flex;justify-content:space-between;">
      <span>实时 Decode 吞吐趋势（5s 采样窗口 tok/s）</span>
      <span id="tpPeak" class="ok">--</span>
    </div>
    <svg id="tpChart" viewBox="0 0 900 130" style="width:100%;height:130px;display:block;"></svg>
  </div>

  <div class="card" style="margin-bottom:16px;">
    <div class="lbl">最近请求明细（TTFT / 上下文 / Cache / Decode / DFlash2）</div>
    <div class="scroll">
      <table>
        <thead><tr><th>#</th><th>时间</th><th>协议</th><th>Prompt</th><th>Cache</th><th>Output</th><th>TTFT</th><th>Total</th><th>Decode</th><th>DFlash2</th><th>Thinking</th></tr></thead>
        <tbody id="reqBody"></tbody>
      </table>
    </div>
  </div>

  <div class="card">
    <div class="lbl">引擎实时日志（最新 60 行）</div>
    <pre id="logBox"></pre>
  </div>
</div>

<script>
let paused = false, timer = null;
const $ = (id) => document.getElementById(id);

async function doLogin() {
  $("loginErr").textContent = "";
  const r = await fetch("/api/panel/login", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ token: $("tokInput").value.trim() })
  });
  if (!r.ok) { $("loginErr").textContent = "Token 不正确"; return; }
  $("tokInput").value = "";
  initApp();
}

async function doLogout() {
  await fetch("/api/panel/logout", { method: "POST" });
  clearInterval(timer);
  $("appView").classList.add("hide");
  $("loginView").classList.remove("hide");
}

function togglePause() {
  paused = !paused;
  $("pauseBtn").textContent = paused ? "恢复" : "暂停";
  $("syncStat").textContent = paused ? "已暂停" : "自动刷新 2s";
}

function renderChart(series) {
  const svg = $("tpChart");
  if (!series || series.length === 0) { svg.innerHTML = ""; $("tpPeak").textContent = "暂无采样"; return; }
  const maxV = Math.max(100, ...series.map(s => s.decode_tps));
  $("tpPeak").textContent = "窗口峰值 " + maxV.toFixed(1) + " tok/s";
  const w = 900, h = 130, pad = 10;
  const pts = series.map((s, i) => {
    const x = pad + (i / Math.max(1, series.length - 1)) * (w - pad * 2);
    const y = h - pad - (s.decode_tps / maxV) * (h - pad * 2);
    return x.toFixed(1) + "," + y.toFixed(1);
  }).join(" ");
  svg.innerHTML = '<polyline fill="none" stroke="#38bdf8" stroke-width="2.5" points="' + pts + '"/>';
}

async function refresh() {
  if (paused) return;
  const r = await fetch("/api/panel/snapshot", { cache: "no-store" });
  if (r.status === 401) {
    clearInterval(timer);
    $("appView").classList.add("hide");
    $("loginView").classList.remove("hide");
    return;
  }
  const d = await r.json();
  $("mAlias").textContent = d.engine?.model_alias || "Qwen4-35B-A3B";
  $("mEngine").textContent = d.engine?.engine || "infernix";

  if (d.gpu) {
    const pct = ((d.gpu.mem_used_mib / d.gpu.mem_total_mib) * 100).toFixed(1);
    $("gpuMem").textContent = (d.gpu.mem_used_mib / 1024).toFixed(1) + " / " + (d.gpu.mem_total_mib / 1024).toFixed(1) + " GiB";
    $("gpuBar").style.width = pct + "%";
    $("gpuSub").textContent = d.gpu.name + " · GPU " + d.gpu.util_gpu + "% · " + d.gpu.power_w + "W · " + d.gpu.clock_mhz + "MHz · " + d.gpu.temp_c + "°C";
  }

  const reqs = d.recent_requests || [];
  if (reqs.length > 0) {
    const latest = reqs[0];
    $("lastSpeed").textContent = latest.decode || "--";
    $("lastSub").textContent = "TTFT " + (latest.ttft || "-") + " · DFlash2 " + (latest.dflash2 || "-") + " · Cache " + (latest.cache || "-");
  }

  $("ctxInfo").textContent = d.engine?.ctx_capacity ? d.engine.ctx_capacity.split(" ")[0] + " tok" : "1,049,088 tok";
  $("ctxSub").textContent = (d.engine?.vram_detail || "") + (d.engine?.prefix_cache ? " · Prefix: " + d.engine.prefix_cache : "");

  if (d.ram) {
    $("ramInfo").textContent = d.ram.used_gib + " / " + d.ram.total_gib + " GiB";
  }
  const act = d.active_requests || [];
  $("activeSub").textContent = act.length ? ("进行中 " + act.length + " 路: " + act.map(a => "#" + a.id).join(", ")) : "当前无进行中请求";

  renderChart(d.throughput_series || []);
  $("reqBody").innerHTML = reqs.map(x => (
    "<tr><td>#" + x.id + "</td><td>" + x.time + "</td><td>" + x.protocol + "</td><td>" + (x.prompt || "-") + "</td><td>" + (x.cache || "-") + "</td><td>" + (x.output || "-") + "</td><td>" + (x.ttft || "-") + "</td><td>" + (x.total || "-") + "</td><td class='ok'>" + (x.decode || "-") + "</td><td>" + (x.dflash2 || "-") + "</td><td>" + (x.thinking || "-") + "</td></tr>"
  )).join("");

  const box = $("logBox");
  box.textContent = (d.logs || []).join("\\n");
  box.scrollTop = box.scrollHeight;
}

async function initApp() {
  $("loginView").classList.add("hide");
  $("appView").classList.remove("hide");
  await refresh();
  clearInterval(timer);
  timer = setInterval(refresh, 2000);
}

(async () => {
  const r = await fetch("/api/panel/snapshot", { cache: "no-store" });
  if (r.status === 401) { $("loginView").classList.remove("hide"); }
  else { initApp(); }
})();
</script>
</body>
</html>
"""


class ReusableThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


class ProxyHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        return

    def _send_json(self, code, obj, extra_headers=None):
        payload = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        if extra_headers:
            for hk, hv in extra_headers:
                self.send_header(hk, hv)
        self.end_headers()
        self.wfile.write(payload)
        self.wfile.flush()

    def _send_html(self, code, html_str):
        payload = html_str.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)
        self.wfile.flush()

    def _cookie_token(self):
        raw = self.headers.get("Cookie") or ""
        for part in raw.split(";"):
            k, _, v = part.strip().partition("=")
            if k == SESSION_COOKIE_NAME:
                return v.strip()
        return ""

    def _is_authorized(self):
        if not API_KEY:
            return True
        auth = self.headers.get("Authorization") or ""
        if auth.lower().startswith("bearer "):
            token = auth[7:].strip()
            if hmac.compare_digest(token, API_KEY):
                return True
        x_key = (self.headers.get("x-api-key") or "").strip()
        if x_key and hmac.compare_digest(x_key, API_KEY):
            return True
        c_tok = self._cookie_token()
        if c_tok and SESSION_TOKEN and hmac.compare_digest(c_tok, SESSION_TOKEN):
            return True
        return False

    def _forward(self):
        path_only = self.path.split("?", 1)[0]
        if self.command == "GET" and path_only == "/__proxy_health":
            self._send_json(200, {"ok": True, "proxy": "colab-effort-proxy"})
            return

        if path_only == "/metrics":
            self._send_json(403, {"error": {"code": 403, "message": "metrics disabled"}})
            return

        if self.command == "GET" and path_only in ("/", "/panel"):
            self._send_html(200, PANEL_HTML)
            return

        if self.command == "POST" and path_only == "/api/panel/login":
            length = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                tok = str((json.loads(raw.decode("utf-8")) or {}).get("token", "")).strip()
            except Exception:
                tok = ""
            if API_KEY and not (tok and hmac.compare_digest(tok, API_KEY)):
                self._send_json(401, {"ok": False, "error": "API Token 无效"})
                return
            cookie_val = f"{SESSION_COOKIE_NAME}={SESSION_TOKEN}; HttpOnly; SameSite=Lax; Path=/; Max-Age=86400"
            self._send_json(200, {"ok": True}, [("Set-Cookie", cookie_val)])
            return

        if self.command == "POST" and path_only == "/api/panel/logout":
            cookie_val = f"{SESSION_COOKIE_NAME}=; HttpOnly; SameSite=Lax; Path=/; Max-Age=0"
            self._send_json(200, {"ok": True}, [("Set-Cookie", cookie_val)])
            return

        if self.command == "GET" and path_only == "/api/panel/snapshot":
            if not self._is_authorized():
                self._send_json(401, {"ok": False, "error": "Unauthorized"})
                return
            self._send_json(200, collect_snapshot())
            return

        if (path_only.startswith("/v1/") or path_only == "/props") and not self._is_authorized():
            self._send_json(401, {"error": {"code": 401, "message": "Invalid API Key"}})
            return

        length = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(length) if length > 0 else b""

        ctype = (self.headers.get("Content-Type") or "").lower()
        if self.command == "POST" and path_only in TARGET_PATHS and "application/json" in ctype and body:
            body = normalize_payload(body, path_only)

        fwd_headers = {}
        for k, v in self.headers.items():
            kl = k.lower()
            if kl in HOP_HEADERS or kl == "content-length":
                continue
            fwd_headers[k] = v
        if body or self.command in ("POST", "PUT", "PATCH"):
            fwd_headers["Content-Length"] = str(len(body))

        conn = http.client.HTTPConnection("127.0.0.1", BACKEND_PORT, timeout=600)
        try:
            conn.request(self.command, self.path, body=body if body else None, headers=fwd_headers)
            resp = conn.getresponse()

            self.send_response(resp.status, resp.reason)
            resp_ctype = (resp.getheader("Content-Type") or "").lower()
            is_stream = "text/event-stream" in resp_ctype or resp.getheader("Content-Length") is None

            for k, v in resp.getheaders():
                kl = k.lower()
                if kl in HOP_HEADERS or kl == "content-length":
                    continue
                self.send_header(k, v)

            if is_stream:
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                while True:
                    chunk = resp.read1(4096) if hasattr(resp, "read1") else resp.read(4096)
                    if not chunk:
                        break
                    self.wfile.write(f"{len(chunk):x}\r\n".encode("ascii") + chunk + b"\r\n")
                    self.wfile.flush()
                self.wfile.write(b"0\r\n\r\n")
                self.wfile.flush()
            else:
                data = resp.read()
                if path_only.startswith("/v1/") and "application/json" in resp_ctype:
                    data = rewrite_response_json(path_only, data)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                if data:
                    self.wfile.write(data)
                    self.wfile.flush()
        finally:
            conn.close()

    def do_GET(self):
        self._forward()

    def do_POST(self):
        self._forward()

    def do_OPTIONS(self):
        self._forward()

    def do_DELETE(self):
        self._forward()


if __name__ == "__main__":
    server = ReusableThreadingHTTPServer(("127.0.0.1", LISTEN_PORT), ProxyHandler)
    server.serve_forever()
'''


def detect_backend_model_id(backend_port: int, api_key: str, fallback: str) -> str:
    try:
        req = urllib.request.Request(
            f"http://127.0.0.1:{backend_port}/v1/models",
            headers={"Authorization": f"Bearer {api_key}"},
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            if resp.status == 200:
                payload = json.loads(resp.read().decode("utf-8"))
                items = payload.get("data") or []
                if items and isinstance(items[0], dict) and items[0].get("id"):
                    return str(items[0]["id"])
    except Exception:
        pass
    return fallback


def start_effort_proxy(
    listen_port: int,
    backend_port: int,
    api_key: str,
    engine: str,
    model_alias: str,
    backend_model: str,
) -> subprocess.Popen[str]:
    PROXY_SCRIPT.write_text(PROXY_SOURCE, encoding="utf-8")
    PROXY_SCRIPT.chmod(0o755)
    log_f = open(PROXY_LOG, "w", encoding="utf-8")
    env = os.environ.copy()
    env["COLAB_PROXY_API_KEY"] = api_key
    env["COLAB_PROXY_ENGINE"] = engine
    env["COLAB_PROXY_MODEL_ALIAS"] = model_alias
    env["COLAB_PROXY_BACKEND_MODEL"] = backend_model
    proc = subprocess.Popen(
        [sys.executable, "-u", str(PROXY_SCRIPT), str(listen_port), str(backend_port)],
        stdin=subprocess.DEVNULL,
        stdout=log_f,
        stderr=subprocess.STDOUT,
        env=env,
        text=True,
        start_new_session=True,
    )
    deadline = time.time() + 15
    while time.time() < deadline:
        if proc.poll() is not None:
            err_txt = PROXY_LOG.read_text(encoding="utf-8", errors="replace") if PROXY_LOG.exists() else ""
            raise RuntimeError(f"Effort proxy exited early (code={proc.returncode}):\n{err_txt}")
        try:
            req = urllib.request.Request(
                f"http://127.0.0.1:{listen_port}/__proxy_health",
            )
            with urllib.request.urlopen(req, timeout=2) as resp:
                if resp.status == 200:
                    log(f"Reasoning-effort proxy listening on 127.0.0.1:{listen_port} -> 127.0.0.1:{backend_port}")
                    return proc
        except Exception:
            pass
        time.sleep(0.5)
    raise TimeoutError("Effort proxy did not become ready in time")


def main() -> int:
    cfg = load_config()
    kill_existing_processes()

    gpu_info, cuda_ver, vram_mb = detect_gpu_and_cuda()
    log(f"GPU: {gpu_info} | CUDA target: {cuda_ver}")

    engine, files = detect_engine(cfg["model_repo"], cfg.get("engine", "auto"), cfg.get("hf_token", ""))
    log(f"Selected engine: {engine} for {cfg['model_repo']}")

    port = int(cfg.get("port", 8000))
    backend_port = port + 1

    if engine == "infernix":
        proc, meta = start_infernix_server(cfg, files, backend_port)
    elif engine == "llama.cpp":
        proc, meta = start_llama_server(cfg, files, cuda_ver, vram_mb, backend_port)
    else:
        proc, meta = start_vllm_server(cfg, backend_port)

    wait_for_server_ready(proc, backend_port, cfg["api_key"])
    model_alias = str(cfg.get("model_alias") or "").strip() or cfg["model_repo"].split("/")[-1]
    backend_model = detect_backend_model_id(backend_port, cfg["api_key"], cfg["model_repo"].split("/")[-1])
    start_effort_proxy(port, backend_port, cfg["api_key"], meta["engine"], model_alias, backend_model)
    public_url = start_tunnel(cfg)

    result = {
        "ok": True,
        "engine": meta["engine"],
        "model_repo": cfg["model_repo"],
        "model_alias": model_alias,
        "model_file": meta["model_file"],
        "mmproj_file": meta["mmproj_file"],
        "multimodal": meta["multimodal"],
        "ctx_size": meta["ctx_size"],
        "public_url": public_url,
        "api_key": cfg["api_key"],
        "gpu_info": gpu_info,
    }
    print(f"{RESULT_PREFIX}{json.dumps(result, ensure_ascii=False)}", flush=True)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        err = {"ok": False, "error": str(exc)}
        print(f"{RESULT_PREFIX}{json.dumps(err, ensure_ascii=False)}", flush=True)
        sys.exit(1)
