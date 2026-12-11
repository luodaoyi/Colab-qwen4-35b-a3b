#!/usr/bin/env python3
"""Universal Colab dual-engine (llama.cpp / vLLM) multimodal LLM bootstrapper."""

from __future__ import annotations

import json
import os
import posixpath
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
BACKEND_SPEC_PATH = Path("/tmp/llm_backend_spec.json")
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


def write_backend_spec(cmd: list[str], env: dict[str, str]) -> None:
    temp_path = BACKEND_SPEC_PATH.with_suffix(".tmp")
    temp_path.write_text(json.dumps({"cmd": cmd, "ld_library_path": env.get("LD_LIBRARY_PATH", "")}), encoding="utf-8")
    temp_path.replace(BACKEND_SPEC_PATH)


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
    write_backend_spec(cmd, env)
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
    kv_cap = str(cfg.get("infernix_kv_capacity", "4194304"))
    max_conc = max(1, min(8, int(cfg.get("infernix_max_concurrency", 8))))
    kv_dtype = str(cfg.get("infernix_kv_dtype", "int8"))
    spec_mode = str(cfg.get("infernix_spec", "dflash2"))
    ngram_residency = str(cfg.get("infernix_ngram_residency", "ram"))
    use_vision = bool(cfg.get("infernix_vision", True))

    raw_loop = cfg.get("infernix_loop_enabled", False)
    loop_enabled = raw_loop is True or str(raw_loop).strip().lower() in ("true", "on", "yes", "1")
    loop_repo = str(cfg.get("infernix_loop_repo") or "sliderforthewin/Looped-Qwen4-35B-A3B").strip()
    loop_file = str(cfg.get("infernix_loop_file") or "ckpt_best.safetensors").strip()
    loop_passes = max(1, min(8, int(cfg.get("infernix_loop_passes", 2) or 2)))
    loop_prompt_split = bool(cfg.get("infernix_loop_prompt_split", False))
    loop_adapter_path: Path | None = None
    if loop_enabled and "--loop-adapter" in help_text:
        adapter_dir = Path("/content/adapters") / loop_repo.split("/")[-1]
        adapter_dir.mkdir(parents=True, exist_ok=True)
        loop_adapter_path = hf_download_file(loop_repo, loop_file, adapter_dir, hf_token)
        if loop_file.endswith(".safetensors"):
            json_name = loop_file[:-12] + ".json"
            try:
                hf_download_file(loop_repo, json_name, adapter_dir, hf_token)
            except Exception as exc:
                log(f"Warning: companion loop config {json_name} download skipped: {exc}")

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
    if "--kv-capacity" in help_text and kv_cap:
        cmd.extend(["--kv-capacity", kv_cap])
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
    if loop_adapter_path and "--loop-adapter" in help_text:
        cmd.extend(["--loop-adapter", str(loop_adapter_path)])
        if "--loop-passes" in help_text:
            cmd.extend(["--loop-passes", str(loop_passes)])
        if loop_prompt_split and "--loop-prompt-split" in help_text:
            cmd.append("--loop-prompt-split")

    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = f"{cuda_root / 'lib64'}:{env.get('LD_LIBRARY_PATH', '')}"

    log(f"Starting infernix-serve (kv={kv_dtype}, kv_cap={kv_cap}, spec={spec_mode}, ctx={max_ctx}, conc={max_conc}, vision={use_vision}, loop={bool(loop_adapter_path)}, loop_passes={loop_passes})...")
    write_backend_spec(cmd, env)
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
        "loop_enabled": bool(loop_adapter_path),
        "loop_repo": loop_repo if loop_adapter_path else "",
        "loop_file": loop_file if loop_adapter_path else "",
        "loop_passes": loop_passes if loop_adapter_path else 1,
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
    write_backend_spec(cmd, env)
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
import posixpath
import re
import secrets
import shutil
import socket
import subprocess
import sys
import threading
import time
from collections import deque
from contextlib import contextmanager, nullcontext
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs

LISTEN_PORT = int(sys.argv[1])
BACKEND_PORT = int(sys.argv[2])
API_KEY = os.environ.get("COLAB_PROXY_API_KEY", "")
BACKEND_ENGINE = os.environ.get("COLAB_PROXY_ENGINE", "llama.cpp")
MODEL_ALIAS = os.environ.get("COLAB_PROXY_MODEL_ALIAS", "").strip()
BACKEND_MODEL = os.environ.get("COLAB_PROXY_BACKEND_MODEL", "").strip()
MODEL_REPO = os.environ.get("COLAB_PROXY_MODEL_REPO", "").strip()
LOOP_REPO = os.environ.get("COLAB_PROXY_LOOP_REPO", "").strip()
MODEL_HF_URL = f"https://huggingface.co/{MODEL_REPO}" if MODEL_REPO else ""
LOOP_HF_URL = f"https://huggingface.co/{LOOP_REPO}" if LOOP_REPO else ""
ENDPOINT_KEYS_PATH = Path(os.environ.get("COLAB_PROXY_ENDPOINT_KEYS_PATH", "/content/endpoint_keys.json"))
ENDPOINT_KEYS_SEED_RAW = os.environ.get("COLAB_PROXY_ENDPOINT_KEYS_SEED", "")
SERVER_LOG_PATH = Path(os.environ.get("COLAB_PROXY_SERVER_LOG_PATH", "/tmp/llm_server.log"))
BACKEND_SPEC_PATH = Path(os.environ.get("COLAB_PROXY_BACKEND_SPEC_PATH", "/tmp/llm_backend_spec.json"))
MAX_IMAGES = int(os.environ.get("COLAB_PROXY_MAX_IMAGES", "2"))
WATCHDOG_ENABLED = os.environ.get("COLAB_PROXY_WATCHDOG", "1") != "0"
BACKEND_RESTARTING = False
BACKEND_RESTART_COUNT = 0
SESSION_COOKIE_NAME = "colab_panel_auth"
SESSION_TOKEN = (
    hmac.new(API_KEY.encode("utf-8"), b"colab-panel-session", hashlib.sha256).hexdigest()
    if API_KEY
    else ""
)


def _utc_now_iso():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _same_secret(a, b):
    return bool(a) and bool(b) and hmac.compare_digest(str(a), str(b))


class EndpointKeyStore:
    """Thread-safe store for Endpoint API keys, isolated from Panel Admin Key."""

    def __init__(self, file_path, seed_raw="", admin_key=""):
        self._path = Path(file_path)
        self._admin_key = str(admin_key or "")
        self._lock = threading.Lock()
        self._last_flush = 0.0
        self._dirty = False
        self._keys = []
        self._load_initial(seed_raw)

    def _normalize_entry(self, raw):
        if not isinstance(raw, dict):
            return None
        key_val = str(raw.get("key") or "").strip()
        if not key_val or _same_secret(key_val, self._admin_key):
            return None
        kid = str(raw.get("id") or "").strip() or ("k_" + secrets.token_hex(6))
        name = str(raw.get("name") or "").strip() or "未命名 Key"
        return {
            "id": kid,
            "name": name[:64],
            "key": key_val,
            "enabled": bool(raw.get("enabled", True)),
            "created_at": str(raw.get("created_at") or _utc_now_iso()),
            "last_used_at": raw.get("last_used_at") or None,
            "request_count": int(raw.get("request_count") or 0),
        }

    def _save_locked(self):
        self._path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self._path.with_suffix(self._path.suffix + ".tmp")
        payload = {"version": 1, "keys": self._keys}
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, self._path)
        self._dirty = False
        self._last_flush = time.time()

    def _load_initial(self, seed_raw):
        loaded = False
        if self._path.exists():
            try:
                data = json.loads(self._path.read_text(encoding="utf-8"))
                raw_list = data.get("keys") if isinstance(data, dict) else data
                if isinstance(raw_list, list):
                    seen_keys = set()
                    for item in raw_list:
                        norm = self._normalize_entry(item)
                        if norm and norm["key"] not in seen_keys:
                            seen_keys.add(norm["key"])
                            self._keys.append(norm)
                    loaded = True
            except Exception:
                loaded = False
        if not loaded and seed_raw:
            try:
                raw_list = json.loads(seed_raw)
                if isinstance(raw_list, list):
                    seen_keys = set()
                    for item in raw_list:
                        norm = self._normalize_entry(item)
                        if norm and norm["key"] not in seen_keys:
                            seen_keys.add(norm["key"])
                            self._keys.append(norm)
                    if self._keys:
                        self._save_locked()
            except Exception:
                pass

    def _validate_key_value_locked(self, key_val, exclude_id=None):
        if not key_val or len(key_val) < 8:
            raise ValueError("Endpoint Key 长度至少 8 个字符")
        if _same_secret(key_val, self._admin_key):
            raise ValueError("Endpoint Key 不能与 Panel Admin Key 相同")
        for item in self._keys:
            if item["id"] != exclude_id and _same_secret(item["key"], key_val):
                raise ValueError("Endpoint Key 已存在")

    def list_keys(self):
        with self._lock:
            return [dict(item) for item in self._keys]

    def create_key(self, name, key=None, enabled=True):
        clean_name = str(name or "").strip()
        if not clean_name:
            raise ValueError("请提供 Key 备注名称")
        key_val = str(key or "").strip() or ("sk-ep-" + secrets.token_urlsafe(24))
        with self._lock:
            self._validate_key_value_locked(key_val)
            item = {
                "id": "k_" + secrets.token_hex(6),
                "name": clean_name[:64],
                "key": key_val,
                "enabled": bool(enabled),
                "created_at": _utc_now_iso(),
                "last_used_at": None,
                "request_count": 0,
            }
            self._keys.append(item)
            self._save_locked()
            return dict(item)

    def update_key(self, key_id, name=None, key=None, enabled=None, rotate=False):
        with self._lock:
            target = next((x for x in self._keys if x["id"] == key_id), None)
            if target is None:
                return None
            if name is not None:
                clean_name = str(name).strip()
                if not clean_name:
                    raise ValueError("名称不能为空")
                target["name"] = clean_name[:64]
            if rotate:
                new_key = "sk-ep-" + secrets.token_urlsafe(24)
                self._validate_key_value_locked(new_key, exclude_id=key_id)
                target["key"] = new_key
            elif key is not None:
                new_key = str(key).strip()
                self._validate_key_value_locked(new_key, exclude_id=key_id)
                target["key"] = new_key
            if enabled is not None:
                target["enabled"] = bool(enabled)
            self._save_locked()
            return dict(target)

    def delete_key(self, key_id):
        with self._lock:
            idx = next((i for i, x in enumerate(self._keys) if x["id"] == key_id), -1)
            if idx < 0:
                return False
            self._keys.pop(idx)
            self._save_locked()
            return True

    def authenticate(self, token):
        tok = str(token or "").strip()
        if not tok or _same_secret(tok, self._admin_key):
            return None
        with self._lock:
            matched = None
            for item in self._keys:
                if item.get("enabled") and _same_secret(tok, item["key"]):
                    matched = item
                    break
            if matched is None:
                return None
            matched["request_count"] = int(matched.get("request_count") or 0) + 1
            matched["last_used_at"] = _utc_now_iso()
            self._dirty = True
            if time.time() - self._last_flush >= 10.0:
                try:
                    self._save_locked()
                except Exception:
                    pass
            return {"id": matched["id"], "name": matched["name"]}

    def get_alias(self, key_id, fallback=""):
        with self._lock:
            target = next((x for x in self._keys if x["id"] == key_id), None)
            if target is not None:
                return target.get("name") or fallback
            return fallback


KEY_STORE = EndpointKeyStore(ENDPOINT_KEYS_PATH, ENDPOINT_KEYS_SEED_RAW, API_KEY)


class RequestAccessTracker:
    """Thread-safe tracker for recent proxy inference requests and Key aliases."""

    def __init__(self, maxlen=200):
        self._lock = threading.Lock()
        self._seq = 0
        self._in_flight = {}
        self._recent = deque(maxlen=maxlen)

    def begin(self, key_id, key_alias, path):
        now = time.time()
        hms = time.strftime("%H:%M:%S", time.localtime(now))
        with self._lock:
            self._seq += 1
            seq = self._seq
            self._in_flight[seq] = {
                "seq": seq,
                "key_id": key_id or "",
                "key_alias": key_alias or "未知 Key",
                "path": path,
                "started_at": now,
                "started_hms": hms,
            }
            return seq

    def finish(self, seq, status=200):
        if not seq:
            return
        now = time.time()
        hms = time.strftime("%H:%M:%S", time.localtime(now))
        with self._lock:
            entry = self._in_flight.pop(seq, None)
            if not entry:
                return
            entry["finished_at"] = now
            entry["finished_hms"] = hms
            entry["status"] = int(status)
            entry["duration_ms"] = round((now - entry["started_at"]) * 1000.0, 1)
            self._recent.append(entry)

    def active(self):
        with self._lock:
            return [dict(v) for v in self._in_flight.values()]

    def recent(self, limit=50):
        with self._lock:
            items = list(self._recent)
        if limit:
            items = items[-limit:]
        return list(reversed(items))


REQUEST_TRACKER = RequestAccessTracker()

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


def prune_old_media(data, path_only):
    is_responses = path_only == "/v1/responses"
    if path_only not in ("/v1/chat/completions", "/v1/messages", "/v1/responses"):
        return False, False
    messages = data.get("input" if is_responses else "messages")
    refs = []
    if isinstance(messages, list):
        for message in messages:
            content = message.get("content") if isinstance(message, dict) else None
            if not isinstance(content, list):
                continue
            for index, block in enumerate(content):
                if isinstance(block, dict) and block.get("type") in ("image_url", "input_image", "image"):
                    refs.append((content, index))
    changed = MAX_IMAGES > 0 and len(refs) > MAX_IMAGES
    if changed:
        for content, index in refs[:-MAX_IMAGES]:
            content[index] = {
                "type": "input_text" if is_responses else "text",
                "text": "[历史图片已自动省略以保护 GPU 稳定性]",
            }
    return changed, bool(refs)


def normalize_payload_with_meta(raw_bytes, path_only=""):
    try:
        data = json.loads(raw_bytes.decode("utf-8"))
    except Exception:
        return raw_bytes, False
    if not isinstance(data, dict):
        return raw_bytes, False

    changed, has_media = prune_old_media(data, path_only)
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
        return raw_bytes, has_media
    return json.dumps(data, ensure_ascii=False).encode("utf-8"), has_media


def normalize_payload(raw_bytes, path_only=""):
    return normalize_payload_with_meta(raw_bytes, path_only)[0]


class MediaConcurrencyGate:
    def __init__(self):
        self.condition = threading.Condition()
        self.active_text = 0
        self.active_media = False
        self.waiting_media = 0

    @contextmanager
    def hold(self, is_media):
        with self.condition:
            if is_media:
                self.waiting_media += 1
                try:
                    while self.active_text or self.active_media:
                        self.condition.wait()
                    self.active_media = True
                finally:
                    self.waiting_media -= 1
                    self.condition.notify_all()
            else:
                while self.active_media or self.waiting_media:
                    self.condition.wait()
                self.active_text += 1
        try:
            yield
        finally:
            with self.condition:
                if is_media:
                    self.active_media = False
                else:
                    self.active_text -= 1
                self.condition.notify_all()


MEDIA_GATE = MediaConcurrencyGate()


def backend_watchdog_loop():
    global BACKEND_RESTARTING, BACKEND_RESTART_COUNT
    failures = 0
    last_restart = float("-inf")
    restart_proc = None
    while True:
        time.sleep(5)
        try:
            with socket.create_connection(("127.0.0.1", BACKEND_PORT), timeout=2):
                pass
            failures = 0
            continue
        except OSError:
            failures += 1
        if failures < 2 or time.monotonic() - last_restart < 30:
            continue
        # A slow child must not be duplicated on the GPU after the readiness timeout.
        if restart_proc is not None and restart_proc.poll() is None:
            continue
        last_restart = time.monotonic()
        BACKEND_RESTARTING = True
        try:
            spec = json.loads(BACKEND_SPEC_PATH.read_text(encoding="utf-8"))
            env = os.environ.copy()
            env["LD_LIBRARY_PATH"] = spec["ld_library_path"]
            with SERVER_LOG_PATH.open("a", encoding="utf-8") as log_f:
                restart_proc = subprocess.Popen(
                    spec["cmd"], stdin=subprocess.DEVNULL, stdout=log_f,
                    stderr=subprocess.STDOUT, env=env, start_new_session=True,
                )
            BACKEND_RESTART_COUNT += 1
            print(f"[watchdog] Restarting backend (attempt {BACKEND_RESTART_COUNT})", flush=True)
            deadline = time.monotonic() + 180
            while time.monotonic() < deadline:
                if restart_proc.poll() is not None:
                    raise RuntimeError(f"Backend exited with code {restart_proc.returncode}")
                conn = http.client.HTTPConnection("127.0.0.1", BACKEND_PORT, timeout=2)
                try:
                    conn.request("GET", "/v1/models", headers={"Authorization": f"Bearer {API_KEY}"})
                    resp = conn.getresponse()
                    if resp.status == 200:
                        failures = 0
                        print("[watchdog] Backend ready", flush=True)
                        break
                except (OSError, http.client.HTTPException):
                    pass  # The backend may not listen until model loading finishes.
                finally:
                    conn.close()
                time.sleep(2)
            else:
                raise TimeoutError("Backend did not become ready within 180s")
        except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
            print(f"[watchdog] Backend recovery failed: {exc}", file=sys.stderr, flush=True)
        finally:
            BACKEND_RESTARTING = False


def rewrite_response_json(path_only, raw_bytes):
    if not raw_bytes:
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
                        if MODEL_ALIAS:
                            if "id" in item and item["id"] != MODEL_ALIAS:
                                item["id"] = MODEL_ALIAS
                                changed = True
                            if "name" in item and item["name"] != MODEL_ALIAS:
                                item["name"] = MODEL_ALIAS
                                changed = True
                        meta = item.get("meta") if isinstance(item.get("meta"), dict) else {}
                        ctx_len = int(item.get("max_model_len") or meta.get("n_ctx") or 1048576)
                        max_out = min(131072, ctx_len)
                        if item.get("context_length") != ctx_len:
                            item["context_length"] = ctx_len
                            changed = True
                        if item.get("max_output_tokens") != max_out:
                            item["max_output_tokens"] = max_out
                            changed = True
                        if item.get("max_completion_tokens") != max_out:
                            item["max_completion_tokens"] = max_out
                            changed = True
                        tp = item.get("top_provider") if isinstance(item.get("top_provider"), dict) else {}
                        if tp.get("context_length") != ctx_len or tp.get("max_completion_tokens") != max_out:
                            item["top_provider"] = {**tp, "context_length": ctx_len, "max_completion_tokens": max_out}
                            changed = True
    elif MODEL_ALIAS and path_only.startswith("/v1/") and isinstance(data.get("model"), str) and data["model"] != MODEL_ALIAS:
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
                "--query-gpu=name,utilization.gpu,utilization.memory,memory.used,memory.total,power.draw,power.limit,clocks.sm,clocks.mem,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=3,
        ).strip().splitlines()
        if out:
            parts = [x.strip() for x in out[0].split(",")]
            if len(parts) >= 10:
                return {
                    "name": parts[0],
                    "util_gpu": float(parts[1]),
                    "util_mem": float(parts[2]),
                    "mem_used_mib": float(parts[3]),
                    "mem_total_mib": float(parts[4]),
                    "power_w": float(parts[5]),
                    "power_limit_w": float(parts[6]),
                    "clock_mhz": float(parts[7]),
                    "mem_clock_mhz": float(parts[8]),
                    "temp_c": float(parts[9]),
                }
    except Exception:
        pass
    return None


def read_host_info():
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
        du = shutil.disk_usage("/content" if Path("/content").exists() else "/")
        l1, l5, l15 = os.getloadavg()
        return {
            "total_gib": round(total / gb, 1),
            "used_gib": round(used / gb, 1),
            "avail_gib": round(avail / gb, 1),
            "cpu_count": os.cpu_count() or 0,
            "loadavg": [round(l1, 2), round(l5, 2), round(l15, 2)],
            "disk_used_gib": round(du.used / gb, 1),
            "disk_total_gib": round(du.total / gb, 1),
            "disk_free_gib": round(du.free / gb, 1),
        }
    except Exception:
        return None


def read_prom_metrics():
    gauges = {}
    raw_lines = []
    try:
        conn = http.client.HTTPConnection("127.0.0.1", BACKEND_PORT, timeout=2)
        conn.request("GET", "/metrics")
        resp = conn.getresponse()
        if resp.status == 200:
            txt = resp.read().decode("utf-8", errors="replace")
            for line in txt.splitlines():
                if not line or line.startswith("#"):
                    continue
                raw_lines.append(line)
                m = re.match(r"^([a-zA-Z0-9_:]+)(?:\{([^}]*)\})?\s+([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)$", line.strip())
                if m:
                    name, labels, val = m.group(1), m.group(2) or "", float(m.group(3))
                    key = f"{name}{{{labels}}}" if labels else name
                    gauges[key] = val
        conn.close()
    except Exception:
        pass
    return {"gauges": gauges, "raw": raw_lines[:150]}


def _prom_quantile(gauges, metric_base, q):
    prefix = f"{metric_base}_bucket{{"
    buckets = []
    for k, v in gauges.items():
        if not k.startswith(prefix):
            continue
        m = re.search(r'le="([^"]+)"', k)
        if not m:
            continue
        le_raw = m.group(1)
        le = float("inf") if le_raw == "+Inf" else float(le_raw)
        buckets.append((le, float(v)))
    if not buckets:
        return None
    buckets.sort(key=lambda x: x[0])
    total = buckets[-1][1] or float(gauges.get(f"{metric_base}_count", 0))
    if total <= 0:
        return None
    target = q * total
    prev_le, prev_cnt = 0.0, 0.0
    for le, cnt in buckets:
        if cnt >= target:
            if le == float("inf"):
                return round(prev_le, 4)
            if cnt <= prev_cnt:
                return round(le, 4)
            frac = (target - prev_cnt) / (cnt - prev_cnt)
            return round(prev_le + frac * (le - prev_le), 4)
        prev_le, prev_cnt = le, cnt
    return round(prev_le, 4)


def compute_prom_analytics(gauges):
    def g(k, default=0.0):
        return float(gauges.get(k, default) or 0.0)

    def gi(k, default=0):
        return int(round(g(k, default)))

    model_info = {"model_name": "", "speculative_backend": "", "kv": ""}
    for k in gauges:
        if k.startswith("infernix_model_info{"):
            for fld in ("model_name", "speculative_backend", "kv"):
                m = re.search(rf'{fld}="([^"]*)"', k)
                if m:
                    model_info[fld] = m.group(1)
            break

    kv_used = gi("infernix_device_kv_used_pages")
    kv_cap = gi("infernix_device_kv_capacity_pages")
    kv_pct = round(kv_used / kv_cap * 100.0, 1) if kv_cap > 0 else 0.0

    gb = 1024.0 ** 3
    mb = 1024.0 ** 2
    host_ctx_used = g("infernix_host_context_used_bytes")
    host_ctx_cap = g("infernix_host_context_capacity_bytes")
    prompt_tot = gi("infernix_prompt_tokens_total")
    prompt_cached = gi("infernix_prompt_tokens_cached_total")
    prefill_tot = gi("infernix_prefill_tokens_total")
    decode_tot = gi("infernix_decode_tokens_total")
    decode_rounds = gi("infernix_decode_rounds_total")

    def lat_stats(base):
        cnt = gi(f"{base}_count")
        tot_s = g(f"{base}_sum")
        avg_ms = round((tot_s / cnt) * 1000.0, 1) if cnt > 0 else None
        p50 = _prom_quantile(gauges, base, 0.50)
        p95 = _prom_quantile(gauges, base, 0.95)
        p99 = _prom_quantile(gauges, base, 0.99)
        return {
            "count": cnt,
            "avg_ms": avg_ms,
            "p50_ms": round(p50 * 1000.0, 1) if p50 is not None else None,
            "p95_ms": round(p95 * 1000.0, 1) if p95 is not None else None,
            "p99_ms": round(p99 * 1000.0, 1) if p99 is not None else None,
        }

    prefill_execs = gi('infernix_executions_total{kind="prefill"}')
    prefill_sec = g('infernix_execution_seconds_total{kind="prefill"}')
    decode_execs = gi('infernix_executions_total{kind="decode"}')
    decode_sec = g('infernix_execution_seconds_total{kind="decode"}')

    spec_draft = gi("infernix_spec_decode_draft_tokens_total")
    spec_acc = gi("infernix_spec_decode_accepted_tokens_total")

    c_hit = gi('infernix_constraint_cache_total{result="hit"}')
    c_built = gi('infernix_constraint_cache_total{result="built"}')
    c_tot = c_hit + c_built + gi('infernix_constraint_cache_total{result="waited"}')

    batches = []
    tot_batch_rounds = 0
    raw_batches = {}
    for k, v in gauges.items():
        m = re.match(r'^infernix_decode_batch_rounds_total\{batch="(\d+)"\}$', k)
        if m:
            b = int(m.group(1))
            rnd = int(round(float(v)))
            raw_batches[b] = rnd
            tot_batch_rounds += rnd
    for b in sorted(raw_batches):
        rnd = raw_batches[b]
        sec = g(f'infernix_decode_batch_seconds_total{{batch="{b}"}}')
        mx = g(f'infernix_decode_batch_max_seconds{{batch="{b}"}}')
        batches.append({
            "batch": b,
            "rounds": rnd,
            "pct": round(rnd / tot_batch_rounds * 100.0, 1) if tot_batch_rounds > 0 else 0.0,
            "avg_ms": round(sec / rnd * 1000.0, 2) if rnd > 0 else 0.0,
            "max_ms": round(mx * 1000.0, 2),
        })

    return {
        "model_info": model_info,
        "kv": {
            "kv_used_pages": kv_used,
            "kv_capacity_pages": kv_cap,
            "kv_used_pct": kv_pct,
            "host_ctx_used_gib": round(host_ctx_used / gb, 2),
            "host_ctx_cap_gib": round(host_ctx_cap / gb, 1),
            "host_ctx_pct": round(host_ctx_used / host_ctx_cap * 100.0, 1) if host_ctx_cap > 0 else 0.0,
            "host_ctx_write_gib": round(g("infernix_host_context_write_bytes_total") / gb, 2),
            "host_ctx_restore_gib": round(g("infernix_host_context_restore_bytes_total") / gb, 2),
            "prefix_blocks": gi("infernix_prefix_cache_blocks"),
            "prefix_device_blocks": gi("infernix_prefix_cache_device_blocks"),
            "prefix_evictable_blocks": gi("infernix_prefix_cache_evictable_blocks"),
            "prefix_snapshots": gi("infernix_prefix_cache_snapshots"),
            "prefix_snapshot_hits": gi("infernix_prefix_cache_snapshot_hits_total"),
            "prefix_evicted_blocks": gi("infernix_prefix_cache_evicted_blocks_total"),
            "root_selections": gi("infernix_root_selections_total"),
            "prefix_selections": gi("infernix_prefix_selections_total"),
            "prompt_tokens_total": prompt_tot,
            "prompt_tokens_cached_total": prompt_cached,
            "prefill_tokens_total": prefill_tot,
            "global_cache_hit_pct": round(prompt_cached / prompt_tot * 100.0, 1) if prompt_tot > 0 else 0.0,
            "generation_tokens_total": gi("infernix_generation_tokens_total"),
            "decode_tokens_total": decode_tot,
            "decode_rounds_total": decode_rounds,
            "tokens_per_decode_round": round(decode_tot / decode_rounds, 2) if decode_rounds > 0 else 0.0,
        },
        "pipeline": {
            "running": gi("infernix_requests_running"),
            "waiting": gi("infernix_requests_waiting"),
            "paused": gi("infernix_requests_paused"),
            "prefilling": gi("infernix_requests_prefilling"),
            "decode_ready": gi("infernix_requests_decode_ready"),
            "replaying": gi("infernix_requests_replaying"),
            "materializing": gi("infernix_requests_materializing"),
            "state_used_slots": gi("infernix_device_state_used_slots"),
            "state_cap_slots": gi("infernix_device_state_capacity_slots"),
            "max_concurrency": gi("infernix_max_concurrency"),
            "max_context_tokens": gi("infernix_max_context_tokens"),
            "completed": gi('infernix_requests_total{outcome="completed"}'),
            "cancelled": gi('infernix_requests_total{outcome="cancelled"}'),
            "failed": gi('infernix_requests_total{outcome="failed"}'),
            "rejected": gi('infernix_requests_total{outcome="rejected"}'),
            "response_failures": gi("infernix_response_failures_total"),
            "preemptions": gi("infernix_preemptions_total"),
            "no_progress_recoveries": gi("infernix_no_progress_recoveries_total"),
            "device_mem_recoveries": gi("infernix_device_memory_recoveries_total"),
        },
        "latency": {
            "ttft": lat_stats("infernix_time_to_first_token_seconds"),
            "duration": lat_stats("infernix_request_duration_seconds"),
            "queue": lat_stats("infernix_request_queue_seconds"),
            "pause": lat_stats("infernix_output_pause_max_seconds"),
        },
        "spec": {
            "draft_window": gi("infernix_spec_decode_draft_window"),
            "rounds": gi("infernix_spec_decode_rounds_total"),
            "draft_tokens": spec_draft,
            "accepted_tokens": spec_acc,
            "accept_pct": round(spec_acc / spec_draft * 100.0, 1) if spec_draft > 0 else 0.0,
            "fallback_steps": gi("infernix_spec_decode_fallback_steps_total"),
        },
        "kernels": {
            "prefill_execs": prefill_execs,
            "prefill_sec": round(prefill_sec, 2),
            "prefill_avg_ms": round(prefill_sec / prefill_execs * 1000.0, 2) if prefill_execs > 0 else 0.0,
            "prefill_max_ms": round(g('infernix_execution_max_seconds{kind="prefill"}') * 1000.0, 2),
            "prefill_eff_tps": round(prefill_tot / prefill_sec, 1) if prefill_sec > 0 else 0.0,
            "decode_execs": decode_execs,
            "decode_sec": round(decode_sec, 2),
            "decode_avg_ms": round(decode_sec / decode_execs * 1000.0, 2) if decode_execs > 0 else 0.0,
            "decode_max_ms": round(g('infernix_execution_max_seconds{kind="decode"}') * 1000.0, 2),
            "decode_eff_tps": round(decode_tot / decode_sec, 1) if decode_sec > 0 else 0.0,
            "host_submit_sec": round(g('infernix_host_work_seconds_total{phase="program_submit"}'), 2),
            "host_boundary_ms": round(g('infernix_host_work_seconds_total{phase="engine_boundary"}') * 1000.0, 1),
            "host_commit_ms": round(g('infernix_host_work_seconds_total{phase="engine_commit_output"}') * 1000.0, 1),
            "host_maint_ms": round(g('infernix_host_work_seconds_total{phase="engine_maintenance"}') * 1000.0, 1),
            "device_wait_ms": round(g("infernix_device_wait_seconds_total") * 1000.0, 1),
        },
        "batches": batches,
        "constraint": {
            "terminated": gi('infernix_constraint_requests_total{outcome="terminated"}'),
            "interrupted": gi('infernix_constraint_requests_total{outcome="complete_interrupted"}') + gi('infernix_constraint_requests_total{outcome="incomplete_interrupted"}'),
            "cache_hit": c_hit,
            "cache_built": c_built,
            "cache_hit_pct": round(c_hit / c_tot * 100.0, 1) if c_tot > 0 else 0.0,
            "mask_positions": gi("infernix_constraint_mask_positions_total"),
            "mask_upload_mib": round(g("infernix_constraint_mask_upload_bytes_total") / mb, 1),
            "compile_ms": round(g("infernix_constraint_compile_seconds_total") * 1000.0, 1),
            "mask_ms": round(g("infernix_constraint_mask_seconds_total") * 1000.0, 1),
            "prepare_ms": round(g("infernix_constraint_prepare_seconds_total") * 1000.0, 1),
        },
    }


def collect_snapshot():
    lines = []
    if SERVER_LOG_PATH.exists():
        try:
            raw_lines = SERVER_LOG_PATH.read_text(encoding="utf-8", errors="replace").splitlines()
            lines = raw_lines[-1500:]
        except Exception:
            lines = []

    engine_meta = {
        "engine": BACKEND_ENGINE,
        "model_alias": MODEL_ALIAS or BACKEND_MODEL,
        "backend_model": BACKEND_MODEL,
        "model_repo": MODEL_REPO,
        "model_hf_url": MODEL_HF_URL,
        "loop_repo": LOOP_REPO,
        "loop_hf_url": LOOP_HF_URL,
        "ctx_capacity": "",
        "vram_detail": "",
        "prefix_cache": "",
        "loop": {
            "enabled": False,
            "adapter": "",
            "file": "",
            "hf_url": LOOP_HF_URL,
            "passes": 1,
            "max_trained_passes": None,
            "layers": "",
            "vram_mib": 0,
            "prompt_split": False,
            "detail": "",
        },
    }
    started = {}
    recent_requests = []
    throughput_series = []

    try:
        ps_out = subprocess.check_output(["pgrep", "-af", "infernix-serve"], text=True, timeout=2)
        for pl in ps_out.splitlines():
            if "--loop-adapter" in pl:
                engine_meta["loop"]["enabled"] = True
                m_la = re.search(r"--loop-adapter\s+(\S+)", pl)
                if m_la:
                    p_la = Path(m_la.group(1))
                    engine_meta["loop"]["file"] = p_la.name
                    engine_meta["loop"]["adapter"] = p_la.parent.name if p_la.parent.name not in ("", "/", "adapters") else p_la.stem
                m_lp = re.search(r"--loop-passes\s+(\d+)", pl)
                if m_lp:
                    engine_meta["loop"]["passes"] = int(m_lp.group(1))
                engine_meta["loop"]["prompt_split"] = "--loop-prompt-split" in pl
                break
    except Exception:
        pass

    for line in lines:
        if "INFO  engine | VRAM:" in line:
            engine_meta["vram_detail"] = line.split("VRAM:", 1)[1].strip()
        elif "INFO  capacity |" in line:
            engine_meta["ctx_capacity"] = line.split("capacity |", 1)[1].strip()
        elif "INFO  prefix cache |" in line:
            engine_meta["prefix_cache"] = line.split("prefix cache |", 1)[1].strip()
        elif "INFO  engine | loop adapter " in line:
            detail = line.split("INFO  engine | loop adapter ", 1)[1].strip()
            engine_meta["loop"]["enabled"] = True
            engine_meta["loop"]["detail"] = detail
            m_ad = re.match(r"^([^:]+):\s*(\d+)\s+passes\s+over\s+layers\s+([0-9-]+)", detail)
            if m_ad:
                if not engine_meta["loop"]["adapter"]:
                    engine_meta["loop"]["adapter"] = Path(m_ad.group(1).strip()).name
                engine_meta["loop"]["passes"] = int(m_ad.group(2))
                engine_meta["loop"]["layers"] = m_ad.group(3)
            m_tr = re.search(r"trained up to\s+(\d+)", detail)
            if m_tr:
                engine_meta["loop"]["max_trained_passes"] = int(m_tr.group(1))
            m_vm = re.search(r"(\d+)\s+MiB\s+of\s+VRAM", detail)
            if m_vm:
                engine_meta["loop"]["vram_mib"] = int(m_vm.group(1))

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
            m_pwr = re.search(r"\b([\d.]+)\s+W\b", rest)
            m_hst = re.search(r"host\s+([\d.]+)%", rest)
            throughput_series.append({
                "time": m_tp.group(1),
                "decode_tps": float(m_dec.group(1)) if m_dec else 0.0,
                "prefill_tps": float(m_pre.group(1)) if m_pre else 0.0,
                "running": int(m_run.group(1)) if m_run else 0,
                "power_w": float(m_pwr.group(1)) if m_pwr else 0.0,
                "host_pct": float(m_hst.group(1)) if m_hst else 0.0,
            })

    def _num(s):
        if not s:
            return None
        m = re.search(r"([\d,]+(?:\.\d+)?)", s)
        return float(m.group(1).replace(",", "")) if m else None

    dec_vals, ttft_vals, df_vals, cache_vals = [], [], [], []
    sum_prompt, sum_output = 0, 0
    for r in recent_requests:
        dv = _num(r.get("decode"))
        if dv is not None:
            dec_vals.append(dv)
        tv = _num(r.get("ttft"))
        if tv is not None:
            ttft_vals.append(tv if "ms" in r.get("ttft", "") else tv * 1000.0)
        m_df = re.search(r"\(([\d.]+)%\)", r.get("dflash2", ""))
        if m_df:
            df_vals.append(float(m_df.group(1)))
        m_ca = re.search(r"\(([\d.]+)%", r.get("cache", ""))
        if m_ca:
            cache_vals.append(float(m_ca.group(1)))
        pv = _num(r.get("prompt"))
        if pv is not None:
            sum_prompt += int(pv)
        ov = _num(r.get("output"))
        if ov is not None:
            sum_output += int(ov)

    prom = read_prom_metrics()
    start_ts = prom["gauges"].get("infernix_server_start_time_seconds")
    uptime_sec = int(max(0, time.time() - start_ts)) if start_ts else None

    def _hms_to_sec(hms):
        try:
            parts = [int(x) for x in str(hms).split(":")]
            if len(parts) == 3:
                return parts[0] * 3600 + parts[1] * 60 + parts[2]
        except Exception:
            pass
        return None

    def _resolve_alias(tr):
        kid = tr.get("key_id") or ""
        fallback = tr.get("key_alias") or ""
        return KEY_STORE.get_alias(kid, fallback) if kid and kid != "panel_quick_test" else fallback

    active_list = list(started.values())
    active_traces = REQUEST_TRACKER.active()
    if active_list and active_traces:
        used_tr = set()
        for act in active_list:
            asec = _hms_to_sec(act.get("time"))
            best_idx, best_diff = None, 999
            for idx, tr in enumerate(active_traces):
                if idx in used_tr:
                    continue
                tsec = _hms_to_sec(tr.get("started_hms"))
                diff = abs(asec - tsec) if (asec is not None and tsec is not None) else 0
                if diff <= 5 and diff < best_diff:
                    best_diff = diff
                    best_idx = idx
            if best_idx is not None:
                used_tr.add(best_idx)
                act["key_alias"] = _resolve_alias(active_traces[best_idx])

    recent_slice = list(reversed(recent_requests[-50:]))
    recent_traces = REQUEST_TRACKER.recent(100)
    if recent_slice and recent_traces:
        used_rec = set()
        for req_item in recent_slice:
            rsec = _hms_to_sec(req_item.get("time"))
            best_idx, best_diff = None, 999
            for idx, tr in enumerate(recent_traces):
                if idx in used_rec:
                    continue
                tsec = _hms_to_sec(tr.get("finished_hms") or tr.get("started_hms"))
                diff = abs(rsec - tsec) if (rsec is not None and tsec is not None) else 0
                if diff <= 5 and diff < best_diff:
                    best_diff = diff
                    best_idx = idx
            if best_idx is not None:
                used_rec.add(best_idx)
                req_item["key_alias"] = _resolve_alias(recent_traces[best_idx])

    proxy_logs = []
    for tr in REQUEST_TRACKER.recent(50):
        item_tr = dict(tr)
        item_tr["key_alias"] = _resolve_alias(tr)
        proxy_logs.append(item_tr)

    return {
        "ok": True,
        "gpu": read_gpu_info(),
        "host": read_host_info(),
        "engine": engine_meta,
        "prom_metrics": prom,
        "analytics": compute_prom_analytics(prom["gauges"]),
        "uptime_sec": uptime_sec,
        "summary": {
            "total_requests": len(recent_requests),
            "avg_decode_tps": round(sum(dec_vals) / len(dec_vals), 1) if dec_vals else 0.0,
            "peak_decode_tps": round(max(dec_vals), 1) if dec_vals else 0.0,
            "avg_ttft_ms": round(sum(ttft_vals) / len(ttft_vals), 1) if ttft_vals else 0.0,
            "avg_dflash_pct": round(sum(df_vals) / len(df_vals), 1) if df_vals else 0.0,
            "avg_cache_pct": round(sum(cache_vals) / len(cache_vals), 1) if cache_vals else 0.0,
            "total_prompt_tokens": sum_prompt,
            "total_output_tokens": sum_output,
        },
        "active_requests": active_list,
        "recent_requests": recent_slice,
        "proxy_access_logs": proxy_logs,
        "throughput_series": throughput_series[-60:],
        "logs": lines[-120:],
    }


PANEL_HTML = """<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Colab LLM 实时推理监控台</title>
<style>
  :root, :root[data-theme="dark"] {
    --bg:#090d14; --card:#111824; --card2:#161f2e; --bd:#223047; --grid:#1e293b;
    --tx:#e6edf7; --mut:#8b9bb4; --acc:#38bdf8; --ok:#34d399; --warn:#fbbf24; --err:#f87171; --purp:#a78bfa;
    --log-tx:#cbd5e1; --bar-bg:#1e293b; --input-bg:#090d14;
    --active-bg:#172554; --active-bd:#1d4ed8;
    --badge-bg:#102a43; --badge-bd:#1e4976;
    --badge-ok-bg:#064e3b; --badge-ok-bd:#047857;
    --badge-purp-bg:#2e1065; --badge-purp-bd:#5b21b6;
    --shadow:0 2px 10px rgba(0,0,0,.32);
  }
  :root[data-theme="light"] {
    --bg:#f4f7fb; --card:#ffffff; --card2:#f8fafc; --bd:#dbe3ef; --grid:#e2e8f0;
    --tx:#0f172a; --mut:#64748b; --acc:#0284c7; --ok:#059669; --warn:#d97706; --err:#dc2626; --purp:#7c3aed;
    --log-tx:#334155; --bar-bg:#e2e8f0; --input-bg:#ffffff;
    --active-bg:#eff6ff; --active-bd:#93c5fd;
    --badge-bg:#e0f2fe; --badge-bd:#bae6fd;
    --badge-ok-bg:#d1fae5; --badge-ok-bd:#a7f3d0;
    --badge-purp-bg:#ede9fe; --badge-purp-bd:#ddd6fe;
    --shadow:0 1px 4px rgba(15,23,42,.06);
  }
  * { box-sizing:border-box; }
  body { margin:0; font-family:ui-sans-serif,system-ui,-apple-system,Segoe UI,Roboto,sans-serif; font-variant-numeric:tabular-nums; background:var(--bg); color:var(--tx); transition:background .2s,color .2s; }
  .wrap { max-width:1380px; margin:0 auto; padding:18px; }
  .top { display:flex; justify-content:space-between; align-items:center; gap:12px; flex-wrap:wrap; margin-bottom:14px; }
  .title { font-size:19px; font-weight:700; display:flex; align-items:center; gap:8px; flex-wrap:wrap; }
  .dot { width:9px; height:9px; border-radius:50%; background:var(--ok); box-shadow:0 0 8px var(--ok); display:inline-block; }
  .badge { font-size:11.5px; padding:3px 9px; border-radius:999px; background:var(--badge-bg); color:var(--acc); border:1px solid var(--badge-bd); }
  .badge-ok { background:var(--badge-ok-bg); color:var(--ok); border-color:var(--badge-ok-bd); }
  .badge-purp { background:var(--badge-purp-bg); color:var(--purp); border-color:var(--badge-purp-bd); }
  .btn, select, input[type=text] { background:var(--card2); color:var(--tx); border:1px solid var(--bd); padding:6px 11px; border-radius:8px; font-size:12.5px; }
  .btn { cursor:pointer; }
  .btn:hover { border-color:var(--acc); }
  .btn-pri { background:#0284c7; border-color:#0284c7; color:#fff; }
  .grid4 { display:grid; grid-template-columns:repeat(4,minmax(0,1fr)); gap:12px; margin-bottom:12px; }
  .grid4 .card { display:flex; flex-direction:column; justify-content:space-between; min-height:128px; }
  .grid3 { display:grid; grid-template-columns:minmax(340px,1.02fr) minmax(260px,0.78fr) minmax(460px,1.4fr); gap:12px; margin-bottom:12px; }
  .grid2 { display:grid; grid-template-columns:repeat(auto-fit,minmax(420px,1fr)); gap:12px; margin-bottom:12px; }
  @media (max-width:1180px) { .grid3 { grid-template-columns:1fr; } }
  @media (max-width:1100px) { .grid4 { grid-template-columns:repeat(2,minmax(0,1fr)); } }
  @media (max-width:640px) { .grid4 { grid-template-columns:1fr; } }
  .grid3 table th, .grid3 table td { padding:6px 7px; font-size:11.5px; }
  .kv-row { display:flex; justify-content:space-between; align-items:center; gap:8px; padding:5px 0; border-bottom:1px solid var(--bd); font-size:12px; }
  .kv-row:last-child { border-bottom:none; }
  .kv-row .k { color:var(--mut); }
  .kv-row .v { font-weight:600; text-align:right; }
  .pill-row { display:flex; flex-wrap:wrap; gap:6px; margin-top:8px; }
  .pill { font-size:11px; padding:3px 8px; border-radius:999px; background:var(--card2); border:1px solid var(--bd); color:var(--mut); }
  .pill b { color:var(--tx); }
  .batch-row { display:grid; grid-template-columns:26px 1fr auto; align-items:center; gap:8px; margin:7px 0; font-size:11.5px; }
  .batch-meta { white-space:nowrap; text-align:right; color:var(--mut); }
  .batch-bar { height:8px; background:var(--bar-bg); border-radius:4px; overflow:hidden; }
  .batch-bar > div { height:100%; background:linear-gradient(90deg,var(--acc),var(--purp)); border-radius:4px; transition:width .3s; }
  .card { background:var(--card); border:1px solid var(--bd); border-radius:12px; padding:14px 16px; box-shadow:var(--shadow); }
  .lbl { color:var(--mut); font-size:12px; margin-bottom:4px; display:flex; justify-content:space-between; align-items:center; gap:8px; white-space:nowrap; }
  .val-row { display:flex; align-items:baseline; justify-content:space-between; gap:8px; margin:2px 0 4px; }
  .val { font-size:20px; font-weight:700; letter-spacing:-0.3px; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
  .val-pct { font-size:12.5px; font-weight:600; color:var(--mut); white-space:nowrap; flex-shrink:0; }
  .sub { color:var(--mut); font-size:11.5px; margin-top:6px; line-height:1.45; display:-webkit-box; -webkit-line-clamp:2; -webkit-box-orient:vertical; overflow:hidden; min-height:33px; }
  .bar { height:6px; background:var(--bar-bg); border-radius:4px; overflow:hidden; margin-top:4px; }
  .bar > div { height:100%; background:linear-gradient(90deg,var(--acc),var(--ok)); transition:width .3s; }
  .kpi-wrap { background:var(--card); border:1px solid var(--bd); border-radius:12px; overflow:hidden; margin-bottom:12px; box-shadow:var(--shadow); }
  .kpi-table { display:grid; grid-template-columns:repeat(4,minmax(0,1fr)); gap:1px; background:var(--bd); }
  @media (max-width:900px) { .kpi-table { grid-template-columns:repeat(2,minmax(0,1fr)); } }
  .kpi-cell { background:var(--card); padding:12px 16px; display:flex; flex-direction:column; gap:3px; min-width:0; }
  .kpi-cell .k { color:var(--mut); font-size:11.5px; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
  .kpi-cell .v { font-size:18px; font-weight:700; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; line-height:1.25; }
  .kpi-cell .d { color:var(--mut); font-size:11.5px; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
  .loop-strip { background:var(--card); border:1px solid var(--bd); border-radius:10px; padding:8px 14px; margin-bottom:12px; display:flex; align-items:center; justify-content:space-between; gap:10px; flex-wrap:wrap; font-size:12px; box-shadow:var(--shadow); }
  .loop-strip.on { border-color:var(--badge-bd); background:linear-gradient(90deg,var(--card),var(--active-bg)); }
  .loop-strip-l { display:flex; align-items:center; gap:8px; flex-wrap:wrap; min-width:0; }
  .loop-strip-r { display:flex; align-items:center; gap:6px; flex-wrap:wrap; color:var(--mut); font-size:11.5px; }
  .live-float { position:fixed; right:18px; bottom:18px; z-index:999; width:410px; max-width:calc(100vw - 28px); background:var(--card); border:1px solid var(--bd); border-radius:12px; box-shadow:0 10px 30px rgba(0,0,0,.22); backdrop-filter:blur(10px); overflow:hidden; transition:border-color .2s, box-shadow .2s; }
  .live-float.busy { border-color:var(--active-bd); box-shadow:0 10px 32px rgba(56,189,248,.22); }
  .live-float.collapsed { width:auto; min-width:240px; }
  .live-float.collapsed .lf-body { display:none; }
  .lf-head { display:flex; align-items:center; justify-content:space-between; gap:8px; padding:9px 12px; background:var(--card2); border-bottom:1px solid var(--bd); cursor:pointer; user-select:none; font-size:12.5px; font-weight:600; }
  .live-float.collapsed .lf-head { border-bottom:none; }
  .lf-head-l { display:flex; align-items:center; gap:7px; min-width:0; }
  .lf-dot { width:8px; height:8px; border-radius:50%; background:var(--mut); flex-shrink:0; }
  .live-float.busy .lf-dot { background:var(--ok); box-shadow:0 0 0 3px rgba(34,197,94,.24); }
  .lf-head-r { display:flex; align-items:center; gap:6px; flex-shrink:0; }
  .lf-btn { background:transparent; border:1px solid var(--bd); color:var(--mut); border-radius:6px; padding:2px 7px; font-size:11px; cursor:pointer; }
  .lf-btn:hover { color:var(--tx); border-color:var(--acc); }
  .lf-body { padding:10px 12px; font-size:12px; }
  .lf-cur { padding:8px 10px; border-radius:8px; background:var(--active-bg); border:1px solid var(--active-bd); margin-bottom:8px; }
  .lf-cur.idle { background:var(--card2); border-color:var(--bd); color:var(--mut); }
  .lf-cur-top { display:flex; align-items:center; justify-content:space-between; gap:6px; font-weight:600; margin-bottom:5px; }
  .lf-pills { display:flex; flex-wrap:wrap; gap:5px; }
  .lf-active-line { margin-top:5px; font-size:11px; color:var(--tx); opacity:.9; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
  .lf-prog { height:5px; border-radius:4px; background:var(--bar-bg); overflow:hidden; margin-top:6px; }
  .lf-prog > div { height:100%; background:linear-gradient(90deg,var(--acc),var(--ok)); transition:width .3s; }
  .lf-hist-hdr { font-size:11px; color:var(--mut); margin-bottom:5px; display:flex; justify-content:space-between; }
  .lf-hist { max-height:230px; overflow-y:auto; display:flex; flex-direction:column; gap:5px; }
  .lf-item { padding:6px 8px; border-radius:7px; background:var(--card2); border:1px solid var(--bd); font-size:11.5px; line-height:1.4; }
  .lf-item-top { display:flex; align-items:center; justify-content:space-between; gap:6px; margin-bottom:2px; }
  .lf-item-meta { color:var(--mut); font-size:11px; display:flex; flex-wrap:wrap; gap:6px; }
  table { width:100%; border-collapse:collapse; font-size:12px; }
  th, td { text-align:left; padding:7px 9px; border-bottom:1px solid var(--bd); white-space:nowrap; }
  th { color:var(--mut); font-weight:600; position:sticky; top:0; background:var(--card); }
  .scroll { overflow:auto; max-height:360px; }
  pre { margin:0; font-family:ui-monospace,SFMono-Regular,Consolas,monospace; font-size:11.5px; line-height:1.5; max-height:300px; overflow:auto; color:var(--log-tx); white-space:pre-wrap; word-break:break-all; }
  .tabs { display:flex; gap:8px; align-items:center; flex-wrap:wrap; margin-bottom:10px; }
  .tab { background:transparent; color:var(--mut); border:1px solid var(--bd); padding:5px 12px; border-radius:8px; cursor:pointer; font-size:12px; }
  .tab.on { background:var(--badge-bg); color:var(--acc); border-color:var(--badge-bd); }
  .login-box { max-width:400px; margin:12vh auto; background:var(--card); border:1px solid var(--bd); border-radius:14px; padding:26px; }
  .key-form { display:flex; gap:8px; flex-wrap:wrap; align-items:center; margin:10px 0 12px; }
  .key-form input[type=text] { min-width:190px; flex:1; }
  .key-code { font-family:ui-monospace,SFMono-Regular,Consolas,monospace; font-size:11.5px; background:var(--card2); border:1px solid var(--bd); border-radius:6px; padding:2px 7px; }
  .btn-sm { padding:3px 8px; font-size:11.5px; border-radius:6px; }
  .btn-danger { color:var(--err); border-color:rgba(248,113,113,.35); }
  .badge-err { background:rgba(248,113,113,.14); color:var(--err); border-color:rgba(248,113,113,.35); }
  input[type=password] { width:100%; padding:10px 12px; border-radius:8px; border:1px solid var(--bd); background:var(--input-bg); color:var(--tx); font-size:14px; margin:12px 0; }
  .hide { display:none !important; }
  .ok { color:var(--ok); } .warn { color:var(--warn); } .err { color:var(--err); } .acc { color:var(--acc); }
</style>
</head>
<body>
<div id="loginView" class="login-box hide">
  <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;margin-bottom:6px;">
    <div style="font-size:18px;font-weight:700;">Colab LLM 实时推理监控台</div>
    <select id="loginThemeSel" onchange="setThemeMode(this.value)" title="主题模式">
      <option value="system">跟随系统</option>
      <option value="light">亮色</option>
      <option value="dark">暗色</option>
    </select>
  </div>
  <div class="lbl">请输入 Panel Admin Key 登录管理监控台（该 Key 仅用于后台管理，无法访问 /v1/* 推理端点）</div>
  <input id="tokInput" type="password" placeholder="sk-colab-..." onkeydown="if(event.key==='Enter')doLogin()">
  <button class="btn btn-pri" style="width:100%;padding:10px;" onclick="doLogin()">登录面板</button>
  <div id="loginErr" class="sub err"></div>
  <div style="margin-top:14px;text-align:center;font-size:12px;"><a href="https://github.com/luodaoyi/Colab-qwen4-35b-a3b" target="_blank" rel="noopener noreferrer" style="color:var(--mut);text-decoration:none;">GitHub: luodaoyi/Colab-qwen4-35b-a3b</a></div>
</div>

<div id="appView" class="wrap hide">
  <div class="top">
    <div class="title">
      <span class="dot" id="liveDot"></span>
      <span>Colab LLM 实时推理监控台</span>
      <span id="mAlias" class="badge">Qwen4-35B-A3B</span>
      <a id="mHfLink" class="badge" href="#" target="_blank" rel="noopener noreferrer" style="text-decoration:none;display:none;" title="打开 Hugging Face 模型仓库">HF --</a>
      <span id="mEngine" class="badge badge-purp">infernix</span>
      <span id="mSpecBadge" class="badge">KV --</span>
      <span id="mLoopBadge" class="badge">Loop --</span>
      <span id="mConc" class="badge badge-ok">0 / 8 并发</span>
      <span id="mUptime" class="badge">Uptime --</span>
      <span id="streamStat" class="badge">连接中...</span>
    </div>
    <div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap;">
      <select id="themeSel" onchange="setThemeMode(this.value)" title="主题模式">
        <option value="system">跟随系统</option>
        <option value="light">亮色</option>
        <option value="dark">暗色</option>
      </select>
      <select id="ivSel" onchange="setIntervalSec(this.value)">
        <option value="1000">1s 推送</option>
        <option value="1500" selected>1.5s 推送</option>
        <option value="3000">3s 推送</option>
        <option value="5000">5s 推送</option>
      </select>
      <a class="btn" href="https://github.com/luodaoyi/Colab-qwen4-35b-a3b" target="_blank" rel="noopener noreferrer" style="text-decoration:none;border-color:var(--acc);color:var(--acc);">↗ GitHub 仓库</a>
      <a class="btn" href="/manager" style="text-decoration:none;">Key 管理</a>
      <button id="benchBtn" class="btn btn-pri" onclick="runQuickTest()">一键测速</button>
      <button id="pauseBtn" class="btn" onclick="togglePause()">暂停</button>
      <button class="btn" onclick="doLogout()">退出</button>
    </div>
  </div>

  <div id="loopStrip" class="loop-strip">
    <div class="loop-strip-l">
      <strong id="loopTitle">Loop 外挂: 检测中...</strong>
      <span id="loopMeta" class="pill">--</span>
    </div>
    <div id="loopRight" class="loop-strip-r">--</div>
  </div>

  <div class="grid4">
    <div class="card">
      <div class="lbl"><span>GPU 显存与算力负载</span><span id="gpuTemp" class="acc">--</span></div>
      <div class="val-row"><div id="gpuMem" class="val">--</div><span id="gpuPct" class="val-pct">--</span></div>
      <div class="bar"><div id="gpuBar" style="width:0%"></div></div>
      <div id="gpuSub" class="sub">--</div>
    </div>
    <div class="card">
      <div class="lbl"><span>最新 Decode &amp; 引擎吞吐</span><span id="peakTag" class="ok">--</span></div>
      <div class="val-row"><div id="lastSpeed" class="val ok">--</div><span id="decPct" class="val-pct">--</span></div>
      <div class="bar"><div id="decBar" style="width:0%"></div></div>
      <div id="lastSub" class="sub">--</div>
    </div>
    <div class="card">
      <div class="lbl"><span>KV Cache &amp; Prefix 缓存池</span><span id="cacheAvgTag" class="acc">--</span></div>
      <div class="val-row"><div id="ctxInfo" class="val">--</div><span id="kvPct" class="val-pct">--</span></div>
      <div class="bar"><div id="kvBar" style="width:0%"></div></div>
      <div id="ctxSub" class="sub">--</div>
    </div>
    <div class="card">
      <div class="lbl"><span>宿主机 RAM / CPU / 磁盘</span><span id="cpuTag">--</span></div>
      <div class="val-row"><div id="ramInfo" class="val">--</div><span id="ramPct" class="val-pct">--</span></div>
      <div class="bar"><div id="ramBar" style="width:0%"></div></div>
      <div id="hostSub" class="sub">--</div>
    </div>
  </div>

  <div class="kpi-wrap">
    <div class="kpi-table">
      <div class="kpi-cell"><div class="k">累计完成请求</div><div id="sReqs" class="v">--</div><div id="dReqs" class="d">--</div></div>
      <div class="kpi-cell"><div class="k">全局 Cache 命中率</div><div id="sCacheHit" class="v acc">--</div><div id="dCacheHit" class="d">--</div></div>
      <div class="kpi-cell"><div class="k">引擎均 Decode 吞吐</div><div id="sAvgDec" class="v ok">--</div><div id="dAvgDec" class="d">--</div></div>
      <div class="kpi-cell"><div class="k">首字延迟 TTFT 均值</div><div id="sAvgTtft" class="v acc">--</div><div id="dAvgTtft" class="d">--</div></div>
      <div class="kpi-cell"><div class="k">端到端耗时 P50</div><div id="sDurPct" class="v">--</div><div id="dDurPct" class="d">--</div></div>
      <div class="kpi-cell"><div class="k">DFlash2 全局接受率</div><div id="sAvgDf" class="v">--</div><div id="dAvgDf" class="d">--</div></div>
      <div class="kpi-cell"><div class="k">累计输入 Tokens</div><div id="sTotIn" class="v">--</div><div id="dTotIn" class="d">--</div></div>
      <div class="kpi-cell"><div class="k">累计生成 Tokens</div><div id="sTotOut" class="v ok">--</div><div id="dTotOut" class="d">--</div></div>
    </div>
  </div>

  <div class="grid2">
    <div class="card">
      <div class="lbl"><span>实时 Decode 吞吐趋势（5s 窗口 tok/s）</span><span id="tpPeak" class="ok">--</span></div>
      <svg id="tpChart" viewBox="0 0 640 140" style="width:100%;height:140px;display:block;"></svg>
    </div>
    <div class="card">
      <div class="lbl"><span>GPU 功耗 (W) &amp; 主机调度占用 (%)</span><span id="pwrPeak" class="warn">--</span></div>
      <svg id="pwrChart" viewBox="0 0 640 140" style="width:100%;height:140px;display:block;"></svg>
    </div>
  </div>

  <div class="grid3">
    <div class="card">
      <div class="lbl"><span>延迟分位与管道状态</span><span id="pipeHealth" class="ok">--</span></div>
      <table>
        <thead><tr><th>指标</th><th>均值</th><th>P50</th><th>P95</th><th>P99</th></tr></thead>
        <tbody id="latBody"></tbody>
      </table>
      <div id="pipePills" class="pill-row"></div>
    </div>
    <div class="card">
      <div class="lbl"><span>并发 Batch 效率分布</span><span id="batchTot" class="acc">--</span></div>
      <div id="batchBox" class="sub" style="margin-top:2px;">--</div>
    </div>
    <div class="card">
      <div class="lbl"><span>引擎内核、投机解码与约束缓存</span><span id="specTag" class="acc">--</span></div>
      <table>
        <thead><tr><th>模块</th><th>规模 / 次数</th><th>均值 / 命中</th><th>峰值 / 详情</th></tr></thead>
        <tbody id="kernelBody"></tbody>
      </table>
    </div>
  </div>

  <div class="card" style="margin-bottom:12px;">
    <div class="lbl"><span>最近 50 条请求性能明细</span><span id="testRes" class="acc"></span></div>
    <div class="scroll">
      <table>
        <thead><tr><th>#</th><th>时间</th><th>Key 别名</th><th>协议</th><th>结束</th><th>Prompt</th><th>Cache 命中</th><th>Output</th><th>TTFT</th><th>Total</th><th>Prefill</th><th>Decode</th><th>DFlash2</th><th>Thinking</th></tr></thead>
        <tbody id="reqBody"></tbody>
      </table>
    </div>
  </div>

  <div class="card">
    <div class="tabs">
      <button id="tabLog" class="tab on" onclick="switchTab('log')">实时引擎日志 (120行)</button>
      <button id="tabProm" class="tab" onclick="switchTab('prom')">Infernix Prometheus 指标</button>
      <input id="logFilter" type="text" placeholder="关键词过滤日志 (如 done / error / cache)" oninput="renderBottom()" style="margin-left:auto;min-width:240px;">
    </div>
    <pre id="logBox"></pre>
  </div>

  <div id="liveFloat" class="live-float">
    <div class="lf-head" onclick="toggleLiveTips()">
      <div class="lf-head-l">
        <span class="lf-dot"></span>
        <span id="lfHeadTitle">实时 Tips · 空闲</span>
      </div>
      <div class="lf-head-r">
        <span id="lfCount" class="pill">0</span>
        <button class="lf-btn" onclick="clearLiveTips(event)">清空</button>
        <button id="lfToggleBtn" class="lf-btn">收起</button>
      </div>
    </div>
    <div class="lf-body">
      <div id="lfCur" class="lf-cur idle">等待新的推理任务...</div>
      <div class="lf-hist-hdr"><span>最近推理历史</span><span id="lfHistHint">自动记录 · 实时同步</span></div>
      <div id="lfHist" class="lf-hist"><div class="sub" style="margin:0;min-height:0;">暂无推理历史</div></div>
    </div>
  </div>
</div>

<script>
let paused = false, es = null, intervalMs = 1500, activeTab = "log", lastData = null;
let tipHistory = [];
const dismissedReqIds = new Set();
const $ = (id) => document.getElementById(id);

function escHtml(s) {
  const q = String.fromCharCode(34);
  return String(s ?? "").replace(/[&<>"]/g, (c) => (c === q ? "&quot;" : ({"&":"&amp;","<":"&lt;",">":"&gt;"}[c] || c)));
}

function setTipsCollapsed(collapsed) {
  const el = $("liveFloat"), btn = $("lfToggleBtn");
  if (!el) return;
  el.classList.toggle("collapsed", !!collapsed);
  if (btn) btn.textContent = collapsed ? "展开" : "收起";
  try { localStorage.setItem("qwen4_tips_collapsed", collapsed ? "1" : "0"); } catch (_) {}
}

function toggleLiveTips() {
  const el = $("liveFloat");
  if (!el) return;
  setTipsCollapsed(!el.classList.contains("collapsed"));
}

function clearLiveTips(ev) {
  if (ev) ev.stopPropagation();
  tipHistory = [];
  const reqs = lastData?.recent_requests || [];
  reqs.forEach((r) => { if (r && r.id != null) dismissedReqIds.add(String(r.id)); });
  renderLiveTips(lastData || {});
}

(function initTipsCollapse() {
  try {
    if (localStorage.getItem("qwen4_tips_collapsed") === "1") setTipsCollapsed(true);
  } catch (_) {}
})();

function renderLoopStatus(d) {
  const lp = d?.engine?.loop || {};
  const badge = $("mLoopBadge"), strip = $("loopStrip"), title = $("loopTitle"), meta = $("loopMeta"), right = $("loopRight");
  const running = (d?.prom_metrics?.gauges?.infernix_requests_running) ?? (d?.active_requests?.length || 0);
  if (lp.enabled) {
    const adapterName = lp.adapter || "Looped-Qwen4-35B-A3B";
    const fileName = lp.file || "ckpt_best.safetensors";
    const passes = lp.passes || 2;
    const layers = lp.layers || "12-27";
    const vramTxt = lp.vram_mib ? (lp.vram_mib + " MiB") : "49 MiB";
    if (badge) {
      badge.textContent = "Loop T=" + passes + " · " + adapterName;
      badge.className = "badge badge-purp";
    }
    if (strip) strip.classList.add("on");
    if (title) title.textContent = "Loop 外挂已加载: " + adapterName + " (" + fileName + ")";
    if (meta) meta.innerHTML = "<b>T=" + passes + " passes</b> · Layers " + escHtml(layers) + (lp.max_trained_passes ? (" (训练上限 T=" + lp.max_trained_passes + ")") : "") + " · " + escHtml(vramTxt) + (lp.prompt_split ? " · PromptSplit" : "") + (d?.engine?.loop_hf_url ? (' · <a href="' + escHtml(d.engine.loop_hf_url) + '" target="_blank" rel="noopener noreferrer" style="color:var(--acc);text-decoration:none;">HF: ' + escHtml(d.engine.loop_repo || "Loop Repo") + ' ↗</a>') : "");
    if (right) right.textContent = running > 0 ? ("⚡ Loop 运行中 (" + running + " 路推理)") : "✅ 已挂载就绪 · 等待请求";
  } else {
    if (badge) {
      badge.textContent = "Loop 未开启";
      badge.className = "badge";
    }
    if (strip) strip.classList.remove("on");
    if (title) title.textContent = "Loop 外挂: 未加载（标准直通模式 T=1）";
    if (meta) meta.textContent = "启动时可用 --loop on --loop-passes 2 开启";
    if (right) right.textContent = running > 0 ? ("⚡ 标准推理中 (" + running + " 路)") : "空闲就绪";
  }
}

function renderLiveTips(d) {
  const box = $("liveFloat"), headTitle = $("lfHeadTitle"), cntEl = $("lfCount"), curEl = $("lfCur"), histEl = $("lfHist");
  if (!box || !curEl || !histEl) return;
  const act = Array.isArray(d?.active_requests) ? d.active_requests : [];
  const reqs = Array.isArray(d?.recent_requests) ? d.recent_requests : [];
  const tp = Array.isArray(d?.throughput_series) && d.throughput_series.length ? d.throughput_series[d.throughput_series.length - 1] : null;
  const g = d?.prom_metrics?.gauges || {};
  const running = Number(g.infernix_requests_running ?? act.length ?? 0);
  const maxConc = Number(g.infernix_max_concurrency ?? 8);
  const lp = d?.engine?.loop || {};
  const isBusy = running > 0 || act.length > 0;

  for (let i = reqs.length - 1; i >= 0; i -= 1) {
    const r = reqs[i];
    if (!r || r.id == null) continue;
    const id = String(r.id);
    if (dismissedReqIds.has(id)) continue;
    const item = {
      id,
      time: r.time || "--",
      key_alias: r.key_alias || "",
      protocol: r.protocol || "",
      finish: r.finish || "stop",
      prompt: r.prompt || "--",
      cache: r.cache || "--",
      output: r.output || "0",
      ttft: r.ttft || "--",
      total: r.total || "--",
      prefill: r.prefill || "--",
      decode: r.decode || "--",
      dflash2: r.dflash2 || "",
    };
    const idx = tipHistory.findIndex((h) => h.id === id);
    if (idx >= 0) tipHistory[idx] = item;
    else tipHistory.unshift(item);
  }
  if (tipHistory.length > 30) tipHistory.length = 30;

  box.classList.toggle("busy", isBusy);
  if (cntEl) cntEl.textContent = String(tipHistory.length);

  const liveDec = tp && tp.decode_tps > 0 ? tp.decode_tps.toFixed(1) : (d?.analytics?.kernels?.decode_eff_tps || 0);
  const livePre = tp && tp.prefill_tps > 0 ? tp.prefill_tps.toFixed(1) : null;
  const loopTag = lp.enabled ? ("Loop T=" + (lp.passes || 2)) : "标准 T=1";

  if (isBusy) {
    const busyCount = Math.max(running, act.length);
    if (headTitle) headTitle.textContent = "推理中 · " + busyCount + " 路 · " + liveDec + " tok/s";
    curEl.className = "lf-cur";
    const pct = Math.min(100, Math.round((busyCount / Math.max(1, maxConc)) * 100));
    curEl.innerHTML =
      '<div class="lf-cur-top"><span>⚡ 正在推理 (' + busyCount + '/' + maxConc + ' 并发)</span><span class="ok">' + escHtml(liveDec) + ' tok/s</span></div>' +
      '<div class="lf-pills">' +
        '<span class="pill"><b>' + escHtml(loopTag) + '</b></span>' +
        (livePre ? ('<span class="pill">Prefill ' + escHtml(livePre) + ' tok/s</span>') : '') +
        '<span class="pill">累计产出 ' + Number(d?.analytics?.kv?.generation_tokens_total || 0).toLocaleString() + ' tok</span>' +
      '</div>' +
      '<div class="lf-prog"><div style="width:' + Math.max(18, pct) + '%"></div></div>' +
      act.slice(0, 3).map((a) => '<div class="lf-active-line">#' + escHtml(a.id) + ' (' + escHtml(a.time) + ')' + (a.key_alias ? (' · [' + escHtml(a.key_alias) + ']') : '') + ' · ' + escHtml(a.info) + '</div>').join("");
  } else {
    const latest = tipHistory[0];
    if (headTitle) {
      headTitle.textContent = latest ? ("空闲 · 最近 " + latest.decode) : ("实时 Tips · 空闲 (" + loopTag + ")");
    }
    curEl.className = "lf-cur idle";
    curEl.innerHTML = latest
      ? ('<div>上一条 #' + escHtml(latest.id) + ': <b>' + escHtml(latest.output) + ' tok</b> · ' + escHtml(latest.decode) + ' · 首字 ' + escHtml(latest.ttft) + ' · ' + escHtml(loopTag) + '</div>')
      : ('<div>当前空闲 · ' + escHtml(loopTag) + ' · 等待新请求...</div>');
  }

  if (!tipHistory.length) {
    histEl.innerHTML = '<div class="sub" style="margin:0;min-height:0;">暂无推理历史</div>';
  } else {
    histEl.innerHTML = tipHistory.map((h) => {
      const fCls = /cancel|fail|err/i.test(h.finish) ? "err" : (/length/i.test(h.finish) ? "warn" : "ok");
      return '<div class="lf-item">' +
        '<div class="lf-item-top"><span><strong>#' + escHtml(h.id) + '</strong> · ' + escHtml(h.time) + (h.key_alias ? (' · <span class="acc">' + escHtml(h.key_alias) + '</span>') : '') + '</span><span class="' + fCls + '">' + escHtml(h.finish) + ' · ' + escHtml(h.decode) + '</span></div>' +
        '<div class="lf-item-meta"><span>P:' + escHtml(h.prompt) + '</span><span>缓存:' + escHtml(h.cache) + '</span><span>O:' + escHtml(h.output) + '</span><span>首字:' + escHtml(h.ttft) + '</span><span>总:' + escHtml(h.total) + '</span>' + (h.dflash2 ? ('<span>DF2:' + escHtml(h.dflash2) + '</span>') : '') + '</div>' +
      '</div>';
    }).join("");
  }
}
const themeMedia = window.matchMedia("(prefers-color-scheme: dark)");

function applyTheme(mode) {
  const resolved = mode === "system" ? (themeMedia.matches ? "dark" : "light") : mode;
  document.documentElement.setAttribute("data-theme", resolved);
  if ($("themeSel")) $("themeSel").value = mode;
  if ($("loginThemeSel")) $("loginThemeSel").value = mode;
  if (lastData) {
    drawLineChart("tpChart", lastData.throughput_series, "decode_tps", "#38bdf8", 100, "tok/s");
    drawLineChart("pwrChart", lastData.throughput_series, "power_w", "#fbbf24", 100, "W");
  }
}

function setThemeMode(mode) {
  const val = (mode === "light" || mode === "dark") ? mode : "system";
  try { localStorage.setItem("colab_panel_theme", val); } catch (_) {}
  applyTheme(val);
}

themeMedia.addEventListener("change", () => {
  let saved = "system";
  try { saved = localStorage.getItem("colab_panel_theme") || "system"; } catch (_) {}
  if (saved === "system") applyTheme("system");
});

(function initTheme() {
  let saved = "system";
  try { saved = localStorage.getItem("colab_panel_theme") || "system"; } catch (_) {}
  applyTheme(saved);
})();

function fmtUptime(sec) {
  if (sec == null) return "--";
  const h = Math.floor(sec / 3600), m = Math.floor((sec % 3600) / 60), s = sec % 60;
  return (h ? h + "h " : "") + m + "m " + s + "s";
}

function stopStream() {
  if (es) { es.close(); es = null; }
}

function startStream() {
  stopStream();
  if (paused) return;
  $("streamStat").textContent = "连接中...";
  es = new EventSource("/api/panel/stream?interval=" + (intervalMs / 1000).toFixed(1));
  es.onopen = () => {
    $("liveDot").style.background = "var(--ok)";
    $("streamStat").textContent = "SSE 实时流";
  };
  es.onmessage = (ev) => {
    if (paused) return;
    try { applySnapshot(JSON.parse(ev.data)); } catch (_) {}
  };
  es.onerror = () => {
    if (paused) return;
    $("liveDot").style.background = "var(--warn)";
    $("streamStat").textContent = "重连中...";
  };
}

function setIntervalSec(ms) {
  intervalMs = Number(ms) || 1500;
  if (!paused) startStream();
}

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
  stopStream();
  await fetch("/api/panel/logout", { method: "POST" });
  $("appView").classList.add("hide");
  $("loginView").classList.remove("hide");
}

function togglePause() {
  paused = !paused;
  $("pauseBtn").textContent = paused ? "恢复" : "暂停";
  $("liveDot").style.background = paused ? "var(--warn)" : "var(--ok)";
  if (paused) {
    stopStream();
    $("streamStat").textContent = "已暂停";
  } else {
    startStream();
  }
}

function switchTab(t) {
  activeTab = t;
  $("tabLog").classList.toggle("on", t === "log");
  $("tabProm").classList.toggle("on", t === "prom");
  renderBottom();
}

function renderBottom() {
  if (!lastData) return;
  const q = ($("logFilter").value || "").trim().toLowerCase();
  const src = activeTab === "log" ? (lastData.logs || []) : (lastData.prom_metrics?.raw || []);
  const filtered = q ? src.filter(l => l.toLowerCase().includes(q)) : src;
  const box = $("logBox");
  box.textContent = filtered.join("\\n");
  if (activeTab === "log" && !q) box.scrollTop = box.scrollHeight;
}

function drawLineChart(svgId, series, key, color, maxFloor, unit) {
  const svg = $(svgId);
  if (!series || series.length === 0) { svg.innerHTML = ""; return 0; }
  const cs = getComputedStyle(document.documentElement);
  const gridCol = (cs.getPropertyValue("--grid") || "#1e293b").trim();
  const mutCol = (cs.getPropertyValue("--mut") || "#64748b").trim();
  const vals = series.map(s => Number(s[key] || 0));
  const maxV = Math.max(maxFloor, ...vals);
  const w = 640, h = 140, padL = 42, padR = 10, padT = 10, padB = 18;
  const grid = [0, 0.5, 1].map(f => {
    const y = padT + (1 - f) * (h - padT - padB);
    const v = Math.round(maxV * f);
    return '<line x1="' + padL + '" y1="' + y + '" x2="' + (w - padR) + '" y2="' + y + '" stroke="' + gridCol + '" stroke-width="1"/>' +
           '<text x="4" y="' + (y + 4) + '" fill="' + mutCol + '" font-size="10">' + v + '</text>';
  }).join("");
  const pts = vals.map((v, i) => {
    const x = padL + (i / Math.max(1, vals.length - 1)) * (w - padL - padR);
    const y = padT + (1 - v / maxV) * (h - padT - padB);
    return x.toFixed(1) + "," + y.toFixed(1);
  }).join(" ");
  svg.innerHTML = grid + '<polyline fill="none" stroke="' + color + '" stroke-width="2.2" points="' + pts + '"/>';
  return Math.max(...vals);
}

async function runQuickTest() {
  const btn = $("benchBtn");
  btn.disabled = true; btn.textContent = "测速中...";
  $("testRes").textContent = "正在通过面板管理接口发送测试请求...";
  const t0 = performance.now();
  try {
    const r = await fetch("/api/panel/quick-test", { method: "POST" });
    const d = await r.json();
    if (!r.ok) throw new Error(d?.error?.message || d?.error || ("HTTP " + r.status));
    const dt = ((performance.now() - t0) / 1000).toFixed(2);
    const tok = d?.usage?.completion_tokens || 0;
    $("testRes").textContent = "实测完成: " + tok + " tok / " + dt + "s (" + (tok / Number(dt)).toFixed(1) + " tok/s)";
    await refresh();
  } catch (e) {
    $("testRes").textContent = "测速失败: " + e.message;
  } finally {
    btn.disabled = false; btn.textContent = "一键测速";
  }
}

async function refresh() {
  if (paused) return;
  const r = await fetch("/api/panel/snapshot", { cache: "no-store" });
  if (r.status === 401) {
    stopStream();
    $("appView").classList.add("hide");
    $("loginView").classList.remove("hide");
    return;
  }
  applySnapshot(await r.json());
}

function applySnapshot(d) {
  lastData = d;
  const g = d.prom_metrics?.gauges || {};

  $("mAlias").textContent = d.engine?.model_alias || "Qwen4-35B-A3B";
  const hfEl = $("mHfLink");
  if (hfEl) {
    if (d.engine?.model_hf_url) {
      hfEl.href = d.engine.model_hf_url;
      hfEl.textContent = "HF: " + (d.engine.model_repo || "Hugging Face") + " ↗";
      hfEl.style.display = "inline-flex";
    } else {
      hfEl.style.display = "none";
    }
  }
  $("mEngine").textContent = d.engine?.engine || "infernix";
  const an = d.analytics || {};
  const mi = an.model_info || {};
  $("mSpecBadge").textContent = (mi.kv ? "KV " + mi.kv : "KV --") + (mi.speculative_backend ? " · " + mi.speculative_backend : "");
  const running = g.infernix_requests_running ?? (d.active_requests?.length || 0);
  const maxConc = g.infernix_max_concurrency ?? 8;
  $("mConc").textContent = running + " / " + maxConc + " 并发";
  $("mUptime").textContent = "运行 " + fmtUptime(d.uptime_sec);

  if (d.gpu) {
    const pct = ((d.gpu.mem_used_mib / d.gpu.mem_total_mib) * 100).toFixed(1);
    $("gpuMem").textContent = (d.gpu.mem_used_mib / 1024).toFixed(1) + " / " + (d.gpu.mem_total_mib / 1024).toFixed(1) + " GiB";
    $("gpuPct").textContent = pct + "%";
    $("gpuBar").style.width = pct + "%";
    $("gpuTemp").textContent = d.gpu.temp_c + "°C · " + d.gpu.power_w + "/" + d.gpu.power_limit_w + "W";
    $("gpuSub").textContent = d.gpu.name + " · GPU " + d.gpu.util_gpu + "% · MemBW " + d.gpu.util_mem + "% · SM " + d.gpu.clock_mhz + "MHz";
  }

  const reqs = d.recent_requests || [];
  const sm = d.summary || {};
  const kv = an.kv || {};
  const kn = an.kernels || {};
  const sp = an.spec || {};
  const pp = an.pipeline || {};
  const lt = an.latency || {};
  const cs = an.constraint || {};
  const peakDec = Number(sm.peak_decode_tps || 0);
  $("peakTag").textContent = "峰值 " + peakDec + " tok/s";
  if (reqs.length > 0) {
    const latest = reqs[0];
    const decNum = parseFloat(String(latest.decode || "0")) || 0;
    const decRatio = peakDec > 0 ? Math.min(100, (decNum / peakDec) * 100).toFixed(0) : 0;
    $("lastSpeed").textContent = latest.decode || "--";
    $("decPct").textContent = peakDec > 0 ? decRatio + "% 峰值" : "--";
    $("decBar").style.width = decRatio + "%";
    $("lastSub").textContent = "TTFT " + (latest.ttft || "-") + " · Prefill " + (latest.prefill || "-") + " · 均 Decode " + (kn.decode_eff_tps || 0) + " tok/s";
  } else {
    $("decPct").textContent = "--";
    $("decBar").style.width = "0%";
    $("lastSub").textContent = "引擎均 Decode " + (kn.decode_eff_tps || 0) + " · Prefill " + (kn.prefill_eff_tps || 0) + " tok/s";
  }

  $("cacheAvgTag").textContent = "全局 Cache " + (kv.global_cache_hit_pct ?? sm.avg_cache_pct ?? 0) + "%";
  if (kv.kv_capacity_pages) {
    $("ctxInfo").textContent = kv.kv_used_pages.toLocaleString() + " / " + kv.kv_capacity_pages.toLocaleString() + " pages";
    $("kvPct").textContent = kv.kv_used_pct + "%";
    $("kvBar").style.width = kv.kv_used_pct + "%";
  } else {
    $("ctxInfo").textContent = d.engine?.ctx_capacity ? d.engine.ctx_capacity.split(" ")[0] + " tok" : "1,049,088 tok";
    $("kvPct").textContent = "--";
  }
  $("ctxSub").textContent = "RAM Context " + (kv.host_ctx_used_gib ?? 0) + " / " + (kv.host_ctx_cap_gib ?? 0) + " GiB (" + (kv.host_ctx_pct ?? 0) + "%) · Blocks " + (kv.prefix_blocks ?? 0) + " · 快照 " + (kv.prefix_snapshots ?? 0);

  if (d.host) {
    const rpct = ((d.host.used_gib / d.host.total_gib) * 100).toFixed(1);
    $("ramInfo").textContent = d.host.used_gib + " / " + d.host.total_gib + " GiB";
    $("ramPct").textContent = rpct + "%";
    $("ramBar").style.width = rpct + "%";
    $("cpuTag").textContent = d.host.cpu_count + " vCPU · 负载 " + (d.host.loadavg?.[0] ?? "-");
    $("hostSub").textContent = "磁盘已用 " + d.host.disk_used_gib + " / " + d.host.disk_total_gib + " GiB (剩余 " + d.host.disk_free_gib + " GiB)";
  }

  renderLoopStatus(d);
  renderLiveTips(d);

  const fmtMs = (v) => {
    if (v == null) return "--";
    const n = Number(v);
    return n >= 1000 ? (n / 1000).toFixed(2) + " s" : n.toFixed(1) + " ms";
  };
  const comp = pp.completed ?? sm.total_requests ?? 0;
  $("sReqs").textContent = comp.toLocaleString();
  $("dReqs").textContent = "取消 " + (pp.cancelled ?? 0) + " · 失败 " + ((pp.failed ?? 0) + (pp.rejected ?? 0));
  $("sCacheHit").textContent = (kv.global_cache_hit_pct ?? sm.avg_cache_pct ?? 0) + "%";
  $("dCacheHit").textContent = "命中 " + ((kv.prompt_tokens_cached_total || 0).toLocaleString()) + " tok";
  $("sAvgDec").textContent = (kn.decode_eff_tps || sm.avg_decode_tps || 0) + " tok/s";
  $("dAvgDec").textContent = "步均产出 " + (kv.tokens_per_decode_round || 0) + " tok · Prefill " + (kn.prefill_eff_tps || 0);
  $("sAvgTtft").textContent = fmtMs(lt.ttft?.avg_ms ?? sm.avg_ttft_ms);
  $("dAvgTtft").textContent = "P50 " + fmtMs(lt.ttft?.p50_ms) + " · P95 " + fmtMs(lt.ttft?.p95_ms);
  $("sDurPct").textContent = fmtMs(lt.duration?.p50_ms);
  $("dDurPct").textContent = "均值 " + fmtMs(lt.duration?.avg_ms) + " · P95 " + fmtMs(lt.duration?.p95_ms);
  $("sAvgDf").textContent = (sp.accept_pct ?? sm.avg_dflash_pct ?? 0) + "%";
  $("dAvgDf").textContent = (sp.accepted_tokens ?? 0).toLocaleString() + " / " + (sp.draft_tokens ?? 0).toLocaleString() + " tok";
  $("sTotIn").textContent = (kv.prompt_tokens_total ?? sm.total_prompt_tokens ?? 0).toLocaleString();
  $("dTotIn").textContent = "实算 Prefill " + (kv.prefill_tokens_total ?? 0).toLocaleString();
  $("sTotOut").textContent = (kv.generation_tokens_total ?? sm.total_output_tokens ?? 0).toLocaleString();
  $("dTotOut").textContent = "Decode " + (kv.decode_rounds_total ?? 0).toLocaleString() + " 步";

  const latRows = [
    ["TTFT 首字", lt.ttft],
    ["端到端耗时", lt.duration],
    ["队列等待", lt.queue],
    ["最大输出卡顿", lt.pause],
  ];
  $("latBody").innerHTML = latRows.map(([label, s]) => (
    "<tr><td>" + label + "</td><td>" + fmtMs(s?.avg_ms) + "</td><td>" + fmtMs(s?.p50_ms) + "</td><td class='warn'>" + fmtMs(s?.p95_ms) + "</td><td>" + fmtMs(s?.p99_ms) + "</td></tr>"
  )).join("");
  const recTot = (pp.preemptions ?? 0) + (pp.no_progress_recoveries ?? 0) + (pp.device_mem_recoveries ?? 0);
  $("pipeHealth").textContent = recTot === 0 && (pp.response_failures ?? 0) <= 1 ? "健康" : "异常 " + recTot;
  $("pipePills").innerHTML = [
    ["Running", pp.running ?? 0],
    ["Waiting", pp.waiting ?? 0],
    ["Prefill", pp.prefilling ?? 0],
    ["DecodeReady", pp.decode_ready ?? 0],
    ["Paused", pp.paused ?? 0],
    ["Slots", (pp.state_used_slots ?? 0) + "/" + (pp.state_cap_slots ?? 8)],
    ["Preempt", pp.preemptions ?? 0],
    ["Recover", (pp.no_progress_recoveries ?? 0) + "/" + (pp.device_mem_recoveries ?? 0)],
  ].map(([k, v]) => "<span class='pill'>" + k + ": <b>" + v + "</b></span>").join("");

  const batches = an.batches || [];
  const sumBatch = batches.reduce((acc, b) => acc + b.rounds, 0);
  $("batchTot").textContent = "总计 " + sumBatch.toLocaleString() + " 步";
  $("batchBox").innerHTML = batches.length ? batches.map(b => (
    "<div class='batch-row'><span>B" + b.batch + "</span><div class='batch-bar'><div style='width:" + Math.max(2, b.pct) + "%'></div></div><span class='batch-meta'>" + b.pct + "% · " + b.avg_ms + "ms (max " + b.max_ms + ")</span></div>"
  )).join("") : "暂无 Batch 数据";

  $("specTag").textContent = "Win=" + (sp.draft_window ?? 7) + " · Hit=" + (cs.cache_hit_pct ?? 0) + "%";
  const fmtTps = (v) => { const n = Number(v || 0); return n >= 10000 ? (n / 1000).toFixed(1) + "k" : n; };
  const kRows = [
    ["Prefill 内核", (kn.prefill_execs ?? 0).toLocaleString() + " 次", (kn.prefill_avg_ms ?? 0) + " ms", "峰 " + (kn.prefill_max_ms ?? 0) + "ms · " + fmtTps(kn.prefill_eff_tps) + " tok/s"],
    ["Decode 内核", (kn.decode_execs ?? 0).toLocaleString() + " 次", (kn.decode_avg_ms ?? 0) + " ms", "峰 " + (kn.decode_max_ms ?? 0) + "ms · " + fmtTps(kn.decode_eff_tps) + " tok/s"],
    ["DFlash2 投机", (sp.rounds ?? 0).toLocaleString() + " 轮", (sp.accept_pct ?? 0) + "%", "Fallback " + (sp.fallback_steps ?? 0).toLocaleString() + " 步"],
    ["Host Context", "写 " + (kv.host_ctx_write_gib ?? 0) + " GiB", "命中 " + (kv.prefix_snapshot_hits ?? 0) + " 次", "恢复 " + (kv.host_ctx_restore_gib ?? 0) + " GiB"],
    ["约束 / 工具", ((cs.cache_hit ?? 0) + (cs.cache_built ?? 0)) + " 次", (cs.cache_hit_pct ?? 0) + "%", "中断 " + (cs.interrupted ?? 0) + " · Mask " + (cs.mask_upload_mib ?? 0) + " MiB"],
    ["宿主机调度", (kn.host_submit_sec ?? 0) + " s", "bd " + (kn.host_boundary_ms ?? 0) + "ms", "wait " + (kn.device_wait_ms ?? 0) + " ms"],
  ];
  $("kernelBody").innerHTML = kRows.map(([m, a, b, c]) => (
    "<tr><td>" + m + "</td><td>" + a + "</td><td class='acc'>" + b + "</td><td>" + c + "</td></tr>"
  )).join("");

  const tpPeak = drawLineChart("tpChart", d.throughput_series, "decode_tps", "#38bdf8", 100, "tok/s");
  $("tpPeak").textContent = "窗口峰值 " + tpPeak.toFixed(1) + " tok/s";
  const pwrPeak = drawLineChart("pwrChart", d.throughput_series, "power_w", "#fbbf24", 100, "W");
  $("pwrPeak").textContent = "峰值功耗 " + pwrPeak.toFixed(0) + " W";

  $("reqBody").innerHTML = reqs.map(x => (
    "<tr><td>#" + x.id + "</td><td>" + x.time + "</td><td class='acc'>" + escHtml(x.key_alias || "-") + "</td><td>" + x.protocol + "</td><td>" + (x.finish || "-") + "</td><td>" + (x.prompt || "-") + "</td><td>" + (x.cache || "-") + "</td><td>" + (x.output || "-") + "</td><td>" + (x.ttft || "-") + "</td><td>" + (x.total || "-") + "</td><td>" + (x.prefill || "-") + "</td><td class='ok'>" + (x.decode || "-") + "</td><td>" + (x.dflash2 || "-") + "</td><td>" + (x.thinking || "-") + "</td></tr>"
  )).join("");

  renderBottom();
}

async function initApp() {
  $("loginView").classList.add("hide");
  $("appView").classList.remove("hide");
  await refresh();
  startStream();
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


MANAGER_HTML = """<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Endpoint API Keys 管理 · Colab LLM</title>
<style>
  :root, :root[data-theme="dark"] {
    --bg:#090d14; --card:#111824; --card2:#161f2e; --bd:#223047;
    --tx:#e6edf7; --mut:#8b9bb4; --acc:#38bdf8; --ok:#34d399; --warn:#fbbf24; --err:#f87171; --purp:#a78bfa;
    --input-bg:#090d14; --badge-bg:#102a43; --badge-bd:#1e4976;
    --badge-ok-bg:#064e3b; --badge-ok-bd:#047857;
    --badge-purp-bg:#2e1065; --badge-purp-bd:#5b21b6;
    --shadow:0 2px 10px rgba(0,0,0,.32);
  }
  :root[data-theme="light"] {
    --bg:#f4f7fb; --card:#ffffff; --card2:#f8fafc; --bd:#dbe3ef;
    --tx:#0f172a; --mut:#64748b; --acc:#0284c7; --ok:#059669; --warn:#d97706; --err:#dc2626; --purp:#7c3aed;
    --input-bg:#ffffff; --badge-bg:#e0f2fe; --badge-bd:#bae6fd;
    --badge-ok-bg:#d1fae5; --badge-ok-bd:#a7f3d0;
    --badge-purp-bg:#ede9fe; --badge-purp-bd:#ddd6fe;
    --shadow:0 1px 4px rgba(15,23,42,.06);
  }
  * { box-sizing:border-box; }
  body { margin:0; font-family:ui-sans-serif,system-ui,-apple-system,Segoe UI,Roboto,sans-serif; font-variant-numeric:tabular-nums; background:var(--bg); color:var(--tx); transition:background .2s,color .2s; }
  .wrap { max-width:1240px; margin:0 auto; padding:20px; }
  .top { display:flex; justify-content:space-between; align-items:center; gap:12px; flex-wrap:wrap; margin-bottom:16px; }
  .title { font-size:19px; font-weight:700; display:flex; align-items:center; gap:8px; flex-wrap:wrap; }
  .badge { font-size:11.5px; padding:3px 9px; border-radius:999px; background:var(--badge-bg); color:var(--acc); border:1px solid var(--badge-bd); }
  .badge-ok { background:var(--badge-ok-bg); color:var(--ok); border-color:var(--badge-ok-bd); }
  .badge-purp { background:var(--badge-purp-bg); color:var(--purp); border-color:var(--badge-purp-bd); }
  .badge-err { background:rgba(248,113,113,.14); color:var(--err); border-color:rgba(248,113,113,.35); }
  .btn, select, input[type=text] { background:var(--card2); color:var(--tx); border:1px solid var(--bd); padding:7px 12px; border-radius:8px; font-size:12.5px; }
  .btn { cursor:pointer; display:inline-flex; align-items:center; gap:5px; }
  .btn:hover { border-color:var(--acc); }
  .btn-pri { background:#0284c7; border-color:#0284c7; color:#fff; }
  .btn-sm { padding:4px 9px; font-size:11.5px; border-radius:6px; }
  .btn-danger { color:var(--err); border-color:rgba(248,113,113,.35); }
  .card { background:var(--card); border:1px solid var(--bd); border-radius:12px; padding:16px 18px; box-shadow:var(--shadow); margin-bottom:14px; }
  .card-hdr { display:flex; justify-content:space-between; align-items:center; gap:10px; flex-wrap:wrap; margin-bottom:10px; }
  .card-title { font-size:14px; font-weight:700; display:flex; align-items:center; gap:8px; flex-wrap:wrap; }
  .sub { color:var(--mut); font-size:12px; line-height:1.5; }
  .key-form { display:flex; gap:10px; flex-wrap:wrap; align-items:center; margin-top:10px; }
  .key-form input[type=text] { min-width:220px; flex:1; background:var(--input-bg); }
  .key-code { font-family:ui-monospace,SFMono-Regular,Consolas,monospace; font-size:12px; background:var(--card2); border:1px solid var(--bd); border-radius:6px; padding:3px 8px; }
  .scroll { overflow:auto; max-height:420px; }
  table { width:100%; border-collapse:collapse; font-size:12.5px; }
  th, td { text-align:left; padding:9px 10px; border-bottom:1px solid var(--bd); white-space:nowrap; }
  th { color:var(--mut); font-weight:600; position:sticky; top:0; background:var(--card); }
  .ops { display:flex; gap:6px; flex-wrap:wrap; }
  .login-box { max-width:400px; margin:12vh auto; background:var(--card); border:1px solid var(--bd); border-radius:14px; padding:26px; }
  input[type=password] { width:100%; padding:10px 12px; border-radius:8px; border:1px solid var(--bd); background:var(--input-bg); color:var(--tx); font-size:14px; margin:12px 0; }
  .hide { display:none !important; }
  .ok { color:var(--ok); } .warn { color:var(--warn); } .err { color:var(--err); } .acc { color:var(--acc); }
</style>
</head>
<body>
<div id="loginView" class="login-box hide">
  <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;margin-bottom:6px;">
    <div style="font-size:18px;font-weight:700;">Endpoint API Keys 管理</div>
    <select id="loginThemeSel" onchange="setThemeMode(this.value)" title="主题模式">
      <option value="system">跟随系统</option>
      <option value="light">亮色</option>
      <option value="dark">暗色</option>
    </select>
  </div>
  <div class="sub">请输入 Panel Admin Key 登录独立管理页面（Admin Key 严格禁止访问 /v1/*）</div>
  <input id="tokInput" type="password" placeholder="sk-colab-..." onkeydown="if(event.key==='Enter')doLogin()">
  <button class="btn btn-pri" style="width:100%;justify-content:center;padding:10px;" onclick="doLogin()">登录 Manager</button>
  <div id="loginErr" class="sub err" style="margin-top:8px;"></div>
  <div style="margin-top:14px;text-align:center;font-size:12px;"><a href="https://github.com/luodaoyi/Colab-qwen4-35b-a3b" target="_blank" rel="noopener noreferrer" style="color:var(--mut);text-decoration:none;">GitHub: luodaoyi/Colab-qwen4-35b-a3b</a></div>
</div>

<div id="appView" class="wrap hide">
  <div class="top">
    <div class="title">
      <span>Endpoint API Keys Manager</span>
      <span class="badge badge-purp">Panel Admin Key 已隔离，禁止访问 /v1/*</span>
      <span id="epKeyCount" class="badge">0 启用 / 0 总计</span>
    </div>
    <div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap;">
      <select id="themeSel" onchange="setThemeMode(this.value)" title="主题模式">
        <option value="system">跟随系统</option>
        <option value="light">亮色</option>
        <option value="dark">暗色</option>
      </select>
      <button class="btn" onclick="loadAll()">刷新</button>
      <button class="btn" onclick="copyEndpointKeysConfig()">复制配置 JSON</button>
      <a class="btn" href="https://github.com/luodaoyi/Colab-qwen4-35b-a3b" target="_blank" rel="noopener noreferrer" style="text-decoration:none;border-color:var(--acc);color:var(--acc);">↗ GitHub 仓库</a>
      <a class="btn" href="/" style="text-decoration:none;">← 返回监控台</a>
      <button class="btn" onclick="doLogout()">退出</button>
    </div>
  </div>

  <div class="card" style="padding:11px 16px;">
    <div style="display:flex;align-items:center;justify-content:space-between;gap:10px;flex-wrap:wrap;font-size:12.5px;">
      <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">
        <span class="sub">当前模型:</span>
        <strong id="mgrModelAlias">--</strong>
        <a id="mgrHfLink" class="badge" href="#" target="_blank" rel="noopener noreferrer" style="text-decoration:none;display:none;">HF --</a>
        <a id="mgrLoopLink" class="badge badge-purp" href="#" target="_blank" rel="noopener noreferrer" style="text-decoration:none;display:none;">Loop --</a>
      </div>
      <a href="https://github.com/luodaoyi/Colab-qwen4-35b-a3b" target="_blank" rel="noopener noreferrer" style="color:var(--acc);text-decoration:none;font-size:12px;">GitHub: luodaoyi/Colab-qwen4-35b-a3b ↗</a>
    </div>
  </div>

  <div class="card">
    <div class="card-hdr">
      <div class="card-title">新增 Endpoint API Key</div>
      <span id="epKeyMsg" class="sub"></span>
    </div>
    <div class="sub">为不同客户端（如 <b>claude-code</b>、<b>cherry-studio</b>、<b>测试账号</b>）创建独立 Key 并设置别名；主监控台推理明细与右下角 Tips 会实时显示该别名。实例重启后如需永久保留，请在本机执行 <code>node launcher.mjs sync-keys</code>。</div>
    <div class="key-form">
      <input id="newKeyName" type="text" placeholder="Key 别名（必填，如 claude-code / cherry-studio）" maxlength="64" onkeydown="if(event.key==='Enter')createEndpointKey()">
      <input id="newKeyVal" type="text" placeholder="可选自定义 Key（留空自动生成 sk-ep-...）" onkeydown="if(event.key==='Enter')createEndpointKey()">
      <button class="btn btn-pri" onclick="createEndpointKey()">+ 新增 Key</button>
    </div>
  </div>

  <div class="card">
    <div class="card-hdr">
      <div class="card-title">已配置的 Endpoint Keys</div>
      <span class="sub">修改别名、启用/禁用、轮换与删除均立即生效，无需重启模型</span>
    </div>
    <div class="scroll">
      <table>
        <thead><tr><th>别名</th><th>Endpoint Key</th><th>状态</th><th>调用次数</th><th>最近调用</th><th>创建时间</th><th>操作</th></tr></thead>
        <tbody id="epKeysBody"><tr><td colspan="7" class="sub">加载中...</td></tr></tbody>
      </table>
    </div>
  </div>

  <div class="card">
    <div class="card-hdr">
      <div class="card-title">最近 Endpoint 访问日志（按 Key 别名）</div>
      <span id="accLogCount" class="badge">0 条</span>
    </div>
    <div class="scroll" style="max-height:300px;">
      <table>
        <thead><tr><th>时间</th><th>Key 别名</th><th>请求路径</th><th>状态</th><th>耗时</th></tr></thead>
        <tbody id="accLogsBody"><tr><td colspan="5" class="sub">暂无访问记录</td></tr></tbody>
      </table>
    </div>
  </div>
</div>

<script>
const $ = (id) => document.getElementById(id);
let endpointKeys = [];
const themeMedia = window.matchMedia("(prefers-color-scheme: dark)");

function escHtml(s) {
  const q = String.fromCharCode(34);
  return String(s ?? "").replace(/[&<>"]/g, (c) => (c === q ? "&quot;" : ({"&":"&amp;","<":"&lt;",">":"&gt;"}[c] || c)));
}

function applyTheme(mode) {
  const resolved = mode === "system" ? (themeMedia.matches ? "dark" : "light") : mode;
  document.documentElement.setAttribute("data-theme", resolved);
  if ($("themeSel")) $("themeSel").value = mode;
  if ($("loginThemeSel")) $("loginThemeSel").value = mode;
}

function setThemeMode(mode) {
  const val = (mode === "light" || mode === "dark") ? mode : "system";
  try { localStorage.setItem("colab_panel_theme", val); } catch (_) {}
  applyTheme(val);
}

themeMedia.addEventListener("change", () => {
  let saved = "system";
  try { saved = localStorage.getItem("colab_panel_theme") || "system"; } catch (_) {}
  if (saved === "system") applyTheme("system");
});

(function initTheme() {
  let saved = "system";
  try { saved = localStorage.getItem("colab_panel_theme") || "system"; } catch (_) {}
  applyTheme(saved);
})();

function setMsg(msg, isErr) {
  const el = $("epKeyMsg");
  if (!el) return;
  el.textContent = msg || "";
  el.className = "sub " + (isErr ? "err" : "ok");
}

function fmtUtc(ts) {
  if (!ts) return "--";
  return String(ts).replace("T", " ").replace("Z", "");
}

function renderKeys() {
  const body = $("epKeysBody"), cnt = $("epKeyCount");
  if (!body || !cnt) return;
  const enabledCnt = endpointKeys.filter((x) => x.enabled).length;
  cnt.textContent = enabledCnt + " 启用 / " + endpointKeys.length + " 总计";
  if (!endpointKeys.length) {
    body.innerHTML = '<tr><td colspan="7" class="warn">暂无 Endpoint Key：当前 /v1/* 接口会拒绝所有请求（含 Panel Admin Key）。请先在上方新增 Key。</td></tr>';
    return;
  }
  body.innerHTML = endpointKeys.map((k) => {
    const qId = JSON.stringify(k.id).replace(/"/g, "&quot;");
    const stBadge = k.enabled ? '<span class="badge badge-ok">启用</span>' : '<span class="badge badge-err">禁用</span>';
    return "<tr>" +
      "<td><strong>" + escHtml(k.name) + "</strong></td>" +
      '<td><span class="key-code">' + escHtml(k.key) + '</span> ' +
        '<button class="btn btn-sm" onclick="copyEndpointKey(' + qId + ')">复制</button></td>' +
      "<td>" + stBadge + "</td>" +
      "<td>" + (k.request_count || 0) + " 次</td>" +
      "<td>" + escHtml(fmtUtc(k.last_used_at)) + "</td>" +
      "<td>" + escHtml(fmtUtc(k.created_at)) + "</td>" +
      '<td class="ops">' +
        '<button class="btn btn-sm" onclick="renameEndpointKey(' + qId + ')">改别名</button>' +
        '<button class="btn btn-sm" onclick="rotateEndpointKey(' + qId + ')">轮换</button>' +
        '<button class="btn btn-sm" onclick="toggleEndpointKey(' + qId + "," + (!k.enabled) + ')">' + (k.enabled ? "禁用" : "启用") + "</button>" +
        '<button class="btn btn-sm btn-danger" onclick="deleteEndpointKey(' + qId + ')">删除</button>' +
      "</td>" +
    "</tr>";
  }).join("");
}

function renderAccessLogs(logs) {
  const body = $("accLogsBody"), cnt = $("accLogCount");
  if (!body || !cnt) return;
  const list = Array.isArray(logs) ? logs : [];
  cnt.textContent = list.length + " 条";
  if (!list.length) {
    body.innerHTML = '<tr><td colspan="5" class="sub">暂无 Endpoint 访问记录</td></tr>';
    return;
  }
  body.innerHTML = list.map((x) => {
    const st = Number(x.status || 200);
    const stCls = st >= 400 ? "err" : "ok";
    return "<tr>" +
      "<td>" + escHtml(x.finished_hms || x.started_hms || "--") + "</td>" +
      '<td class="acc"><strong>' + escHtml(x.key_alias || "-") + "</strong></td>" +
      "<td><code>" + escHtml(x.path || "") + "</code></td>" +
      '<td class="' + stCls + '">' + st + "</td>" +
      "<td>" + (x.duration_ms != null ? (x.duration_ms + " ms") : "--") + "</td>" +
    "</tr>";
  }).join("");
}

async function loadAll() {
  const [rk, rs] = await Promise.all([
    fetch("/api/panel/keys", { cache: "no-store" }),
    fetch("/api/panel/snapshot", { cache: "no-store" })
  ]);
  if (rk.status === 401 || rs.status === 401) {
    $("appView").classList.add("hide");
    $("loginView").classList.remove("hide");
    return;
  }
  if (rk.ok) {
    const dk = await rk.json();
    endpointKeys = Array.isArray(dk.keys) ? dk.keys : [];
    renderKeys();
  }
  if (rs.ok) {
    const ds = await rs.json();
    if ($("mgrModelAlias")) $("mgrModelAlias").textContent = ds.engine?.model_alias || "--";
    const hfEl = $("mgrHfLink");
    if (hfEl) {
      if (ds.engine?.model_hf_url) {
        hfEl.href = ds.engine.model_hf_url;
        hfEl.textContent = "HF 模型: " + (ds.engine.model_repo || "Hugging Face") + " ↗";
        hfEl.style.display = "inline-flex";
      } else {
        hfEl.style.display = "none";
      }
    }
    const lpEl = $("mgrLoopLink");
    if (lpEl) {
      if (ds.engine?.loop?.enabled && ds.engine?.loop_hf_url) {
        lpEl.href = ds.engine.loop_hf_url;
        lpEl.textContent = "HF Loop: " + (ds.engine.loop_repo || "Looped Adapter") + " ↗";
        lpEl.style.display = "inline-flex";
      } else {
        lpEl.style.display = "none";
      }
    }
    renderAccessLogs(ds.proxy_access_logs);
  }
}

async function createEndpointKey() {
  const nameEl = $("newKeyName"), valEl = $("newKeyVal");
  const name = (nameEl?.value || "").trim();
  const key = (valEl?.value || "").trim();
  if (!name) { setMsg("请填写 Key 别名", true); return; }
  setMsg("创建中...", false);
  const r = await fetch("/api/panel/keys", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ name, key: key || undefined })
  });
  const d = await r.json();
  if (!r.ok || !d.ok) { setMsg(d.error || ("HTTP " + r.status), true); return; }
  if (nameEl) nameEl.value = "";
  if (valEl) valEl.value = "";
  setMsg("已创建 Key: " + (d.item?.name || ""), false);
  await loadAll();
}

async function renameEndpointKey(id) {
  const cur = endpointKeys.find((x) => x.id === id);
  const nextName = window.prompt("输入新的 Key 别名:", cur?.name || "");
  if (nextName === null) return;
  const trimmed = nextName.trim();
  if (!trimmed) { setMsg("别名不能为空", true); return; }
  const r = await fetch("/api/panel/keys/" + encodeURIComponent(id), {
    method: "PATCH",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ name: trimmed })
  });
  const d = await r.json();
  if (!r.ok || !d.ok) { setMsg(d.error || ("HTTP " + r.status), true); return; }
  setMsg("已更新别名", false);
  await loadAll();
}

async function rotateEndpointKey(id) {
  if (!window.confirm("确定轮换该 Endpoint Key？轮换后旧密钥立即失效。")) return;
  const r = await fetch("/api/panel/keys/" + encodeURIComponent(id), {
    method: "PATCH",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ rotate: true })
  });
  const d = await r.json();
  if (!r.ok || !d.ok) { setMsg(d.error || ("HTTP " + r.status), true); return; }
  setMsg("密钥已轮换并立即生效", false);
  await loadAll();
}

async function toggleEndpointKey(id, enabled) {
  const r = await fetch("/api/panel/keys/" + encodeURIComponent(id), {
    method: "PATCH",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ enabled: !!enabled })
  });
  const d = await r.json();
  if (!r.ok || !d.ok) { setMsg(d.error || ("HTTP " + r.status), true); return; }
  setMsg(enabled ? "已启用 Key" : "已禁用 Key", false);
  await loadAll();
}

async function deleteEndpointKey(id) {
  const cur = endpointKeys.find((x) => x.id === id);
  if (!window.confirm("确定删除 Endpoint Key [" + (cur?.name || id) + "]？删除后立即失效。")) return;
  const r = await fetch("/api/panel/keys/" + encodeURIComponent(id), { method: "DELETE" });
  const d = await r.json();
  if (!r.ok || !d.ok) { setMsg(d.error || ("HTTP " + r.status), true); return; }
  setMsg("已删除 Key", false);
  await loadAll();
}

async function copyEndpointKey(id) {
  const cur = endpointKeys.find((x) => x.id === id);
  if (!cur) return;
  try {
    await navigator.clipboard.writeText(cur.key);
    setMsg("已复制 Key: " + cur.name, false);
  } catch (_) {
    window.prompt("请手动复制 Endpoint Key:", cur.key);
  }
}

async function copyEndpointKeysConfig() {
  const payload = JSON.stringify({
    endpoint_keys: endpointKeys.map((k) => ({
      id: k.id,
      name: k.name,
      key: k.key,
      enabled: !!k.enabled,
      created_at: k.created_at
    }))
  }, null, 2);
  try {
    await navigator.clipboard.writeText(payload);
    setMsg("已复制 config.local.json 片段", false);
  } catch (_) {
    window.prompt("复制以下 JSON 到 config.local.json:", payload);
  }
}

async function doLogin() {
  $("loginErr").textContent = "";
  const r = await fetch("/api/panel/login", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ token: $("tokInput").value.trim() })
  });
  if (!r.ok) { $("loginErr").textContent = "Panel Admin Key 不正确"; return; }
  $("tokInput").value = "";
  initApp();
}

async function doLogout() {
  await fetch("/api/panel/logout", { method: "POST" });
  $("appView").classList.add("hide");
  $("loginView").classList.remove("hide");
}

async function initApp() {
  $("loginView").classList.add("hide");
  $("appView").classList.remove("hide");
  await loadAll();
}

(async () => {
  const r = await fetch("/api/panel/keys", { cache: "no-store" });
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
        has_unread_body = not getattr(self, "_body_consumed", False) and (
            int(self.headers.get("Content-Length") or 0) > 0
            or bool(self.headers.get("Transfer-Encoding"))
        )
        if has_unread_body:
            self.close_connection = True
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        if has_unread_body:
            self.send_header("Connection", "close")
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

    def _extract_request_key(self):
        auth = self.headers.get("Authorization") or ""
        if auth.lower().startswith("bearer "):
            tok = auth[7:].strip()
            if tok:
                return tok
        x_key = (self.headers.get("x-api-key") or "").strip()
        if x_key:
            return x_key
        return ""

    def _is_panel_authorized(self):
        if not API_KEY:
            return True
        tok = self._extract_request_key()
        if tok and hmac.compare_digest(tok, API_KEY):
            return True
        c_tok = self._cookie_token()
        if c_tok and SESSION_TOKEN and hmac.compare_digest(c_tok, SESSION_TOKEN):
            return True
        return False

    def _authenticate_endpoint(self):
        # Strictly forbid Panel Admin Key and Panel Session Cookies on /v1/* and /props.
        tok = self._extract_request_key()
        return KEY_STORE.authenticate(tok)

    def _read_json_body(self):
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length) if length > 0 else b"{}"
        self._body_consumed = True
        try:
            data = json.loads(raw.decode("utf-8"))
            return data if isinstance(data, dict) else {}
        except Exception:
            return {}

    def _forward(self):
        self._body_consumed = False
        raw_path = self.path.split("?", 1)[0] or "/"
        path_only = posixpath.normpath(raw_path)
        if not path_only.startswith("/"):
            path_only = "/" + path_only
        if self.command == "GET" and path_only == "/__proxy_health":
            self._send_json(200, {
                "ok": True, "proxy": "colab-effort-proxy", "admin_key_isolated": True,
                "backend_restarting": BACKEND_RESTARTING, "backend_restart_count": BACKEND_RESTART_COUNT,
            })
            return

        if path_only == "/metrics":
            self._send_json(403, {"error": {"code": 403, "message": "metrics disabled"}})
            return

        if self.command == "GET" and path_only in ("/", "/panel"):
            self._send_html(200, PANEL_HTML)
            return

        if self.command == "GET" and path_only in ("/manager", "/keys"):
            self._send_html(200, MANAGER_HTML)
            return

        if self.command == "POST" and path_only == "/api/panel/login":
            tok = str(self._read_json_body().get("token", "")).strip()
            if API_KEY and not (tok and hmac.compare_digest(tok, API_KEY)):
                self._send_json(401, {"ok": False, "error": "Panel Admin Key 无效"})
                return
            cookie_val = f"{SESSION_COOKIE_NAME}={SESSION_TOKEN}; HttpOnly; SameSite=Lax; Path=/; Max-Age=86400"
            self._send_json(200, {"ok": True}, [("Set-Cookie", cookie_val)])
            return

        if self.command == "POST" and path_only == "/api/panel/logout":
            cookie_val = f"{SESSION_COOKIE_NAME}=; HttpOnly; SameSite=Lax; Path=/; Max-Age=0"
            self._send_json(200, {"ok": True}, [("Set-Cookie", cookie_val)])
            return

        if path_only == "/api/panel/keys":
            if not self._is_panel_authorized():
                self._send_json(401, {"ok": False, "error": "Unauthorized"})
                return
            if self.command == "GET":
                self._send_json(200, {"ok": True, "keys": KEY_STORE.list_keys(), "admin_key_isolated": True})
                return
            if self.command == "POST":
                body = self._read_json_body()
                try:
                    item = KEY_STORE.create_key(
                        name=body.get("name", ""),
                        key=body.get("key"),
                        enabled=body.get("enabled", True),
                    )
                    self._send_json(201, {"ok": True, "item": item})
                except ValueError as exc:
                    self._send_json(400, {"ok": False, "error": str(exc)})
                return
            self._send_json(405, {"ok": False, "error": "Method not allowed"})
            return

        if path_only.startswith("/api/panel/keys/"):
            if not self._is_panel_authorized():
                self._send_json(401, {"ok": False, "error": "Unauthorized"})
                return
            key_id = path_only[len("/api/panel/keys/"):].strip("/")
            if not key_id or "/" in key_id:
                self._send_json(404, {"ok": False, "error": "Key not found"})
                return
            if self.command == "PATCH":
                body = self._read_json_body()
                try:
                    item = KEY_STORE.update_key(
                        key_id,
                        name=body.get("name") if "name" in body else None,
                        key=body.get("key") if "key" in body else None,
                        enabled=body.get("enabled") if "enabled" in body else None,
                        rotate=bool(body.get("rotate", False)),
                    )
                except ValueError as exc:
                    self._send_json(400, {"ok": False, "error": str(exc)})
                    return
                if item is None:
                    self._send_json(404, {"ok": False, "error": "Key not found"})
                    return
                self._send_json(200, {"ok": True, "item": item})
                return
            if self.command == "DELETE":
                if not KEY_STORE.delete_key(key_id):
                    self._send_json(404, {"ok": False, "error": "Key not found"})
                    return
                self._send_json(200, {"ok": True, "deleted": key_id})
                return
            self._send_json(405, {"ok": False, "error": "Method not allowed"})
            return

        if self.command == "POST" and path_only == "/api/panel/quick-test":
            if not self._is_panel_authorized():
                self._send_json(401, {"ok": False, "error": "Unauthorized"})
                return
            test_payload = json.dumps({
                "model": MODEL_ALIAS or BACKEND_MODEL or "Qwen4-35B-A3B",
                "messages": [{"role": "user", "content": "输出 1 到 30 的平方数 JSON 数组，不要多余解释。"}],
                "reasoning_effort": "low",
                "max_tokens": 512,
                "stream": False,
            }, ensure_ascii=False).encode("utf-8")
            norm_body = normalize_payload(test_payload, "/v1/chat/completions")
            trace_seq = REQUEST_TRACKER.begin("panel_quick_test", "面板测速", "/api/panel/quick-test")
            trace_status = 502
            conn = http.client.HTTPConnection("127.0.0.1", BACKEND_PORT, timeout=180)
            try:
                conn.request(
                    "POST",
                    "/v1/chat/completions",
                    body=norm_body,
                    headers={"Content-Type": "application/json", "Content-Length": str(len(norm_body))},
                )
                resp = conn.getresponse()
                trace_status = resp.status
                raw_resp = resp.read()
                rewritten = rewrite_response_json("/v1/chat/completions", raw_resp)
                self.send_response(resp.status, resp.reason)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(rewritten)))
                self.end_headers()
                if rewritten:
                    self.wfile.write(rewritten)
                    self.wfile.flush()
            except Exception as exc:
                self._send_json(502, {"ok": False, "error": str(exc)})
            finally:
                REQUEST_TRACKER.finish(trace_seq, trace_status)
                conn.close()
            return

        if self.command == "GET" and path_only == "/api/panel/snapshot":
            if not self._is_panel_authorized():
                self._send_json(401, {"ok": False, "error": "Unauthorized"})
                return
            self._send_json(200, collect_snapshot())
            return

        if self.command == "GET" and path_only == "/api/panel/stream":
            if not self._is_panel_authorized():
                self._send_json(401, {"ok": False, "error": "Unauthorized"})
                return
            qs = parse_qs(self.path.partition("?")[2])
            try:
                interval = float((qs.get("interval") or ["1.5"])[0])
            except Exception:
                interval = 1.5
            interval = max(0.5, min(10.0, interval))
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("X-Accel-Buffering", "no")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            try:
                while True:
                    payload = ("data: " + json.dumps(collect_snapshot(), ensure_ascii=False) + "\n\n").encode("utf-8")
                    self.wfile.write(f"{len(payload):x}\r\n".encode("ascii") + payload + b"\r\n")
                    self.wfile.flush()
                    time.sleep(interval)
            except (BrokenPipeError, ConnectionResetError, OSError):
                return

        auth_key = None
        if path_only == "/v1" or path_only.startswith("/v1/") or path_only == "/props":
            auth_key = self._authenticate_endpoint()
            if auth_key is None:
                self._send_json(401, {"error": {"code": 401, "message": "Invalid Endpoint API Key"}})
                return

        length = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(length) if length > 0 else b""
        self._body_consumed = True

        ctype = (self.headers.get("Content-Type") or "").lower()
        has_media = False
        if self.command == "POST" and path_only in TARGET_PATHS and "application/json" in ctype and body:
            body, has_media = normalize_payload_with_meta(body, path_only)

        fwd_headers = {}
        for k, v in self.headers.items():
            kl = k.lower()
            if kl in HOP_HEADERS or kl == "content-length":
                continue
            fwd_headers[k] = v
        if body or self.command in ("POST", "PUT", "PATCH"):
            fwd_headers["Content-Length"] = str(len(body))

        trace_seq = REQUEST_TRACKER.begin(auth_key["id"], auth_key["name"], path_only) if (auth_key and path_only in TARGET_PATHS) else 0
        trace_status = 502
        conn = http.client.HTTPConnection("127.0.0.1", BACKEND_PORT, timeout=600)
        try:
            with MEDIA_GATE.hold(has_media) if path_only in TARGET_PATHS else nullcontext():
                try:
                    conn.request(self.command, self.path, body=body if body else None, headers=fwd_headers)
                    resp = conn.getresponse()
                except (OSError, http.client.HTTPException):
                    trace_status = 503
                    self._send_json(503, {"error": {
                        "code": 503, "type": "backend_unavailable",
                        "message": "Inference backend is temporarily unavailable",
                    }})
                    return
                trace_status = resp.status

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
            REQUEST_TRACKER.finish(trace_seq, trace_status)
            conn.close()

    def do_GET(self):
        self._forward()

    def do_POST(self):
        self._forward()

    def do_OPTIONS(self):
        self._forward()

    def do_PATCH(self):
        self._forward()

    def do_DELETE(self):
        self._forward()


if __name__ == "__main__":
    if WATCHDOG_ENABLED and BACKEND_SPEC_PATH.exists():
        threading.Thread(target=backend_watchdog_loop, daemon=True).start()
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
    endpoint_keys: list[dict[str, Any]] | None = None,
    model_repo: str = "",
    loop_repo: str = "",
) -> subprocess.Popen[str]:
    PROXY_SCRIPT.write_text(PROXY_SOURCE, encoding="utf-8")
    PROXY_SCRIPT.chmod(0o755)
    log_f = open(PROXY_LOG, "w", encoding="utf-8")
    env = os.environ.copy()
    env["COLAB_PROXY_API_KEY"] = api_key
    env["COLAB_PROXY_ENGINE"] = engine
    env["COLAB_PROXY_MODEL_ALIAS"] = model_alias
    env["COLAB_PROXY_BACKEND_MODEL"] = backend_model
    env["COLAB_PROXY_MODEL_REPO"] = model_repo
    env["COLAB_PROXY_LOOP_REPO"] = loop_repo
    env["COLAB_PROXY_ENDPOINT_KEYS_SEED"] = json.dumps(endpoint_keys or [], ensure_ascii=False)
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
    start_effort_proxy(
        port,
        backend_port,
        cfg["api_key"],
        meta["engine"],
        model_alias,
        backend_model,
        endpoint_keys=cfg.get("endpoint_keys") or [],
        model_repo=cfg["model_repo"],
        loop_repo=meta.get("loop_repo", ""),
    )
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
        "loop_enabled": bool(meta.get("loop_enabled", False)),
        "loop_repo": meta.get("loop_repo", ""),
        "loop_file": meta.get("loop_file", ""),
        "loop_passes": int(meta.get("loop_passes", 1) or 1),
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
