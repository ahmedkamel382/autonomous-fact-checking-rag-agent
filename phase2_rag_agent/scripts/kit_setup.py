"""TeamRunKit one-time setup. LOCAL DEMONSTRATION ONLY - not official evaluation.

Everything is created inside this kit folder: .venv, tools/ollama, ollama_models, .cache.
No admin rights, no global installs, no changes to PATH or the registry.
Official sources only: pypi.org, download.pytorch.org, github.com/ollama/ollama releases,
registry.ollama.ai (via `ollama pull`), huggingface.co, openaipublic.blob.core.windows.net (tiktoken).

Usage (normally through SETUP_KIT.bat):
  SETUP_KIT.bat                      download everything (asks Y/N first)
  SETUP_KIT.bat --cpu                no NVIDIA GPU: CPU build of PyTorch (slow, see TEAM_README.md)
  SETUP_KIT.bat --use-local <folder> copy Ollama, the model, the HF models, tiktoken and the
                                     pip wheels from an existing working project folder instead
                                     of downloading (the source folder is only read)
  SETUP_KIT.bat --yes                do not ask Y/N
"""
import argparse, hashlib, json, os, shutil, subprocess, sys, time, urllib.request, zipfile, re, socket
from pathlib import Path

KIT = Path(__file__).resolve().parent
VENV_PY = KIT / '.venv' / 'Scripts' / 'python.exe'
PY_VERSION = (3, 12)

TORCH = 'torch==2.14.1'
TORCH_INDEX = {'cu130': 'https://download.pytorch.org/whl/cu130', 'cpu': 'https://download.pytorch.org/whl/cpu'}
REQUIREMENTS = KIT / 'requirements_kit.txt'          # every other package, exact pins (from the working Windows demo)

OLLAMA_VERSION = '0.40.24'
OLLAMA_URL = f'https://github.com/ollama/ollama/releases/download/v{OLLAMA_VERSION}/ollama-windows-amd64.zip'
OLLAMA_ZIP_SHA256 = 'facd06d85ff7375a14e8f32a0b32295357a8325500090b7768ab3d3b05dbda7d'  # release sha256sum.txt
OLLAMA_SETUP_PORT = 11535                            # private port for the one-time pull, never 11434

MODEL = 'qwen2.5:7b'
MODEL_BLOB = '2bada8a7450677000f678be90653b85d364de7db25eb5ea54136ada5f3933730'  # official weights layer
MODEL_BLOB_SIZE = 4683073952

HF_MODELS = [  # (repo, pinned commit, files, sha256 of model.safetensors)
    ('BAAI/bge-small-en-v1.5', '5c38ec7c405ec4b44b94cc5a9bb96e735b38267a',
     ['1_Pooling/config.json', 'config.json', 'config_sentence_transformers.json', 'model.safetensors', 'modules.json',
      'README.md', 'sentence_bert_config.json', 'special_tokens_map.json', 'tokenizer.json', 'tokenizer_config.json', 'vocab.txt'],
     '3c9f31665447c8911517620762200d2245a2518d6e7208acc78cd9db317e21ad'),
    ('BAAI/bge-reranker-base', '2cfc18c9415c912f9d8155881c133215df768a70',
     ['config.json', 'model.safetensors', 'sentencepiece.bpe.model', 'special_tokens_map.json', 'tokenizer.json', 'tokenizer_config.json'],
     'ced967c45fd1902eb92716c9ceeca7c95a936770ea9db611f5a841b926e33fbd'),
]
TIKTOKEN_URL = 'https://openaipublic.blob.core.windows.net/encodings/cl100k_base.tiktoken'
TIKTOKEN_FILE = '9b5ad71b2ce5302211f9c61530b329a4922fc6a4'  # sha1 of the URL = tiktoken's own cache name
TIKTOKEN_SHA256 = '223921b76ee99bde995b7ff738513eef100fb51d18c93597a113bcffe865b2a7'

DOWNLOAD_GB = {'Python packages (PyTorch alone is about 2 GB)': 2.6, 'Portable Ollama 0.40.24': 1.8,
               'qwen2.5:7b model': 4.7, 'Hugging Face models': 1.2, 'tiktoken table': 0.002}
DISK_NEEDED_GB = 17   # venv about 6 GB + Ollama 2.3 + model 4.7 + HF 1.2 + temporary Ollama zip 1.8 + margin


class SetupError(Exception):
    pass


def say(msg=''):
    print(msg, flush=True)


def step(n, total, title):
    say('')
    say(f'[{n}/{total}] {title}')
    say('-' * 70)


def sha256(path, label=None):
    path = Path(path)
    size = path.stat().st_size
    h = hashlib.sha256()
    done, last = 0, 0.0
    with path.open('rb') as f:
        while chunk := f.read(8 * 1024 * 1024):
            h.update(chunk)
            done += len(chunk)
            if label and size > 200e6 and time.monotonic() - last > 2:
                last = time.monotonic()
                print(f'\r      checking {label}: {done * 100 // size}%   ', end='', flush=True)
    if label and size > 200e6:
        print(f'\r      checking {label}: 100%   ', flush=True)
    return h.hexdigest()


def run(cmd, env=None, what='command'):
    say('      > ' + ' '.join(str(c) for c in cmd))
    rc = subprocess.run([str(c) for c in cmd], env=env).returncode
    if rc:
        raise SetupError(f'{what} failed (exit code {rc}). Read the messages above. Re-running SETUP_KIT.bat is safe.')


def download(url, dest, expected_sha=None):
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and expected_sha and sha256(dest, dest.name) == expected_sha:
        say(f'      already downloaded and verified: {dest.name}')
        return dest
    part = dest.with_name(dest.name + '.part')
    say(f'      from {url}')
    curl = shutil.which('curl.exe') or shutil.which('curl')
    if curl:
        # -C - resumes an interrupted download; --fail turns HTTP errors into an exit code.
        rc = subprocess.run([curl, '-L', '--fail', '--retry', '3', '-C', '-', '-o', str(part), url]).returncode
        if rc:
            raise SetupError(f'Download failed (curl exit {rc}): {url}\n      Check the internet connection and run SETUP_KIT.bat again (it resumes).')
    else:
        try:
            with urllib.request.urlopen(url, timeout=60) as r, part.open('wb') as f:
                total = int(r.headers.get('Content-Length') or 0)
                done = 0
                while chunk := r.read(1024 * 1024):
                    f.write(chunk)
                    done += len(chunk)
                    if total:
                        print(f'\r      {done * 100 // total}%  ({done >> 20} / {total >> 20} MB)', end='', flush=True)
                print()
        except OSError as e:
            raise SetupError(f'Download failed: {url}: {e}')
    if expected_sha:
        got = sha256(part, dest.name)
        if got != expected_sha:
            part.unlink()
            raise SetupError(f'Checksum mismatch for {dest.name}: expected {expected_sha}, got {got}. The file was deleted; run SETUP_KIT.bat again.')
        say('      sha256 verified')
    part.replace(dest)
    return dest


def copy_tree(src, dst, label):
    src, dst = Path(src), Path(dst)
    if not src.is_dir():
        raise SetupError(f'--use-local: missing {src}')
    if dst.exists():
        say(f'      {label}: already present in the kit, not copied again')
        return
    files = [p for p in src.rglob('*') if p.is_file()]
    total = sum(p.stat().st_size for p in files) or 1
    done, last = 0, 0.0
    for p in files:
        target = dst / p.relative_to(src)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, target)
        done += p.stat().st_size
        if time.monotonic() - last > 2:
            last = time.monotonic()
            print(f'\r      copying {label}: {done * 100 // total}%  ({done >> 20} MB)   ', end='', flush=True)
    print(f'\r      copied {label}: {len(files)} files, {done >> 20} MB          ', flush=True)


# ---------------------------------------------------------------- checks

def check_system(args):
    if sys.platform != 'win32':
        raise SetupError('This kit is for Windows 10/11.')
    if sys.version_info[:2] != PY_VERSION or sys.maxsize <= 2 ** 32:
        raise SetupError('Python 3.12 64-bit is required. Install it from https://www.python.org/downloads/windows/ '
                         '("Windows installer (64-bit)"), then run SETUP_KIT.bat again.')
    say(f'      Python {sys.version.split()[0]} 64-bit: OK')
    smi = shutil.which('nvidia-smi')
    gpu = None
    if smi:
        r = subprocess.run([smi, '--query-gpu=name,memory.total', '--format=csv,noheader'], capture_output=True, text=True)
        gpu = r.stdout.strip() if r.returncode == 0 and r.stdout.strip() else None
    if gpu:
        say(f'      NVIDIA GPU: {gpu}')
    elif not args.cpu:
        raise SetupError('No NVIDIA GPU was found (nvidia-smi is missing or failed).\n'
                         '      If you do have an NVIDIA GPU: install the latest NVIDIA driver, restart, and run SETUP_KIT.bat again.\n'
                         '      If you do not: a CPU-only fallback exists. Run  SETUP_KIT.bat --cpu  (slow; see TEAM_README.md).')
    else:
        say('      No NVIDIA GPU found: CPU-only fallback selected (--cpu).')
    if args.cpu:
        say('      CPU-only mode: PyTorch CPU build. The live demo will be very slow and CHECK_DEMO.bat needs an NVIDIA GPU.')
    free = shutil.disk_usage(KIT).free / 1e9
    say(f'      Free disk space on this drive: {free:.0f} GB (needed: about {DISK_NEEDED_GB} GB)')
    if free < DISK_NEEDED_GB:
        raise SetupError(f'Not enough free disk space: {free:.1f} GB free, about {DISK_NEEDED_GB} GB needed. Free some space or move the kit to another drive.')
    if len(str(KIT)) > 150:
        raise SetupError('The kit folder path is very long. Move the kit to a short path such as C:\\TeamRunKit and run again.')
    if any(ord(c) > 127 for c in str(KIT)):
        say('      WARNING: the kit path contains non-English characters. If something fails, move the kit to C:\\TeamRunKit.')


def confirm(args, local):
    say('')
    if local:
        say(f'      --use-local: Ollama, the model, the HF models, tiktoken and the pip wheels are COPIED from')
        say(f'      {local}  (read only). Nothing is downloaded.')
    else:
        say('      Downloads (official sources only):')
        for k, v in DOWNLOAD_GB.items():
            say(f'        - {k:<46} about {v:g} GB')
        say(f'        Total download about {sum(DOWNLOAD_GB.values()):.0f} GB; free disk needed about {DISK_NEEDED_GB} GB.')
        say('        With a typical home connection this takes 30-90 minutes.')
    if args.yes:
        say('      --yes given: continuing without asking.')
        return
    try:
        ans = input('      Continue? [Y/N] ').strip().lower()
    except EOFError:
        ans = ''
    if ans not in ('y', 'yes'):
        raise SetupError('Cancelled. Nothing was downloaded.')


# ---------------------------------------------------------------- steps

def build_wheelhouse(pip_cache, out):
    """Turn the wheels stored in an existing pip HTTP cache into a local folder for an offline install."""
    from email.parser import Parser
    out.mkdir(parents=True, exist_ok=True)
    n = 0
    for body in Path(pip_cache).rglob('*.body'):
        try:
            z = zipfile.ZipFile(body)
        except (zipfile.BadZipFile, OSError):
            continue
        with z:
            info = [x for x in z.namelist() if x.count('/') == 1 and x.endswith('.dist-info/WHEEL')]
            meta = [x for x in z.namelist() if x.count('/') == 1 and x.endswith('.dist-info/METADATA')]
            if not info or not meta:
                continue
            m = Parser().parsestr(z.read(meta[0]).decode('utf8', 'replace'))
            tags = [t.strip() for t in Parser().parsestr(z.read(info[0]).decode('utf8', 'replace')).get_all('Tag') or []]
        if not tags:
            continue
        parts = [sorted({t.split('-')[i] for t in tags}) for i in range(3)]
        name = re.sub(r'[-_.]+', '_', m['Name'])
        fname = f"{name}-{m['Version']}-{'.'.join(parts[0])}-{'.'.join(parts[1])}-{'.'.join(parts[2])}.whl"
        target = out / fname
        if not target.exists():
            shutil.copyfile(body, target)
        n += 1
    say(f'      local wheelhouse: {n} wheels from the existing pip cache')
    return n


def step_python(args, local):
    if not VENV_PY.is_file():
        say('      creating .venv inside the kit')
        run([sys.executable, '-m', 'venv', KIT / '.venv'], what='Creating the virtual environment')
    else:
        say('      .venv already exists, reusing it')
    env = os.environ.copy()
    env.update(PIP_DISABLE_PIP_VERSION_CHECK='1', PYTHONNOUSERSITE='1', PIP_CACHE_DIR=str(KIT / '.cache' / 'pip'))
    variant = 'cpu' if args.cpu else 'cu130'
    torch_pin = f'{TORCH}+{variant}'
    if local:
        wheels = KIT / '_wheelhouse'
        cache = Path(local) / '.cache' / 'pip'
        if not cache.is_dir():
            raise SetupError(f'--use-local: no pip cache at {cache}')
        build_wheelhouse(cache, wheels)
        offline = ['--no-index', '--find-links', wheels]
        run([VENV_PY, '-m', 'pip', 'install', *offline, torch_pin, '--no-deps'], env, 'Installing PyTorch from the local wheelhouse')
        run([VENV_PY, '-m', 'pip', 'install', *offline, '-r', REQUIREMENTS], env, 'Installing packages from the local wheelhouse')
    else:
        say(f'      PyTorch {torch_pin} from {TORCH_INDEX[variant]} (about 2 GB; progress bar below)')
        run([VENV_PY, '-m', 'pip', 'install', '--index-url', TORCH_INDEX[variant], torch_pin, '--no-deps'], env, 'Installing PyTorch')
        say('      other packages, exact versions, from pypi.org')
        run([VENV_PY, '-m', 'pip', 'install', '--index-url', 'https://pypi.org/simple', '-r', REQUIREMENTS], env, 'Installing packages')
    run([VENV_PY, '-m', 'pip', 'check'], env, 'pip dependency check')
    probe = 'import torch,sys;print("      torch",torch.__version__,"CUDA available:",torch.cuda.is_available());sys.exit(0)'
    run([VENV_PY, '-c', probe], env, 'Importing PyTorch')
    if args.cpu:
        (KIT / 'kit_device.txt').write_text('cpu\n', encoding='ascii')
    elif (KIT / 'kit_device.txt').exists():
        (KIT / 'kit_device.txt').unlink()


def step_ollama(args, local):
    exe = KIT / 'tools' / 'ollama' / 'ollama.exe'
    if local:
        copy_tree(Path(local) / 'tools' / 'ollama', KIT / 'tools' / 'ollama', 'portable Ollama')
    elif not exe.is_file():
        z = download(OLLAMA_URL, KIT / 'tools' / '_download' / 'ollama-windows-amd64.zip', OLLAMA_ZIP_SHA256)
        say('      extracting into tools\\ollama (about 2.3 GB)')
        tmp = KIT / 'tools' / 'ollama.partial'
        if tmp.exists():
            shutil.rmtree(tmp)
        tmp.mkdir(parents=True)
        with zipfile.ZipFile(z) as zf:
            members = zf.infolist()
            for i, m in enumerate(members, 1):
                target = (tmp / m.filename).resolve()
                if not str(target).startswith(str(tmp.resolve())):
                    raise SetupError('Unsafe path in the Ollama zip; stopping.')
                zf.extract(m, tmp)
                if i % 20 == 0 or i == len(members):
                    print(f'\r      extracted {i}/{len(members)} files', end='', flush=True)
        print()
        tmp.rename(KIT / 'tools' / 'ollama')
        z.unlink()   # the verified zip is no longer needed (saves 1.8 GB)
    else:
        say('      tools\\ollama\\ollama.exe already present')
    if not exe.is_file():
        raise SetupError('tools\\ollama\\ollama.exe is missing after setup.')
    r = subprocess.run([str(exe), '--version'], capture_output=True, text=True, env=ollama_env(OLLAMA_SETUP_PORT))
    out = (r.stdout + r.stderr)
    if OLLAMA_VERSION not in out:
        say(f'      WARNING: expected Ollama {OLLAMA_VERSION}; the binary says: {out.strip()[-80:]}')
    else:
        say(f'      Ollama {OLLAMA_VERSION}: OK')


def ollama_env(port):
    home = KIT / 'ollama_home'
    home.mkdir(exist_ok=True)
    e = os.environ.copy()
    e.update(OLLAMA_HOST=f'127.0.0.1:{port}', OLLAMA_MODELS=str(KIT / 'ollama_models'), OLLAMA_NO_CLOUD='1',
             OLLAMA_NOPRUNE='1', USERPROFILE=str(home), HOME=str(home), NO_PROXY='127.0.0.1,localhost', no_proxy='127.0.0.1,localhost')
    return e


def manifest_path():
    for p in (KIT / 'ollama_models/manifests-v2/ollama.com/library/qwen2.5/7b',
              KIT / 'ollama_models/manifests/registry.ollama.ai/library/qwen2.5/7b'):
        if p.is_file():
            return p
    return None


def verify_model():
    m = manifest_path()
    if not m:
        raise SetupError('qwen2.5:7b manifest not found in ollama_models.')
    manifest = json.loads(m.read_bytes())
    for layer in [manifest['config'], *manifest['layers']]:
        h = layer['digest'].split(':', 1)[1]
        f = KIT / 'ollama_models' / 'blobs' / f'sha256-{h}'
        if not f.is_file() or f.stat().st_size != layer['size']:
            raise SetupError(f'Model file missing or incomplete: {f.name}. Run SETUP_KIT.bat again.')
    weights = [l for l in manifest['layers'] if l['mediaType'] == 'application/vnd.ollama.image.model']
    if len(weights) != 1 or weights[0]['digest'] != 'sha256:' + MODEL_BLOB or weights[0]['size'] != MODEL_BLOB_SIZE:
        raise SetupError('The qwen2.5:7b weights are not the official ones this project used. Stop and ask the team.')
    if sha256(KIT / 'ollama_models' / 'blobs' / f'sha256-{MODEL_BLOB}', 'qwen2.5:7b weights (4.7 GB)') != MODEL_BLOB:
        raise SetupError('qwen2.5:7b weights checksum failed. Delete the ollama_models folder and run SETUP_KIT.bat again.')
    say('      qwen2.5:7b official weights verified (sha256 ' + MODEL_BLOB[:16] + '...)')


def busy(port):
    try:
        with socket.create_connection(('127.0.0.1', port), timeout=.25):
            return True
    except OSError:
        return False


def step_model(args, local):
    if local:
        copy_tree(Path(local) / 'ollama_models', KIT / 'ollama_models', 'ollama_models (4.7 GB)')
    elif manifest_path() is None:
        exe = KIT / 'tools' / 'ollama' / 'ollama.exe'
        if busy(OLLAMA_SETUP_PORT):
            raise SetupError(f'Port {OLLAMA_SETUP_PORT} is in use. Close the other program and run again.')
        env = ollama_env(OLLAMA_SETUP_PORT)
        (KIT / 'ollama_models').mkdir(exist_ok=True)
        log = (KIT / 'logs')
        log.mkdir(exist_ok=True)
        with (log / 'setup_ollama_serve.log').open('ab') as lf:
            server = subprocess.Popen([str(exe), 'serve'], env=env, stdout=lf, stderr=subprocess.STDOUT,
                                      creationflags=getattr(subprocess, 'CREATE_NEW_PROCESS_GROUP', 0))
        try:
            for _ in range(120):
                if busy(OLLAMA_SETUP_PORT):
                    break
                if server.poll() is not None:
                    raise SetupError('Ollama did not start. See logs\\setup_ollama_serve.log')
                time.sleep(.5)
            else:
                raise SetupError('Ollama did not start within 60 s. See logs\\setup_ollama_serve.log')
            say(f'      ollama pull {MODEL}  (about 4.7 GB from registry.ollama.ai)')
            run([exe, 'pull', MODEL], env, 'ollama pull')
        finally:
            subprocess.run(['taskkill', '/PID', str(server.pid), '/T', '/F'], capture_output=True)
            server.wait(timeout=15)
    else:
        say('      qwen2.5:7b already present')
    verify_model()


def step_hf(args, local):
    hub = KIT / '.cache' / 'huggingface' / 'hub'
    hub.mkdir(parents=True, exist_ok=True)
    for repo, rev, files, weights_sha in HF_MODELS:
        folder = 'models--' + repo.replace('/', '--')
        snap = hub / folder / 'snapshots' / rev
        if local:
            copy_tree(Path(local) / '.cache' / 'huggingface' / 'hub' / folder, hub / folder, repo)
        elif not all((snap / f).exists() for f in files):
            say(f'      {repo} @ {rev[:12]} from huggingface.co')
            code = ('import sys;from huggingface_hub import snapshot_download as s;'
                    's(repo_id=sys.argv[1],revision=sys.argv[2],cache_dir=sys.argv[3],allow_patterns=sys.argv[4:])')
            env = os.environ.copy()
            env.update(HF_HUB_DISABLE_TELEMETRY='1', HF_HUB_DISABLE_SYMLINKS_WARNING='1', PYTHONNOUSERSITE='1')
            env.pop('HF_HUB_OFFLINE', None)
            run([VENV_PY, '-c', code, repo, rev, hub, *files], env, f'Downloading {repo}')
        else:
            say(f'      {repo}: already present')
        missing = [f for f in files if not (snap / f).exists()]
        if missing:
            raise SetupError(f'{repo}: missing files {missing}. Run SETUP_KIT.bat again.')
        if sha256(snap / 'model.safetensors', repo) != weights_sha:
            raise SetupError(f'{repo}: model.safetensors checksum failed. Delete .cache\\huggingface\\hub\\{folder} and run again.')
        say(f'      {repo}: pinned revision and weights verified')


def step_tiktoken(args, local):
    dest = KIT / '.cache' / 'tiktoken' / TIKTOKEN_FILE
    dest.parent.mkdir(parents=True, exist_ok=True)
    if local and not dest.exists():
        src = Path(local) / '.cache' / 'tiktoken' / TIKTOKEN_FILE
        if not src.is_file():
            raise SetupError(f'--use-local: missing {src}')
        shutil.copy2(src, dest)
    elif not dest.exists():
        download(TIKTOKEN_URL, dest, TIKTOKEN_SHA256)
    if sha256(dest) != TIKTOKEN_SHA256:
        raise SetupError('tiktoken table checksum failed. Delete .cache\\tiktoken and run again.')
    say('      cl100k_base tokenizer table verified')


def step_final(args, local):
    (KIT / 'logs').mkdir(exist_ok=True)
    (KIT / 'ollama_home').mkdir(exist_ok=True)
    say('      running the demo preflight (no model start, no network)')
    env = os.environ.copy()
    env.update(PYTHONUTF8='1', PYTHONDONTWRITEBYTECODE='1', PYTHONNOUSERSITE='1')
    env.pop('PYTHONPATH', None)
    rc = subprocess.run([str(VENV_PY), '-B', '-u', 'demo_control.py', 'check'], cwd=KIT, env=env).returncode
    if rc:
        raise SetupError('The demo preflight failed (see the STOP line above).')


def main():
    ap = argparse.ArgumentParser(description='TeamRunKit setup (LOCAL DEMONSTRATION ONLY)')
    ap.add_argument('--use-local', metavar='FOLDER', help='copy assets from an existing working project folder instead of downloading')
    ap.add_argument('--cpu', action='store_true', help='no NVIDIA GPU: install the CPU build of PyTorch')
    ap.add_argument('--yes', action='store_true', help='do not ask Y/N')
    args = ap.parse_args()
    say('=' * 70)
    say(' TeamRunKit setup  -  LOCAL DEMONSTRATION ONLY - not official evaluation')
    say(f' Kit folder: {KIT}')
    say('=' * 70)
    local = None
    if args.use_local:
        local = Path(args.use_local).resolve()
        if local == KIT or KIT in local.parents or not local.is_dir():
            raise SetupError('--use-local must name a different, existing project folder.')
    steps = [('Check this PC', None), ('Python packages into .venv', step_python), ('Portable Ollama into tools\\ollama', step_ollama),
             ('qwen2.5:7b into ollama_models', step_model), ('Hugging Face models into .cache\\huggingface', step_hf),
             ('Tokenizer table into .cache\\tiktoken', step_tiktoken), ('Final check', step_final)]
    total = len(steps)
    step(1, total, steps[0][0])
    check_system(args)
    confirm(args, local)
    for i, (title, fn) in enumerate(steps[1:], 2):
        step(i, total, title)
        fn(args, local)
    say('')
    say('=' * 70)
    say(' SETUP COMPLETE. Next: double-click CHECK_DEMO.bat (about 3-5 minutes).')
    say(' LOCAL DEMONSTRATION ONLY - not official evaluation')
    say('=' * 70)
    return 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except SetupError as e:
        say('')
        say('SETUP STOPPED: ' + str(e))
        sys.exit(1)
    except KeyboardInterrupt:
        say('\nSETUP STOPPED by the user. Running SETUP_KIT.bat again continues where it stopped.')
        sys.exit(1)
