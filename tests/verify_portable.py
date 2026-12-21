"""Portability: what must hold on any operating system and with or without a
GPU (the 2026-09-24 audit, docs/AUDIT.md "X" findings). No GPU, no network.

  [1] device.py: one rule for the device (forced with KINETRACE_DEVICE), the
      hardware probe's contract, the report's wording, the RAM-aware AllTracker
      working size, SAM dtype per device.
  [2] SAM 3D Body is offered only on CUDA: backend_status says 'needs-gpu' on a
      CPU / Apple-GPU machine, make_estimator refuses, preferred_backend falls
      back to the 2D model, and the Body dialog greys the entry out (offscreen).
  [3] `python -m kinetrace --check` runs as a subprocess with no window.
  [4] install.py: the torch choice per platform / override, the marker path,
      the fetch is skipped when AllTracker is there; run.sh parses; run.bat and
      run.sh and the CI workflow reference the same marker file.
  [5] AllTracker on the CPU (the vendored `.cuda()` call): a real 24-frame run
      with KINETRACE_DEVICE=cpu tracks within 3 px of ground truth. Runs only
      when the checkpoint is already in models/ (no download here).

Run: .venv\\Scripts\\python.exe tests\\verify_portable.py   (.venv/bin/python on Linux / macOS)
"""
import json
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
OUT = os.path.join(ROOT, "tests", "out")
os.makedirs(OUT, exist_ok=True)

import numpy as np  # noqa: E402

from kinetrace import device as dv  # noqa: E402


def ok(msg):
    print("  ok  " + msg)


# ---------------------------------------------------------------- [1] device
print("[1] device module")
os.environ.pop("KINETRACE_DEVICE", None)
os.environ.pop("KINETRACE_ALLTRACKER_MAX_DIM", None)
assert dv.forced() is None
os.environ["KINETRACE_DEVICE"] = "CPU"
assert dv.forced() == "cpu"
os.environ["KINETRACE_DEVICE"] = "tpu"
assert dv.forced() is None, "an unknown name is ignored, not obeyed"
os.environ["KINETRACE_DEVICE"] = "cpu"
d, label = dv.pick_device()
assert d == "cpu" and label.startswith("cpu"), (d, label)
ok(f"forced cpu: {label}")

p = dv.probe(refresh=True)
for k in ("os", "machine", "python", "torch", "cuda", "mps", "device", "label", "gpu", "vram_gb",
          "ram_gb", "driver", "forced", "features", "notes"):
    assert k in p, k
assert p["device"] == "cpu" and p["forced"] == "cpu"
assert p["torch"], "torch imports in the test environment"
feats = p["features"]
assert any("SAM 3D Body" in k for k in feats)
s3 = [v for k, v in feats.items() if "SAM 3D Body" in k][0]
assert s3[0] == "off" and "NVIDIA" in s3[1], s3
pt = [v for k, v in feats.items() if "Point tracking" in k][0]
assert pt[0] == "slow" and "CPU" in pt[1], pt
assert all(v[0] in ("ok", "slow", "off") for v in feats.values())
assert dv.cached_device() == "cpu"
text = dv.describe(p)
assert text.isascii(), "the report is printed to cp1252 consoles"
for must in ("Kinetrace system check", "Computer:", "PyTorch:", "Models run on:", "[OFF ]", "[SLOW]", "KINETRACE_DEVICE=cpu"):
    assert must in text, must
assert "slower" in dv.short_status(p) and "not available" in dv.short_status(p)
ok("probe + report on a forced-CPU machine")

# the RAM-aware AllTracker working size (memory ~ side^4; 18.4 GB at 1024 measured)
GB = 1024 ** 3
assert dv.alltracker_max_dim("cuda", 4 * GB) == 1024, "CUDA keeps the verified size whatever the RAM"
assert dv.alltracker_max_dim("cpu", 128 * GB) == 1024
assert dv.alltracker_max_dim("cpu", 32 * GB) == 896
assert dv.alltracker_max_dim("cpu", 16 * GB) == 768
assert dv.alltracker_max_dim("cpu", 8 * GB) == 512
assert dv.alltracker_max_dim("mps", 8 * GB) == 512
assert dv.alltracker_max_dim("cpu", 0) == 768, "unknown RAM: a middle choice"
for ram in (4, 8, 16, 24, 32, 48, 64, 128):
    dim = dv.alltracker_max_dim("cpu", ram * GB)
    assert dv.ALLTRACKER_PEAK_GB_AT_1024 * (dim / 1024) ** 4 + 2.0 <= ram / 2.0 or dim == 512, (ram, dim)
os.environ["KINETRACE_ALLTRACKER_MAX_DIM"] = "640"
assert dv.alltracker_max_dim("cpu", 128 * GB) == 640 and dv.alltracker_max_dim("cuda", 1) == 640
os.environ["KINETRACE_ALLTRACKER_MAX_DIM"] = "12"      # nonsense: ignored
assert dv.alltracker_max_dim("cpu", 16 * GB) == 768
os.environ.pop("KINETRACE_ALLTRACKER_MAX_DIM")
ok("AllTracker working size follows the RAM off CUDA")

import torch  # noqa: E402
assert dv.sam_dtype(torch, "cuda") is torch.bfloat16
assert dv.sam_dtype(torch, "cpu") is torch.float32 and dv.sam_dtype(torch, "mps") is torch.float32
assert dv.total_ram_bytes() > 0, "RAM is known on this OS"
ok("SAM dtype per device; RAM probe works here")

# a probe whose torch is broken still yields a report
real_pick = dv.pick_device
try:
    def boom():
        raise RuntimeError("no torch")
    dv.pick_device = boom
    import builtins
    real_import = builtins.__import__

    def no_torch(name, *a, **k):
        if name == "torch":
            raise ImportError("simulated: torch missing")
        return real_import(name, *a, **k)
    builtins.__import__ = no_torch
    try:
        pb = dv.probe(refresh=True)
    finally:
        builtins.__import__ = real_import
    assert pb["torch"] is None and "simulated" in pb["torch_error"]
    assert "NOT WORKING" in dv.describe(pb) and any("reinstall" in n for n in pb["notes"])
finally:
    dv.pick_device = real_pick
    dv.probe(refresh=True)
ok("a broken PyTorch is reported, not raised")

# the GPU is used only when it measures faster than the CPU (cached per machine)
ms = dv.benchmark("cpu", torch)
assert 0.05 < ms < 60000, ms
os.environ.pop("KINETRACE_DEVICE", None)
real_file = dv.BENCH_FILE
tmp_bench = os.path.join(OUT, "_device_benchmark_test.json")
try:
    dv.BENCH_FILE = tmp_bench
    if os.path.exists(tmp_bench):
        os.remove(tmp_bench)
    key = dv._bench_key(torch)
    has_gpu = torch.cuda.is_available() or dv._mps_available(torch)
    if has_gpu:
        gpu = "cuda" if torch.cuda.is_available() else "mps"
        # a cache saying the GPU is SLOWER: the CPU is chosen and the label says so
        dv._write_bench({"key": key, "cpu_ms": 10.0, "gpu": gpu, "gpu_ms": 25.0, "speedup": 0.4, "error": ""})
        d, label = dv.pick_device()
        assert d == "cpu" and "faster" in label and "25 ms" in label, (d, label)
        p2 = dv.probe(refresh=True)
        assert p2["kind"] == "cpu" and any("CPU measured faster" in n for n in p2["notes"]), p2["notes"]
        assert "Measured:" in dv.describe(p2)
        # a GPU that cannot run the workload: the CPU, with the reason -- for this run only. The failure
        # is NOT written to the cache (a busy card at one start must not pin the CPU for good, I239), so
        # it is made to happen live instead of by a cache file
        real_bench = dv.benchmark

        def _failing(device, torch=None):
            if device == gpu:
                raise RuntimeError("simulated")
            return real_bench(device, torch)

        os.remove(tmp_bench)
        dv._memo.clear()
        dv.benchmark = _failing
        try:
            d, label = dv.pick_device()
            assert d == "cpu" and "could not run" in label and "simulated" in label, (d, label)
            assert not os.path.exists(tmp_bench), "a failed GPU run must not be saved (I239)"
        finally:
            dv.benchmark = real_bench
            dv._memo.clear()
        # a cache saying the GPU is faster: the GPU, with the ratio in the label
        dv._write_bench({"key": key, "cpu_ms": 100.0, "gpu": gpu, "gpu_ms": 5.0, "speedup": 20.0, "error": ""})
        d, label = dv.pick_device()
        assert d == gpu and "20x faster" in label, (d, label)
        p3 = dv.probe(refresh=True)
        assert p3["kind"] == "gpu" and p3["device"] == gpu
        # a stale cache (another key) is ignored and measured afresh
        dv._write_bench({"key": "other machine", "cpu_ms": 100.0, "gpu": gpu, "gpu_ms": 5.0, "speedup": 20.0,
                         "error": ""})
        c = dv.compare(torch)
        assert c["key"] == key and c["cpu_ms"], c
        if c["gpu_ms"] is not None or c["gpu"] is None:        # a failed GPU run is deliberately not cached (I239)
            assert dv._read_bench(key) == c, "the fresh measurement is cached"
        if c["gpu_ms"] is None:
            # a GPU torch reports but that cannot run the workload (GitHub's macOS
            # runners are virtual machines: Metal is "available" and every kernel
            # fails) - the CPU is used and the reason is kept, never an exception
            assert c["error"], c
            d, label = dv.pick_device()
            assert d == "cpu" and "could not run" in label, (d, label)
            p4 = dv.probe(refresh=True)
            assert p4["kind"] == "cpu" and any("could not run the models" in n for n in p4["notes"]), p4["notes"]
            ok(f"GPU reported but unusable here ({c['error'][:60]}...): the CPU, with the reason")
        else:
            assert c["speedup"] is not None and c["speedup"] > 0, c
            ok(f"GPU used only when measured faster: real ratio here {c['speedup']:.1f}x")
    else:
        c = dv.compare(torch)
        assert c["gpu"] is None and c["cpu_ms"] and c["gpu_ms"] is None
        d, label = dv.pick_device()
        assert d == "cpu" and label.startswith("cpu: ") and "several times slower" in label, label
        ok(f"no usable GPU here: the CPU, measured and said ({label})")
    # (G249) PyTorch sees no GPU: the status line says WHY, never "no GPU found" for an NVIDIA card that is
    # there (a driver older than the CUDA build read "no GPU found" and the user never updated the driver)
    real_cuda, real_mps, real_drv = torch.cuda.is_available, dv._mps_available, dv.nvidia_driver
    real_build = torch.version.cuda
    try:
        torch.cuda.is_available = lambda: False
        dv._mps_available = lambda t: False
        cases = [(None, "13.0", "no GPU found"),
                 (("528.79", 528), "13.0", "driver 528.79 is too old (needs 580 or newer)"),
                 (("596.59", 596), "13.0", "NVIDIA GPU present (driver 596.59), but PyTorch cannot use it"),
                 (("596.59", 596), None, "CPU build of PyTorch")]
        for drv, build, want in cases:
            dv.nvidia_driver = lambda drv=drv: drv
            torch.version.cuda = build
            d, label = dv.pick_device()
            assert d == "cpu" and label.startswith("cpu: ") and want in label, (drv, build, label)
            assert (drv is None) == ("no GPU found" in label), label
            assert label.isascii(), "the status line is printed to cp1252 consoles"
    finally:
        torch.cuda.is_available, dv._mps_available, dv.nvidia_driver = real_cuda, real_mps, real_drv
        torch.version.cuda = real_build
    ok("no GPU for PyTorch: 'no GPU found' only without an NVIDIA driver; else the reason")
    # (X49) two callers at once on a first start (the tracker and System Check): ONE measurement per
    # device, never two overlapping CPU timings that slow each other
    import threading
    import time
    real_bench = dv.benchmark
    seen = []

    def _slow(device, torch=None):
        t0 = time.perf_counter()
        time.sleep(0.4)
        seen.append((device, t0, time.perf_counter()))
        return 10.0 if device == "cpu" else 5.0

    if os.path.exists(tmp_bench):
        os.remove(tmp_bench)
    dv._memo.clear()
    dv.benchmark = _slow
    got = []
    try:
        ths = [threading.Thread(target=lambda: got.append(dv.compare(torch))) for _ in range(2)]
        for t in ths:
            t.start()
        for t in ths:
            t.join(30)
    finally:
        dv.benchmark = real_bench
        dv._memo.clear()
    gpu_dev = "cuda" if torch.cuda.is_available() else ("mps" if dv._mps_available(torch) else None)
    want = sorted(["cpu"] + ([gpu_dev] if gpu_dev else []))
    assert sorted(d for d, _, _ in seen) == want, f"one measurement per device, not {sorted(d for d, _, _ in seen)}"
    assert len(got) == 2 and got[0] == got[1], got
    ok(f"two callers at once: one measurement per device ({', '.join(want)}), the same answer for both")
finally:
    dv.BENCH_FILE = real_file
    if os.path.exists(tmp_bench):
        os.remove(tmp_bench)
    os.environ["KINETRACE_DEVICE"] = "cpu"
    dv.probe(refresh=True)

# ------------------------------------------------------- [2] SAM 3D Body gate
print("[2] SAM 3D Body only on CUDA")
from kinetrace import bodypose  # noqa: E402

key = "sam-3d-body-dinov3"
for dev in ("cpu", "mps"):
    st, why = bodypose.backend_status(key, dev)
    assert st == "needs-gpu", (dev, st, why)
    assert "NVIDIA" in why and ("CPU" in why or "Apple" in why), why
st_cuda, _ = bodypose.backend_status(key, "cuda")
assert st_cuda != "needs-gpu", st_cuda
st_cached, _ = bodypose.backend_status(key)            # None -> the cached probe (cpu here)
assert st_cached == "needs-gpu", st_cached
st_vit, _ = bodypose.backend_status("vitpose-base", "cpu")
assert st_vit in ("ready", "download"), st_vit
assert bodypose.preferred_backend() == "vitpose-base", "no 3D backend is preferred without CUDA"
try:
    bodypose.make_estimator(key, device="cpu")
    raise AssertionError("make_estimator must refuse SAM 3D Body on the CPU")
except RuntimeError as e:
    assert "NVIDIA" in str(e), e
ok("backend_status / preferred_backend / make_estimator")

from PySide6.QtWidgets import QApplication  # noqa: E402
app = QApplication.instance() or QApplication([])
from kinetrace.bodyview import BodyRunDialog  # noqa: E402

dlg = BodyRunDialog(None, 100, 5, None, False)
model = dlg.cmb_backend.model()
rows = {dlg.cmb_backend.itemData(i): i for i in range(dlg.cmb_backend.count())}
for k, spec in bodypose.BACKENDS.items():
    item = model.item(rows[k])
    if spec.kind == "sam3d_body":
        assert not item.isEnabled(), k
        assert "NVIDIA" in dlg.cmb_backend.itemText(rows[k]), dlg.cmb_backend.itemText(rows[k])
    else:
        assert item.isEnabled(), k
assert dlg.cmb_backend.currentData() == "vitpose-base"
dlg.deleteLater()
ok("Body dialog greys SAM 3D Body out and explains why")

# ---------------------------------------------------------- [3] --check CLI
print("[3] python -m kinetrace --check")
env = dict(os.environ, KINETRACE_DEVICE="cpu", PYTHONIOENCODING="utf-8")
r = subprocess.run([sys.executable, "-m", "kinetrace", "--check"], cwd=ROOT, capture_output=True,
                   text=True, encoding="utf-8", errors="replace", env=env, timeout=600)
assert r.returncode == 0, r.stderr[-2000:]
assert "Kinetrace system check" in r.stdout and "[OFF ] Body: SAM 3D Body" in r.stdout, r.stdout
ok("prints the report and exits 0")

# ------------------------------------------------------------ [4] installer
print("[4] install.py / launchers / CI agree")
import importlib.util  # noqa: E402

spec = importlib.util.spec_from_file_location("kinstall", os.path.join(ROOT, "install.py"))
inst = importlib.util.module_from_spec(spec)
spec.loader.exec_module(inst)
saved = os.environ.pop("KINETRACE_TORCH", None)
try:
    for forced in ("cuda", "cpu", "mps"):
        os.environ["KINETRACE_TORCH"] = forced
        assert inst.torch_choice() == forced
    os.environ.pop("KINETRACE_TORCH")
    choice = inst.torch_choice()
    if sys.platform == "darwin":
        assert choice == "mps"
    else:
        assert choice == ("cuda" if inst.has_nvidia() else "cpu")
finally:
    if saved is not None:
        os.environ["KINETRACE_TORCH"] = saved
assert os.path.basename(inst.MARKER) == "kinetrace-install.json"
assert os.path.dirname(inst.MARKER) == sys.prefix
assert "PySide6" in inst.IMPORTS and "torch" in inst.IMPORTS and "cv2" in inst.IMPORTS
ok_imp, why = inst.imports_ok()
assert ok_imp, why
bat = open(os.path.join(ROOT, "run.bat"), encoding="utf-8", errors="replace").read()
sh = open(os.path.join(ROOT, "run.sh"), encoding="utf-8").read()
ci = open(os.path.join(ROOT, ".github", "workflows", "install-check.yml"), encoding="utf-8").read()
cmd = open(os.path.join(ROOT, "Kinetrace.command"), encoding="utf-8").read()
for txt, name in ((bat, "run.bat"), (sh, "run.sh"), (ci, "install-check.yml")):
    assert "kinetrace-install.json" in txt, name + " must check the install marker"
    assert "--check" in txt, name
assert "nuget.org/api/v2/package/python/3.12.10" in bat, "Windows bootstrap: the pinned NuGet CPython"
for txt, name in ((bat, "run.bat"), (sh, "run.sh")):
    assert "KINETRACE_BOOTSTRAP_PYTHON" in txt, name + " must honour the forced-bootstrap switch (CI uses it)"
assert "KINETRACE_BOOTSTRAP_PYTHON" in ci
assert re.search(r"^\s*TAG=\d{8}\s*$", sh, re.M) and re.search(r"^\s*VER=3\.12\.\d+\s*$", sh, re.M) \
    and "python-build-standalone/releases/download/$TAG/cpython-$VER+$TAG-$TRIPLE-install_only_stripped.tar.gz" in sh, \
    "Unix bootstrap: a pinned python-build-standalone release"
for triple in ("x86_64-unknown-linux-gnu", "aarch64-unknown-linux-gnu", "aarch64-apple-darwin"):
    assert triple in sh, triple
    # each private-Python download is checked against its release checksum (I153)
    assert re.search(re.escape(triple) + r"\s*\n\s*SUM=[0-9a-f]{64}\s*;;", sh), f"run.sh: no checksum for {triple}"
assert '[ "$GOT" != "$SUM" ]' in sh and "sha256sum" in sh and "shasum -a 256" in sh, "run.sh compares the checksum"
assert re.search(r"\$want = '[0-9a-f]{128}'", bat) and "Get-FileHash $zip -Algorithm SHA512" in bat, \
    "run.bat checks the NuGet Python's SHA-512"
assert "xcode-select" in sh, "the macOS python3 stub must not be poked without the developer tools"
assert "libxcb-cursor0" in sh and "apt-get" in sh, "Ubuntu's Qt libraries"
assert "KINETRACE_VIA=command exec ./run.sh" in cmd, "Kinetrace.command marks a Terminal start (hand-over)"
assert "windows-2022" in ci and "macos-15" in ci and "ubuntu-22.04" in ci
if os.name != "nt":
    r = subprocess.run(["bash", "-n", os.path.join(ROOT, "run.sh")], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
for wf in ("install-check.yml", "release.yml"):        # third-party actions by commit, not a movable tag (I159)
    for line in open(os.path.join(ROOT, ".github", "workflows", wf), encoding="utf-8"):
        if "uses:" in line:
            assert re.search(r"uses:\s*[\w.-]+/[\w.-]+@[0-9a-f]{40}\b", line), f"{wf}: not pinned: {line.strip()}"
from kinetrace import downloads as _dl  # noqa: E402
assert inst.ALLTRACKER_SHA == _dl.CODE["alltracker"].commit, "install.py and downloads.py pin the same AllTracker commit"
ok("torch choice, marker, bootstrap URLs, launchers and CI consistent")

# every third-party module the app (and AllTracker's code path) imports is installed by
# the installer: named in requirements.txt / by install.py, or required by one of those.
# einops was imported by AllTracker, required by nothing, and here only by hand (I150).
import ast  # noqa: E402
import importlib.metadata as md  # noqa: E402


def _norm(name):
    return re.sub(r"[-_.]+", "-", name).lower()


declared = {"torch", "torchvision"}
for line in open(os.path.join(ROOT, "requirements.txt"), encoding="utf-8"):
    m = re.match(r"\s*([A-Za-z0-9][A-Za-z0-9._-]*)", line.split("#", 1)[0])
    if m:
        declared.add(_norm(m.group(1)))
closure, todo = set(), list(declared)
while todo:
    d = todo.pop()
    if d in closure:
        continue
    closure.add(d)
    try:
        reqs = md.requires(d) or []
    except md.PackageNotFoundError:
        continue
    for r in reqs:
        if "extra ==" in r.replace("extra==", "extra =="):
            continue
        m = re.match(r"\s*([A-Za-z0-9][A-Za-z0-9._-]*)", r)
        if m:
            todo.append(_norm(m.group(1)))
sources = [os.path.join(ROOT, "kinetrace", f) for f in os.listdir(os.path.join(ROOT, "kinetrace")) if f.endswith(".py")]
at_dir = os.path.join(ROOT, "models", "alltracker")
sources += [os.path.join(at_dir, *p) for p in (("nets", "alltracker.py"), ("nets", "blocks.py"), ("utils", "misc.py"))
            if os.path.isfile(os.path.join(at_dir, *p))]
LOCAL_OR_OPTIONAL = {"nets", "utils",       # AllTracker's own packages (models/alltracker)
                     "sam_3d_body",          # Meta's code, cloned by the user (bodypose explains it)
                     "tomli"}                # requirements.txt, Python 3.10 only
pdist = md.packages_distributions()
missing = []
for src in sources:
    for node in ast.walk(ast.parse(open(src, encoding="utf-8").read())):
        names = ([a.name for a in node.names] if isinstance(node, ast.Import) else
                 [node.module] if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module else [])
        for n in names:
            top = n.split(".")[0]
            if top in sys.stdlib_module_names or top == "kinetrace" or top in LOCAL_OR_OPTIONAL:
                continue
            dists = {_norm(x) for x in pdist.get(top, [])}
            if not dists & closure:
                missing.append(f"{top} ({os.path.basename(src)}; distribution {sorted(dists) or 'not installed'})")
assert not missing, "imported but not installed by install.py / requirements.txt: " + ", ".join(sorted(set(missing)))
ok(f"every third-party import is installed by the installer ({len(declared)} requirements, {len(closure)} with theirs)")

# ---------------------------------------------------- [5] AllTracker on CPU
print("[5] AllTracker on the CPU")
from kinetrace import alltracker_backend as atb  # noqa: E402

if not (atb.available() and atb.is_cached()):
    print("  skip: AllTracker's code or checkpoint is not in models/ (no download in this suite)")
else:
    from kinetrace.tracker import PointSpec, TrackingWorker  # noqa: E402
    from kinetrace.video_source import FrameCache  # noqa: E402
    VID = os.path.join(ROOT, "test600.mp4")
    if not os.path.exists(VID + ".gt.npz"):
        subprocess.run([sys.executable, os.path.join(ROOT, "make_test_video.py"), VID, "--seed", "0"], check=True)
    GT = np.load(VID + ".gt.npz")["gt"]
    n = 24
    tracks = np.full((n, GT.shape[1], 2), np.nan, np.float32)
    ev = {"error": None, "finished": None}
    specs = [PointSpec(i, np.asarray(s, np.float32).copy()) for i, s in enumerate(GT[0])]
    w = TrackingWorker(VID, 0, None, None, FrameCache(128 * 1024 ** 2), n, refine=True, specs=specs,
                       roi=True, autopause=False, point_backend="alltracker")
    w.chunk_ready.connect(lambda w0, tr, vi, cf, m, f: tracks.__setitem__(slice(w0, w0 + tr.shape[0]), tr))
    w.finished_ok.connect(lambda last, p: ev.update(finished=(last, p)))
    w.error.connect(lambda m: ev.update(error=m))
    w.run()
    assert ev["error"] is None, ev["error"]
    assert ev["finished"] is not None and ev["finished"][0] == n - 1, ev
    _, dev = atb.get_alltracker()
    assert dev == "cpu", dev
    err = np.linalg.norm(tracks - GT[:n], axis=-1)
    assert np.isfinite(err).all(), "every frame tracked"
    assert np.nanmean(err) < 3.0 and np.nanmax(err) < 6.0, (np.nanmean(err), np.nanmax(err))
    ok(f"24 frames tracked on the CPU, mean {np.nanmean(err):.2f} px vs GT (max {np.nanmax(err):.2f})")

# ------------------------------------------ [6] run.bat in a folder of any name
print("[6] run.bat repairs a moved folder whatever the folder is called (X43, X50)")
_BASE = os.path.dirname(getattr(sys, "_base_executable", sys.executable))
if os.name != "nt":
    ok("skipped: run.bat runs on Windows only")
elif not (os.path.isdir(os.path.join(_BASE, "DLLs")) and os.path.isdir(os.path.join(_BASE, "Lib", "venv"))):
    ok(f"skipped: this Python's base ({_BASE}) is not laid out like the private Python run.bat makes")
else:
    import shutil
    import time
    from pathlib import Path
    SCR = Path(OUT) / "portable_runbat"
    NAMES = ("plain", "t (x)", "a & b", "bang!", "100%", "c^d", "José", "日本語")
    shutil.rmtree(SCR, ignore_errors=True)

    def _folder() -> Path:
        """SCR/old/K: the real run.bat, a REAL private Python (a copy of this interpreter's base, without
        site-packages and tests; X50 needs one that writes pyvenv.cfg) and a venv made from it, a stub
        `kinetrace` that only notes which venv started it (no shortcut, no Start menu)."""
        k = SCR / "old" / "K"
        src, base = Path(_BASE), k / ".venv" / "base"
        base.mkdir(parents=True)
        for f in [src / "python.exe", *src.glob("*.dll")]:
            shutil.copy(f, base / f.name)
        shutil.copytree(src / "DLLs", base / "DLLs")
        shutil.copytree(src / "Lib", base / "Lib", ignore=shutil.ignore_patterns(
            "site-packages", "__pycache__", "test", "idlelib", "tkinter", "turtledemo"))
        subprocess.run([str(base / "python.exe"), "-I", "-m", "venv", "--without-pip", str(k / ".venv")],
                       check=True, capture_output=True, timeout=120)
        (k / ".venv" / "kinetrace-install.json").write_text("{}")
        (k / "models" / "alltracker" / "nets").mkdir(parents=True)
        (k / "models" / "alltracker" / "nets" / "alltracker.py").write_text("")
        (k / "kinetrace").mkdir()
        (k / "kinetrace" / "__init__.py").write_text("")
        (k / "kinetrace" / "winapp.py").write_text("")
        (k / "kinetrace" / "__main__.py").write_text(
            "import sys\nopen('started.txt', 'a', encoding='utf-8').write(sys.prefix + '\\n')\n")
        shutil.copy(os.path.join(ROOT, "run.bat"), k / "run.bat")
        return k

    def _run_bat(k: Path) -> tuple[int, str, bytes, list]:
        p = subprocess.run('cmd /c ""' + str(k / "run.bat") + '""', cwd=str(k), stdin=subprocess.DEVNULL,
                           capture_output=True, timeout=120)
        started = k / "started.txt"
        return p.returncode, (p.stdout + p.stderr).decode("utf-8", "replace"), \
            (k / ".venv" / "pyvenv.cfg").read_bytes(), \
            started.read_text(encoding="utf-8").splitlines() if started.exists() else []

    try:
        bad, prev = [], SCR / "old"
        _folder()
        for name in NAMES:              # the user's gesture: move the folder, double-click run.bat twice
            for wait in range(40):      # a just-ended python.exe can hold the folder for a moment
                try:
                    os.rename(prev, SCR / name)
                    break
                except PermissionError:
                    if wait == 39:
                        raise
                    time.sleep(0.25)
            prev, k = SCR / name, SCR / name / "K"
            rc, out, cfg, started = _run_bat(k)
            lines = dict(ln.split(" = ", 1) for ln in cfg.decode("utf-8", "replace").splitlines() if " = " in ln)
            base = str(k / ".venv" / "base")
            if not ("Folder was moved - relink" in out and "unexpected" not in out.lower()
                    and lines.get("home") == base and lines.get("executable") == base + "\\python.exe"
                    and started == [str(k / ".venv")]):
                bad.append(f"'{name}' first run: rc {rc}, {out.strip()[-200:]!r}, pyvenv.cfg {cfg[:120]!r}, "
                           f"app started from {started}")
            else:
                rc, out, cfg2, started = _run_bat(k)
                if "relink" in out or cfg2 != cfg or started != [str(k / ".venv")] * 2:
                    bad.append(f"'{name}' second run: rc {rc}, {out.strip()[-200:]!r}, app started from {started}")
            (k / "started.txt").unlink(missing_ok=True)
        assert not bad, "run.bat did not repair the moved folder: " + " | ".join(bad)
        ok("moved to " + ", ".join(ascii(n) for n in NAMES) + ": one run.bat relinks and starts the app, "
           "the next starts it without relinking")
    finally:
        shutil.rmtree(SCR, ignore_errors=True)

# ------------------------------------- [7] the error log's lock on Mac / Linux
print("[7] Mac / Linux: a log lock another window holds is given up (X48)")
if os.name == "nt":
    ok("skipped: fcntl locks exist on Mac / Linux only (verify_crashlog emulates them on every OS)")
else:
    import time
    from kinetrace import crashlog
    _lock = os.path.join(OUT, "portable_posix.lock")
    holder = subprocess.Popen([sys.executable, "-c",
                               "import fcntl, os, sys, time\n"
                               "fd = os.open(sys.argv[1], os.O_RDWR | os.O_CREAT)\n"
                               "fcntl.flock(fd, fcntl.LOCK_EX)\n"
                               "print('held', flush=True)\n"
                               "time.sleep(6)\n", _lock], stdout=subprocess.PIPE, text=True)
    saved_tries = crashlog._LOCK_TRIES
    try:
        assert holder.stdout.readline().strip() == "held", "the other process holds the lock"
        crashlog._LOCK_TRIES = 20
        t0 = time.perf_counter()
        with crashlog._shared_lock(_lock):
            waited = time.perf_counter() - t0
        assert 0.5 < waited < 2.5, f"given up after the tries (~1 s), waited {waited:.1f} s"
    finally:
        crashlog._LOCK_TRIES = saved_tries
        holder.kill()
        holder.wait()
    ok(f"a real flock held by another process: given up after {waited:.1f} s (20 tries)")

print("verify_portable PASSED")
