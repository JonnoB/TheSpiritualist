"""Run the multi-model sampling grid on the GT paragraph crops, one stage at a time.

Every sample is its own request, since Doubleword rejects `n`. Requests carry
a signed link to the crop in the project's R2 bucket rather than the image
itself, so each image is uploaded once (by upload_images.py, before the grid)
and a stage's input is ~1 KB per request rather than ~4/3 of the PNG -- about
2 GB for the whole grid instead of ~425 GB. Links expire after 7 days: a stage
must be submitted within a week of being built (retries are rebuilt, so they
get fresh links). `--base64` restores inline images.

The grid is split into stages -- one model x DPI x temperature -- and each stage
is built, submitted and then has its input files deleted once Doubleword has
confirmed every upload. Inputs are fully reproducible from the crops, the
manifest and the settings recorded in the stage's stage.json, and the uploaded
copy is what Doubleword processes; the crops themselves are never touched.

The work is delegated to the existing scripts -- build_selfconsistency_manifest.py,
build_batch.py, submit_batch.py, download_results.py -- run as subprocesses, so
this file only decides what to run, checks disk space, and records state.

Grid (see GRID below): 3 models x 7 DPIs x {greedy, T 0.1, 0.5, 0.8, 1.0 at
k=20}, plus a small T=2 arm at 300 DPI (k=5). Each model runs at its own
recommended sampling settings: LightOn keeps its preset's top_p=0.9, the others
are sent top_p=1. Stage outputs go to output/ocr_batches/sc_<preset>_<dpi>_t<T>,
the names the medoid notebook's `grid` run set reads.

Commands:
    plan       List every stage with its state and estimated input size.
    submit     Build, submit and clear inputs for pending stages, in order,
               while free disk space allows. Safe to re-run: submitted stages
               are skipped and an interrupted stage resumes.
    download   Poll submitted stages and download finished results; merge any
               finished retry batches into their stage.
    retry      For downloaded stages missing results (failed batches or failed
               requests), build and submit just the missing requests.

Usage:
    uv run scripts/pipeline/upload_images.py   # once, after the crops are built
    uv run scripts/experiments/models/run_grid.py plan
    uv run scripts/experiments/models/run_grid.py submit [--max-stages N] [--min-free-gb 50]
    uv run scripts/experiments/models/run_grid.py download
    uv run scripts/experiments/models/run_grid.py retry

Filters for every command: --model PRESET [...], --dpi N [...], --temp T [...].
--base64 (plan/submit/retry) sends images inline instead of as links.
--concurrency N (submit/retry, default 32) sets how many chunks upload at once.

`submit` never waits for results: a stage's inputs are deleted as soon as its
upload is confirmed and the next stage starts. So the whole grid can be uploaded
in one run and downloaded later; batches have a 24-hour completion window, and
any that expire are picked up by `retry`.

Each command takes its own lock (output/ocr_batches/.grid.<command>.lock), so two
copies of the same command cannot run together -- two submits would upload the
same stages twice -- while `download` can run during a long `submit`: download
only touches stages whose upload has finished, submit only pending ones.
"""
# /// script
# requires-python = ">=3.10"
# dependencies = ["pandas", "tqdm"]
# ///

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "scripts" / "pipeline"))
from build_results import load_results  # noqa: E402

CROPS_MANIFEST = PROJECT_ROOT / "data" / "gt_paragraphs" / "manifest.csv"
CROPS_BUILD_INFO = PROJECT_ROOT / "data" / "gt_paragraphs" / "build_info.json"
IMAGE_KEYS = PROJECT_ROOT / "data" / "gt_paragraphs" / "image_keys.csv"
MANIFEST_DIR = PROJECT_ROOT / "data" / "sc_grid"
OCR_ROOT = PROJECT_ROOT / "output" / "ocr_batches"
LOCK = OCR_ROOT / ".grid.{command}.lock"

MODELS = {
    # preset -> extra build_batch arguments (each model's recommended sampling)
    "olmocr": ["--top-p", "1"],
    "deepseek-ocr": ["--top-p", "1"],
    "lightonocr": [],  # preset keeps top_p=0.9
}
DPIS = [100, 120, 140, 160, 200, 240, 300]
K = 20
# (temperature, samples, DPIs) in submission order: greedy and T=1 first, so
# the core comparison is complete earliest; the T=2 arm last.
GRID = (
    [(0.0, 1, DPIS), (1.0, K, DPIS), (0.5, K, DPIS), (0.8, K, DPIS), (0.1, K, DPIS)]
    + [(2.0, 5, [300])]
)
B64 = 4 / 3  # base64 inflation of the PNG bytes in each request
LINK_REQUEST_BYTES = 1500  # one request line carrying a signed link, generously
# Doubleword fetches every linked image while accepting a file, ~0.33 s each and
# one at a time, but accepts separate files in parallel. So link-mode stages are
# cut into small chunks (~2 minutes each to accept) uploaded many at once.
LINK_CHUNK_REQUESTS = 400


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def run(cmd: list[str]) -> None:
    print("  $", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=PROJECT_ROOT, check=True)


def stages(args) -> list[dict]:
    out = []
    for temp, k, dpis in GRID:
        for dpi in dpis:
            for model in MODELS:
                if args.model and model not in args.model:
                    continue
                if args.dpi and dpi not in args.dpi:
                    continue
                if args.temp and temp not in args.temp:
                    continue
                name = f"sc_{model}_{dpi}_t{temp:g}"
                out.append({"name": name, "model": model, "dpi": dpi, "temp": temp, "k": k, "root": OCR_ROOT / name})
    return out


FAILED = {"failed", "expired", "cancelled"}


def chunk_state(root: Path) -> str:
    """not built | built | partly submitted | submitted (still running) |
    downloaded | finished with failures (every chunk downloaded or failed)."""
    bj = root / "batches.json"
    if not bj.exists():
        return "not built"
    statuses = {c["status"] for c in json.loads(bj.read_text())}
    if statuses == {"built"}:
        return "built"
    if "built" in statuses:
        return "partly submitted"
    if statuses == {"downloaded"}:
        return "downloaded"
    if statuses <= {"downloaded"} | FAILED:
        return "finished with failures"
    return "submitted"


def state(stage: dict) -> str:
    return chunk_state(stage["root"])


FINISHED = ("downloaded", "finished with failures")


_crop_bytes = None


def estimate_gb(stage: dict) -> float:
    global _crop_bytes
    if not BASE64:
        return stage["k"] * len(crop_ids()) * LINK_REQUEST_BYTES / 1e9
    if _crop_bytes is None:
        m = pd.read_csv(CROPS_MANIFEST)
        m["b"] = [os.path.getsize(PROJECT_ROOT / p) for p in m.crop_path]
        _crop_bytes = m.groupby("dpi").b.sum()
    return float(_crop_bytes[stage["dpi"]]) * B64 * stage["k"] / 1e9


_crop_ids = None


def crop_ids() -> list:
    """Base crop ids at one DPI (every DPI has the same set)."""
    global _crop_ids
    if _crop_ids is None:
        m = pd.read_csv(CROPS_MANIFEST, usecols=["custom_id", "dpi"])
        _crop_ids = list(m[m.dpi == m.dpi.iloc[0]].custom_id)
    return _crop_ids


BASE64 = False  # set from --base64 in main()
UPLOAD_CONCURRENCY = 32  # set from --concurrency in main()


def check_image_keys() -> None:
    """Links point at whatever was uploaded, so refuse keys older than the crops."""
    if BASE64:
        return
    if not IMAGE_KEYS.exists():
        raise SystemExit(f"{IMAGE_KEYS} not found: run scripts/pipeline/upload_images.py first (or pass --base64).")
    if IMAGE_KEYS.stat().st_mtime < CROPS_BUILD_INFO.stat().st_mtime:
        raise SystemExit(
            f"{IMAGE_KEYS} predates the crop build ({CROPS_BUILD_INFO}): its links would send the old "
            "crops. Re-run scripts/pipeline/upload_images.py."
        )


def free_gb() -> float:
    return shutil.disk_usage(OCR_ROOT).free / 1e9


def manifest_for(dpi: int, k: int) -> Path:
    """The (dpi, k) sample manifest, built once; refuses if the crops changed."""
    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
    recorded = MANIFEST_DIR / "crops_build_info.json"
    if recorded.exists() and sha256(recorded) != sha256(CROPS_BUILD_INFO):
        raise SystemExit(
            f"The crops in {CROPS_BUILD_INFO.parent} were rebuilt after the grid's manifests were made "
            f"({recorded} differs). Submitted stages would no longer match their reference text; "
            "see 'Rules that keep crops and ground truth matched' in the README."
        )
    path = MANIFEST_DIR / f"manifest_{dpi}_k{k}.csv"
    if not path.exists():
        run(
            [
                "uv", "run", "scripts/experiments/dpi/build_selfconsistency_manifest.py",
                "--dpi-manifest", str(CROPS_MANIFEST.relative_to(PROJECT_ROOT)),
                "--dpi", str(dpi), "--samples", str(k),
                "--output", str(path.relative_to(PROJECT_ROOT)),
            ]
        )
    return path


def build_args(stage: dict, manifest: Path, root: Path) -> list[str]:
    return [
        "uv", "run", "scripts/pipeline/build_batch.py", "--no-resize",
        "--model", stage["model"],
        "--manifest", str(manifest.relative_to(PROJECT_ROOT)),
        "--temperature", f"{stage['temp']:g}",
        *MODELS[stage["model"]],
        *([] if BASE64 else ["--image-keys", str(IMAGE_KEYS.relative_to(PROJECT_ROOT)),
                             "--chunk-requests", str(LINK_CHUNK_REQUESTS)]),
        "--output-root", str(root.relative_to(PROJECT_ROOT)),
    ]


def submit_and_clear(root: Path, record: dict) -> None:
    """Submit every built chunk of `root`, then delete its inputs once all
    chunks carry an uploaded file id."""
    run(["uv", "run", "scripts/pipeline/submit_batch.py", "--output-root", str(root.relative_to(PROJECT_ROOT)),
         "--concurrency", str(UPLOAD_CONCURRENCY)])
    chunks = json.loads((root / "batches.json").read_text())
    if any(c["status"] == "built" or not c.get("input_file_id") for c in chunks):
        raise SystemExit(f"{root.name}: some chunks did not upload; re-run submit to retry them (inputs kept).")
    record["submitted_at"] = now()
    record["input_gb"] = round(sum(p.stat().st_size for p in (root / "input").glob("*.jsonl")) / 1e9, 2)
    shutil.rmtree(root / "input")
    record["inputs_deleted_at"] = now()
    (root / "stage.json").write_text(json.dumps(record, indent=2))
    print(f"  {root.name}: submitted, {record['input_gb']} GB of inputs deleted; {free_gb():.0f} GB free")


def cmd_plan(args) -> None:
    rows = [
        {"stage": s["name"], "k": s["k"], "state": state(s), "est_GB": round(estimate_gb(s), 1)}
        for s in stages(args)
    ]
    df = pd.DataFrame(rows)
    pd.set_option("display.max_rows", 500)
    print(df.to_string(index=False))
    pending = df[df.state.isin(["not built", "built", "partly submitted"])]
    print(
        f"\n{len(df)} stages: {(df.state == 'downloaded').sum()} downloaded, "
        f"{(df.state == 'finished with failures').sum()} finished with failures (run retry), "
        f"{(df.state == 'submitted').sum()} running, {len(pending)} pending "
        f"({pending.est_GB.sum():.0f} GB to build, never more than {df.est_GB.max():.1f} GB at once). "
        f"{free_gb():.0f} GB free."
    )


def cmd_submit(args) -> None:
    check_image_keys()
    done = 0
    for s in stages(args):
        st = state(s)
        if st in ("submitted",) + FINISHED:
            continue
        if args.max_stages is not None and done >= args.max_stages:
            break
        root = s["root"]
        if st == "not built":
            need = estimate_gb(s) * 1.1 + args.min_free_gb
            if free_gb() < need:
                print(f"Stopping before {s['name']}: {free_gb():.0f} GB free, need {need:.0f} GB "
                      f"({estimate_gb(s):.1f} GB stage + {args.min_free_gb} GB margin).")
                break
            manifest = manifest_for(s["dpi"], s["k"])
            cmd = build_args(s, manifest, root)
            print(f"\n=== {s['name']}: build ({estimate_gb(s):.1f} GB est.)", flush=True)
            run(cmd)
            record = {
                "stage": s["name"], "model": s["model"], "dpi": s["dpi"], "temperature": s["temp"], "k": s["k"],
                "manifest": str(manifest.relative_to(PROJECT_ROOT)),
                "crops_build_info_sha256": sha256(CROPS_BUILD_INFO),
                "build_command": cmd, "built_at": now(),
            }
            (root / "stage.json").write_text(json.dumps(record, indent=2))
        else:
            print(f"\n=== {s['name']}: resuming ({st})", flush=True)
            record = json.loads((root / "stage.json").read_text())
        print(f"=== {s['name']}: submit", flush=True)
        submit_and_clear(root, record)
        done += 1
    print(f"\nSubmitted {done} stage(s). {free_gb():.0f} GB free.")


def retry_roots(root: Path) -> list[Path]:
    return sorted(p for p in root.glob("retry_*") if (p / "batches.json").exists())


def cmd_download(args) -> None:
    for s in stages(args):
        root = s["root"]
        if state(s) == "submitted":
            print(f"\n=== {s['name']}: download", flush=True)
            run(["uv", "run", "scripts/pipeline/download_results.py", "--output-root", str(root.relative_to(PROJECT_ROOT))])
        for r in retry_roots(root):
            if chunk_state(r) == "submitted":
                print(f"\n=== {s['name']}/{r.name}: download", flush=True)
                run(["uv", "run", "scripts/pipeline/download_results.py", "--output-root", str(r.relative_to(PROJECT_ROOT))])
            # Merge finished retry outputs into the stage, where the analysis reads them.
            (root / "raw").mkdir(exist_ok=True)
            for f in (r / "raw").glob("*.jsonl") if (r / "raw").exists() else []:
                dest = root / "raw" / f"{r.name}_{f.name}"
                if not dest.exists():
                    shutil.copy(f, dest)


def missing_ids(s: dict) -> list[str]:
    record = json.loads((s["root"] / "stage.json").read_text())
    expected = set(pd.read_csv(PROJECT_ROOT / record["manifest"]).custom_id)
    raw = s["root"] / "raw"
    got = load_results(raw) if raw.exists() and list(raw.glob("*_output.jsonl")) else {}
    ok = {k for k, v in got.items() if v["error"] is None and v["ocr_text"] is not None}
    return sorted(expected - ok)


def cmd_retry(args) -> None:
    check_image_keys()
    for s in stages(args):
        root = s["root"]
        if state(s) not in FINISHED or any(chunk_state(r) not in FINISHED for r in retry_roots(root)):
            continue  # still running, or a retry is already in flight
        missing = missing_ids(s)
        if not missing:
            continue
        record = json.loads((root / "stage.json").read_text())
        r = root / f"retry_{len(retry_roots(root)) + 1}"
        r.mkdir()
        sub = pd.read_csv(PROJECT_ROOT / record["manifest"])
        sub = sub[sub.custom_id.isin(missing)]
        sub.to_csv(r / "manifest.csv", index=False)
        print(f"\n=== {s['name']}: retrying {len(missing)} request(s) -> {r.name}", flush=True)
        cmd = build_args(s, r / "manifest.csv", r)
        run(cmd)
        submit_and_clear(r, {"stage": f"{s['name']}/{r.name}", "build_command": cmd, "built_at": now(), "n_requests": len(missing)})


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["plan", "submit", "download", "retry"])
    parser.add_argument("--model", nargs="+", choices=sorted(MODELS))
    parser.add_argument("--dpi", type=int, nargs="+")
    parser.add_argument("--temp", type=float, nargs="+")
    parser.add_argument("--max-stages", type=int, help="submit: stop after this many stages")
    parser.add_argument("--min-free-gb", type=float, default=50, help="submit: free space to keep after a build")
    parser.add_argument("--base64", action="store_true", help="send images inline instead of as signed R2 links")
    parser.add_argument("--concurrency", type=int, default=32, help="submit/retry: chunk uploads in flight at once")
    args = parser.parse_args()
    global BASE64, UPLOAD_CONCURRENCY
    BASE64, UPLOAD_CONCURRENCY = args.base64, args.concurrency

    if args.command == "plan":
        return cmd_plan(args)
    lock = Path(str(LOCK).format(command=args.command))
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        raise SystemExit(f"{lock} exists: another '{args.command}' is running (or crashed; delete the lock if not).")
    try:
        os.write(fd, f"{os.getpid()} {now()} {args.command}\n".encode())
        {"submit": cmd_submit, "download": cmd_download, "retry": cmd_retry}[args.command](args)
    finally:
        os.close(fd)
        lock.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
