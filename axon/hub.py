"""Public Hugging Face imports. Pin revisions and verify every file before discovery."""

import hashlib
import re
import shutil
import time
from pathlib import Path

import httpx
from huggingface_hub import HfApi, hf_hub_url
from huggingface_hub.utils import validate_repo_id

from . import jobs, paths
from .catalog import HF_FILES, SHARD, catalog, inspect, shards

STARTER = "Qwen/Qwen2.5-0.5B-Instruct-GGUF"
STARTER_FILE = "qwen2.5-0.5b-instruct-q4_k_m.gguf"
STARTER_REV = "9217f5db79a29953eb74d5343926648285ec7e67"
NOTICES = {"LICENSE", "LICENSE.md", "README.md", "NOTICE", "LICENSE.txt"}


def search(query: str, limit: int = 8):
    """Public metadata only. Download counts are a discovery aid, never an edit-quality score."""
    query = " ".join(query.split())
    if not 2 <= len(query) <= 120 or not 1 <= limit <= 30:
        raise ValueError("Use 2–120 characters and request 1–30 search results")
    try:
        matches = HfApi(endpoint="https://huggingface.co").list_models(
            search=query, gated=False, sort="downloads", limit=limit, token=False
        )
        results = []
        for item in matches:
            tags = set(item.tags or [])
            results.append(
                {
                    "repo": item.id,
                    "downloads": item.downloads or 0,
                    "format": "GGUF"
                    if "gguf" in tags or item.id.lower().endswith("gguf")
                    else "safetensors"
                    if "safetensors" in tags
                    else None,
                    "license": next((t[8:] for t in sorted(tags) if t.startswith("license:")), None),
                }
            )
        return results
    except Exception as exc:
        raise ValueError(
            "Cannot reach Hugging Face search. Check the connection and try again"
        ) from exc


def matching_local(choice, library, check=None):
    """Match the whole checkpoint. Never assume that similar file names mean identical weights."""
    from .pipeline import file_identity

    items = {Path(it["file"]).name: it for it in choice["files"] if it["file"] not in NOTICES}
    for model in library:
        files = {f.name: f for f in model.files if f.name != "axon-source.json"}
        if not items or items.keys() != files.keys():
            continue
        try:
            if any(files[name].stat().st_size != item["size"] for name, item in items.items()):
                continue
            for name, item in items.items():
                if len(item["digest"]) == 64:
                    identity = file_identity(files[name], check)
                    if not identity or identity["sha256"] != item["digest"]:
                        break
                elif check is None and item["size"] > 8 << 20:
                    break
                elif not valid(files[name], item, check or (lambda: None)):
                    break
            else:
                return model
        except OSError:
            continue
    return None


def options(repo, revision=None):
    validate_repo_id(repo)
    if "/" not in repo:
        raise ValueError("Use the Hugging Face owner/repository identifier")
    if revision and not re.fullmatch("[a-f0-9]{40}", revision):
        raise ValueError("Expected a pinned Hugging Face revision")
    try:
        info = HfApi(endpoint="https://huggingface.co").model_info(
            repo, files_metadata=True, revision=revision, token=False, timeout=15
        )
    except Exception as exc:
        raise ValueError(
            "Cannot read that public repository. Check the identifier and connection"
        ) from exc
    entries = {}
    for s in info.siblings:
        name = s.rfilename
        if not re.fullmatch(r"[a-zA-Z0-9._ +()/-]+", name) or any(
            t in {"", ".", ".."} for t in name.split("/")
        ):
            continue
        if s.size is None or s.size < 0:
            continue
        hashvalue = s.lfs.sha256 if s.lfs else s.blob_id
        if not hashvalue:
            continue
        entries[name] = {"file": name, "size": s.size, "digest": hashvalue}
    choices = []

    def add(key, files):
        if not files or not all(f in entries for f in files):
            return
        files = files + sorted(NOTICES.intersection(entries))
        choices.append(
            {
                "key": key,
                "bytes": sum(entries[f]["size"] for f in files),
                "files": [entries[f] for f in files],
            }
        )

    for name in sorted(entries):
        if not name.lower().endswith(".gguf") or any(
            w in name.lower() for w in ["mmproj", "adapter", "lora", "patch", "imatrix"]
        ):
            continue
        part = SHARD.search(name)
        if part and (int(part[1]) != 1 or int(part[2]) > 512):
            continue
        add(name, [str(p) for p in shards(Path(name))])
    weights = sorted(f for f in entries if re.fullmatch(r"model(-\d+-of-\d+)?\.safetensors", f))
    if weights and "config.json" in entries:
        add("safetensors", weights + sorted(HF_FILES.intersection(entries)))
    library = catalog()
    for choice in choices:
        if local := matching_local(choice, library):
            choice["local_model"] = local.public()
    return {"repo": repo, "revision": info.sha, "choices": sorted(choices, key=lambda a: a["bytes"])}


def start_download(repo, key, revision=None):
    result = options(repo, revision)
    option = next((x for x in result["choices"] if x["key"] == key), None)
    if not option:
        raise ValueError("Choose a complete GGUF model or a safetensors checkpoint from this revision")
    paths.prepare()
    return jobs.submit(
        {
            "kind": "download",
            "repo": repo,
            "name": repo.split("/")[-1],
            "revision": result["revision"],
            "download": option,
        }
    )


def valid(file, item, check):
    if not file.exists() or file.stat().st_size != item["size"]:
        return False
    if len(item["digest"]) == 64:
        h = hashlib.sha256()
    else:
        h = hashlib.sha1(f"blob {item['size']}\0".encode(), usedforsecurity=False)
    with file.open("rb") as f:
        for chunk in iter(lambda: f.read(4 << 20), b""):
            check()
            h.update(chunk)
    return h.hexdigest() == item["digest"]


def fetch(client, url, file, item, check, report):
    if valid(file, item, check):
        return
    if file.exists() and file.stat().st_size >= item["size"]:
        file.unlink()
    for attempt in range(4):
        check()
        offset = file.stat().st_size if file.exists() else 0
        headers = {"Accept-Encoding": "identity"}
        if offset:
            headers["Range"] = f"bytes={offset}-"
        try:
            with client.stream("GET", url, headers=headers) as response:
                response.raise_for_status()
                if response.status_code == 206:
                    if not response.headers.get("content-range", "").startswith(f"bytes {offset}-"):
                        raise ValueError("Download server returned the wrong offset")
                else:
                    offset = 0
                with file.open("ab" if offset else "wb") as stream:
                    for part in response.iter_bytes(256 * 1024):
                        check()
                        offset += len(part)
                        if offset > item["size"]:
                            raise ValueError("Unexpected download size")
                        stream.write(part)
                        report(offset)
            if valid(file, item, check):
                return
            if offset >= item["size"]:
                file.unlink(missing_ok=True)
        except httpx.HTTPError as exc:
            if attempt == 3:
                raise ValueError(f"Transfer interrupted for {item['file']}. Resume to retry") from exc
        time.sleep(2**attempt)
    raise ValueError(f"Could not verify {item['file']}. Resume to retry")


def download(job):
    detail = job.data
    repo, revision = detail["repo"], detail["revision"]
    spec = detail["download"]
    key = spec["key"]
    job.update("verify", 0.01, "Checking for matching local files")
    if local := matching_local(spec, catalog(), job.check):
        job.update(
            "verify",
            0.99,
            "Verified existing local model",
            model=local.public(),
            reused=True,
            transferred=0,
        )
        return
    folder = (
        repo.replace("/", "--")
        + "-"
        + revision[:8]
        + "-"
        + hashlib.sha256(key.encode()).hexdigest()[:8]
    )
    dest = paths.MODELS / folder
    staging = job.root / "partial"
    partial_size = sum(
        min(f.stat().st_size, it["size"])
        for it in spec["files"]
        if (f := staging / it["file"]).is_file()
    )
    if (
        not dest.exists()
        and spec["bytes"] - partial_size > shutil.disk_usage(paths.HOME).free - 1024**3
    ):
        raise ValueError("Not enough disk space for this model")
    done = 0
    last = 0.0
    with httpx.Client(timeout=40, follow_redirects=True) as client:
        for item in spec["files"]:
            src = item["file"]
            file = (dest if dest.exists() else staging) / src
            file.parent.mkdir(parents=True, exist_ok=True)

            def report(n, src=src, done=done):
                nonlocal last
                if time.monotonic() - last > 0.5:
                    last = time.monotonic()
                    job.update(
                        "download",
                        min(0.98, (done + n) / max(spec["bytes"], 1)),
                        "Downloading " + src,
                        transferred=done + n,
                        total=spec["bytes"],
                    )

            if dest.exists():
                if not valid(file, item, job.check):
                    raise ValueError("An existing local import differs from this revision")
            else:
                fetch(
                    client,
                    hf_hub_url(repo, src, revision=revision, endpoint="https://huggingface.co"),
                    file,
                    item,
                    job.check,
                    report,
                )
            done += item["size"]
    job.check()

    def entry(root):
        return root if key == "safetensors" else root / key

    if not dest.exists():
        inspect(entry(staging))
        paths.write_json(
            staging / "axon-source.json", {"repo": repo, "revision": revision, "files": spec["files"]}
        )
        staging.rename(dest)
    model = inspect(entry(dest))
    job.update(
        "verify", 0.99, "Model verified", model=model.public(), transferred=done, total=spec["bytes"]
    )
