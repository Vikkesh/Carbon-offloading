"""Download every third-party input at a pinned version and record its provenance.

Sources are listed in docs/SCOPE.md section 11. Each saved file gets an entry in a
provenance.json next to it: source URL, licence, retrieval time (UTC), size and SHA-256.

Usage:  .venv/bin/python scripts/fetch_data.py [--force]
"""
import argparse
import base64
import datetime
import hashlib
import io
import json
import shutil
import tarfile
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
THIRD_PARTY = ROOT / "third_party"

# EuroSys'24 artifact (Sukprasert et al.): Electricity Maps hourly carbon (2020-2022) and GCP latency.
EUROSYS_REPO = "umassos/decarbonization-potential"
EUROSYS_COMMIT = "3493a63016bd2aaa71cae1f33809576786b331d4"
EUROSYS_FILES = {
    "shared_data/combined_carbon.csv": (
        RAW / "carbon" / "combined_carbon.csv",
        "Apache-2.0 (repository); carbon data originally from Electricity Maps"),
    "shared_data/raw_gcp_latency.csv": (
        RAW / "latency" / "raw_gcp_latency.csv", "Apache-2.0 (repository)"),
    "shared_data/gcp_dc_zonecode_mapper.json": (
        RAW / "latency" / "gcp_dc_zonecode_mapper.json", "Apache-2.0 (repository)"),
}

# Alibaba microservices trace v2021 (Luo et al., SoCC'21), reshuffled by Huye et al. (ICPE'24) so that
# each request's rows sit in one file, as CASPER needs. Two of its 1,999 files are used.
ALIBABA_DATASET = "doi:10.7910/DVN/RXIC9Z"
DATAVERSE_FILE_URL = "https://dataverse.harvard.edu/api/access/datafile/{}"
ALIBABA_FILES = {  # Dataverse file id -> (file name, MD5 published by Dataverse)
    9857129: ("partition_id=100.csv.gz", "a8e40634a45e47b52c7e58ea0a70529a"),
    9856938: ("partition_id=101.csv.gz", "2ee37e9c1c8795d229e42828c7e65c6e"),
}
ALIBABA_LICENCE = "CC0 1.0 (reshuffled copy by Huye et al.); original trace by Alibaba, cite Luo et al., SoCC 2021"

# CASPER (Huye et al., ICPE'24) repairs broken call graphs; scripts/repair_alibaba.py runs it unmodified.
CASPER_REPO = "docc-lab/casper"
CASPER_COMMIT = "14ce665378d61628f8e709a84868e1fc8c5663a5"
CASPER_LICENCE = "No licence file; fetched for research use, never redistributed (cite Huye et al., ICPE 2024)"
CASPER_FILES = {name: (THIRD_PARTY / "casper" / name, CASPER_LICENCE)
                for name in ("trace_builder.py", "process_traces.py", "README.md")}

# daggen synthetic DAG generator, built from source.
DAGGEN_REPO = "frs69wq/daggen"
DAGGEN_COMMIT = "b981d0e368216a5290b45d9baafbc6b4f721c794"
DAGGEN_LICENCE = "LGPL-2.1"

# GiPH (Hu et al., MLSys 2023), the learned method; used unmodified, our changes live in methods/giph/.
GIPH_REPO = "uidmice/placement-rl"
GIPH_COMMIT = "427caced16988f0f7c22b7dcceea59fa472dbc34"
GIPH_LICENCE = "MIT"


USER_AGENT = "carbon_offloading-fetch/1.0"  # Dataverse rejects Python's default user agent


def _open(url):
    return urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": USER_AGENT}), timeout=120)


def _get(url):
    with _open(url) as response:
        return response.read()


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def _record(provenance, path, **fields):
    entry = {"size_bytes": path.stat().st_size, "sha256": _sha256(path), "retrieved_utc": _now()}
    entry.update(fields)
    provenance[str(path.relative_to(ROOT))] = entry


def fetch_github_files(repo, commit, files, provenance, force):
    """Fetch files from a pinned commit via the GitHub API.

    `files` maps a repository path to (destination, licence). The API is used because
    raw.githubusercontent.com is unreachable from the development network. Each blob is
    verified against its git object hash before saving.
    """
    tree_url = "https://api.github.com/repos/{}/git/trees/{}?recursive=1".format(repo, commit)
    tree = {t["path"]: t["sha"] for t in json.loads(_get(tree_url))["tree"]}
    for repo_path, (dest, licence) in files.items():
        if dest.exists() and not force:
            print("exists, skipping:", dest.relative_to(ROOT))
            continue
        blob_sha = tree[repo_path]
        blob_url = "https://api.github.com/repos/{}/git/blobs/{}".format(repo, blob_sha)
        content = base64.b64decode(json.loads(_get(blob_url))["content"])
        git_hash = hashlib.sha1(b"blob %d\0" % len(content) + content).hexdigest()
        if git_hash != blob_sha:
            raise ValueError("hash mismatch for {}".format(repo_path))
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(content)
        _record(provenance, dest, source="https://github.com/{}/blob/{}/{}".format(repo, commit, repo_path),
                git_blob_sha=blob_sha, licence=licence)
        print("saved:", dest.relative_to(ROOT))


def fetch_dataverse_files(files, provenance, force):
    """Stream Alibaba trace files from Harvard Dataverse, checking each against its published MD5."""
    for file_id, (name, md5) in files.items():
        dest = RAW / "alibaba" / name
        if dest.exists() and not force:
            print("exists, skipping:", dest.relative_to(ROOT))
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        url = DATAVERSE_FILE_URL.format(file_id)
        digest = hashlib.md5()
        with _open(url) as response, open(dest, "wb") as out:
            for block in iter(lambda: response.read(1 << 20), b""):
                digest.update(block)
                out.write(block)
        if digest.hexdigest() != md5:
            dest.unlink()
            raise ValueError("MD5 mismatch for {}".format(name))
        _record(provenance, dest, source=url, dataset=ALIBABA_DATASET, md5=md5, licence=ALIBABA_LICENCE)
        print("saved:", dest.relative_to(ROOT))


def fetch_repository(name, repo, commit, licence, provenance, force):
    """Download a repository's source at a pinned commit into third_party/<name> (unmodified)."""
    dest = THIRD_PARTY / name
    if dest.exists() and not force:
        print("exists, skipping:", dest.relative_to(ROOT))
        return
    url = "https://codeload.github.com/{}/tar.gz/{}".format(repo, commit)
    archive = _get(url)
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    with tarfile.open(fileobj=io.BytesIO(archive), mode="r:gz") as tar:
        for member in tar.getmembers():
            parts = Path(member.name).parts[1:]  # drop the top-level "<repo>-<commit>/" folder
            if not parts or not member.isfile():
                continue
            target = dest.joinpath(*parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(tar.extractfile(member).read())
    provenance["third_party/" + name] = {
        "source": url, "commit": commit, "licence": licence,
        "archive_sha256": hashlib.sha256(archive).hexdigest(), "retrieved_utc": _now(),
    }
    print("saved:", dest.relative_to(ROOT))


def _load(path):
    return json.loads(path.read_text()) if path.exists() else {}


def _save(path, provenance):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(provenance, indent=2, sort_keys=True) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--force", action="store_true", help="re-download files that already exist")
    args = parser.parse_args()

    data_provenance_path = RAW / "provenance.json"
    code_provenance_path = THIRD_PARTY / "provenance.json"
    data_provenance = _load(data_provenance_path)
    code_provenance = _load(code_provenance_path)

    downloads = [
        ("carbon and latency data (GitHub)", fetch_github_files,
         (EUROSYS_REPO, EUROSYS_COMMIT, EUROSYS_FILES, data_provenance, args.force)),
        ("daggen (GitHub)", fetch_repository,
         ("daggen", DAGGEN_REPO, DAGGEN_COMMIT, DAGGEN_LICENCE, code_provenance, args.force)),
        ("GiPH (GitHub)", fetch_repository,
         ("giph", GIPH_REPO, GIPH_COMMIT, GIPH_LICENCE, code_provenance, args.force)),
        ("CASPER (GitHub)", fetch_github_files,
         (CASPER_REPO, CASPER_COMMIT, CASPER_FILES, code_provenance, args.force)),
        ("Alibaba call graphs (Harvard Dataverse)", fetch_dataverse_files,
         (ALIBABA_FILES, data_provenance, args.force)),
    ]
    failed = []
    for name, fetch, arguments in downloads:  # one source being down doesn't hold up the others
        try:
            fetch(*arguments)
        except urllib.error.URLError as error:
            failed.append("{}: {}".format(name, error))

    _save(data_provenance_path, data_provenance)
    _save(code_provenance_path, code_provenance)
    if failed:
        raise SystemExit("not downloaded, run this script again later:\n  " + "\n  ".join(failed))


if __name__ == "__main__":
    main()
