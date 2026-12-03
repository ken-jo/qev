import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import probe_transfer_cvbench as probe  # noqa: E402


def make_rows(task, count):
    return [
        {
            "task": task,
            "idx": i,
            "filename": f"img/2D/{task.lower()}/photo_{i}.png",
            "question": f"How many things {i}?",
            "choices": ["3", "2", "1"],
            "answer": "(B)",
        }
        for i in range(count)
    ]


def test_quota_pairs_parses_task_limits():
    assert probe.quota_pairs("Count=150,Relation=150") == {"Count": 150, "Relation": 150}


def test_select_rows_is_stratified_deterministic_and_hash_ordered():
    rows = make_rows("Count", 40) + make_rows("Relation", 40)
    quotas = {"Count": 5, "Relation": 3}
    first = probe.select_rows(rows, quotas)
    second = probe.select_rows(list(reversed(rows)), quotas)
    assert [r["filename"] for r in first] == [r["filename"] for r in second]
    counts = {}
    for row in first:
        counts[row["task"]] = counts.get(row["task"], 0) + 1
    assert counts == quotas
    hashes = [
        hashlib.sha256(r["filename"].encode()).hexdigest() for r in first if r["task"] == "Count"
    ]
    assert hashes == sorted(hashes)
    pool = [
        hashlib.sha256(r["filename"].encode()).hexdigest() for r in rows if r["task"] == "Count"
    ]
    assert set(hashes) == set(sorted(pool)[:5])


def test_row_to_item_maps_answers_options_and_relative_images():
    row = make_rows("Count", 1)[0]
    item = probe.row_to_item(row, "2d")
    assert item["gold"] == "B"
    assert item["options"] == ["3", "2", "1"]
    assert item["source"] == "cvbench2d"
    assert item["subtask"] == "2d-count"
    assert item["images"] == ["img/2d/count/photo_0.png"]
    assert item["id"] == "cvb-2d-count-photo_0"


def test_probe_help_runs_without_downloading():
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "probe_transfer_cvbench.py"), "--help"],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0
    assert "--quotas" in result.stdout


def test_holdout_manifest_contains_only_digest_metadata_and_digests():
    payload = probe.EXCLUSION_PATH.read_bytes()
    manifest = json.loads(payload)
    assert set(manifest) == {
        "algorithm",
        "canonicalization",
        "revision",
        "count",
        "holdout_sha256",
        "digests",
    }
    assert manifest["algorithm"] == "sha256"
    assert manifest["canonicalization"] == probe.CANONICALIZATION
    assert re.fullmatch(r"[0-9a-f]{40}", manifest["revision"])
    assert re.fullmatch(r"[0-9a-f]{64}", manifest["holdout_sha256"])
    assert manifest["count"] == 80
    assert len(manifest["digests"]) == manifest["count"]
    assert all(re.fullmatch(r"[0-9a-f]{64}", digest) for digest in manifest["digests"])
    assert manifest["digests"] == sorted(set(manifest["digests"]))
    assert probe.load_exclusion(payload) == (manifest["revision"], set(manifest["digests"]))
    key = f'["{manifest["revision"]}",42]'.encode()
    assert probe.item_digest(manifest["revision"], 42) == hashlib.sha256(key).hexdigest()


def test_probe_excludes_before_sampling_and_reports_count_offline(tmp_path, monkeypatch):
    rows = make_rows("Count", 4)
    for row in rows:
        row["image"] = {"bytes": b"image fixture"}
    quota = {"Count": 1}
    excluded = probe.select_rows(rows, quota)[0]
    expected = probe.select_rows([row for row in rows if row != excluded], quota)[0]
    manifest = json.loads(probe.EXCLUSION_PATH.read_bytes())
    revision = manifest["revision"]
    manifest["digests"] = [probe.item_digest(revision, excluded["idx"])]
    manifest["count"] = 1
    exclusion_path = tmp_path / "exclusion.json"
    exclusion_path.write_text(json.dumps(manifest))
    monkeypatch.setattr(probe, "EXCLUSION_PATH", exclusion_path)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    downloads = []

    def cached_shard(*, repo_id, filename, repo_type, revision):
        assert repo_id == probe.REPO_ID
        assert repo_type == "dataset"
        assert revision == manifest["revision"]
        downloads.append(filename)
        return tmp_path / filename

    monkeypatch.setattr(probe, "hf_hub_download", cached_shard)
    monkeypatch.setattr(
        probe, "_parquet_rows", lambda path: rows if path.name == probe.FILES["2d"] else []
    )
    work_dir = tmp_path / "sample"
    work_dir.mkdir()
    items_path = work_dir / "items.jsonl"
    items_path.write_text(json.dumps(probe.row_to_item(excluded, "2d")) + "\n")
    (work_dir / "sample.json").write_text(json.dumps({"quotas": quota, "layout": 2}))

    assert probe.build_sample(work_dir, quota) == (items_path, 1)
    expected_item = probe.row_to_item(expected, "2d")
    assert json.loads(items_path.read_text()) == expected_item
    assert (work_dir / expected_item["images"][0]).read_bytes() == b"image fixture"
    assert not (work_dir / probe.row_to_item(excluded, "2d")["images"][0]).exists()

    output = tmp_path / "report.json"
    monkeypatch.setattr(probe, "load_student", lambda *args, **kwargs: object())
    monkeypatch.setattr(
        probe,
        "evaluate",
        lambda model, group, *args: {"item-cvbench2d": {"n": len(group), "right": 1}},
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "probe_transfer_cvbench.py",
            "--base",
            str(tmp_path),
            "--device",
            "cpu",
            "--work-dir",
            str(work_dir),
            "--quotas",
            "Count=1",
            "--output",
            str(output),
        ],
    )
    probe.main()
    assert json.loads(output.read_text())[0]["excluded_count"] == 1
    assert downloads == list(probe.FILES.values())
