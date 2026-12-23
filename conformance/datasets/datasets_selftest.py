"""`datasets.py self-test`: unit checks for its helpers and commands.

`cli` is the `datasets` module that is running, passed rather than imported:
run as a script it is `__main__`, and an import would load a second copy.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path
from unittest import mock


def check_archive_commands(cli) -> None:
    """`fetch`, `verify`, `extract` and `convert-beir` over two small archives
    under a temporary root, with their descriptor in place of ours."""
    # U+2028 is legal inside a JSON string and is not the end of a line.
    members = {"corpus.jsonl": ('{"_id": "d", "text": "t\u2028u"}\n', "base"),
               "queries.jsonl": ('{"_id": "q", "text": "t"}\n', "queries"),
               "qrels.tsv": ("q\td\t1\n", "qrels")}

    def pack(root: Path, name: str, n: int):
        (root / name).mkdir()
        path = root / name / "a.zip"
        with zipfile.ZipFile(path, "w") as z:
            for member, (body, _) in members.items():
                z.writestr(member, body)
        return cli.Dataset({
            "name": name, "status": "available", "format": "beir", "n": n,
            "files": [{"path": "a.zip", "link": "", "bytes": path.stat().st_size,
                       "sha256": cli.digest(path), "role": "archive"}],
            "extract": {"kind": "zip", "members": [
                {"path": m, "bytes": len(body.encode()), "role": role}
                for m, (body, role) in members.items()]}})

    def run(cmd, *names: str) -> tuple[int, str]:
        said = io.StringIO()
        with contextlib.redirect_stdout(said), contextlib.redirect_stderr(said):
            rc = cmd(argparse.Namespace(datasets=list(names), no_extract=False))
        return rc, said.getvalue()

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        # `two` holds one document and its descriptor says 9.
        ds = [pack(root, "one", 1), pack(root, "two", 9)]
        with mock.patch.multiple(
                cli, DATA_ROOT=root,
                load=lambda names=None: [d for d in ds if not names or d.name in names]), \
                mock.patch.object(shutil, "which", lambda _: "curl"):
            assert run(cli.cmd_convert_beir, "one")[0] == 1, "named and not extracted is a failure"
            assert run(cli.cmd_convert_beir)[0] == 0, "a sweep skips what nobody fetched"
            rc, said = run(cli.cmd_verify)
            assert rc == 1 and said.count("incomplete") == 2, "an unpacked archive is part of ok"
            unpacked = lambda: [not r["not_extracted"] for r in cli.inventory(ds, root)]
            assert unpacked() == [False] * 2, "an archive alone is not a usable dataset"
            rc, _ = run(cli.cmd_fetch)
            assert unpacked() == [True] * 2
            assert rc == 0 and (root / "one/corpus.jsonl").exists(), \
                "archives already present are still extracted"
            assert run(cli.cmd_convert_beir, "one")[0] == 0
            assert (root / "one" / cli.TEXT_DIR / "corpus.jsonl").exists()
            assert run(cli.cmd_convert_beir, "two")[0] == 1, "a count the descriptor denies"
            assert not (root / "two" / cli.TEXT_DIR).exists(), "and nothing is left behind"
            blob = bytearray((root / "one/a.zip").read_bytes())
            blob[0] ^= 1
            (root / "one/a.zip").write_bytes(blob)
            rc, said = run(cli.cmd_verify)
            assert rc == 1 and said.count("incomplete") == 1, \
                f"one corrupt dataset does not mark the next: {said}"
            (root / "one/a.zip").unlink()
            (root / "one/corpus.jsonl").unlink()
            assert run(cli.cmd_extract, "one")[0] == 1, "named, with no archive to unpack"
            assert run(cli.cmd_extract)[0] == 0


def check_add(cli) -> None:
    """`add` writes an entry only when every URL answered."""
    args = argparse.Namespace(name="new", role="", format="fbin", dim=4, metric="dot",
                              url=["https://host/a.fbin"])
    head = "HTTP/2 200\ncontent-length: 10\n\n"

    def curl(cmd, **_):
        # 22 is what `--fail` exits with on a 404; without it curl exits 0.
        return subprocess.CompletedProcess(cmd, 22 if "--fail" in cmd else 0, head, "")

    with tempfile.TemporaryDirectory() as tmp:
        descriptor = Path(tmp) / "datasets.json"
        descriptor.write_text("[]\n")
        with mock.patch.multiple(cli, DESCRIPTOR=descriptor), \
                mock.patch.object(subprocess, "run", curl), \
                contextlib.redirect_stdout(io.StringIO()):
            try:
                cli.cmd_add(args)
            except SystemExit:
                pass
            else:
                raise AssertionError("a URL that answers 404 must stop `add`")
        assert descriptor.read_text() == "[]\n", "and leave the descriptor alone"


def run(cli) -> int:
    """Unit checks for the pure helpers; `scripts/check.py`-shaped."""
    hop = "HTTP/2 302\netag: \"abc123\"\nlocation: https://cdn/x\n\n"
    final_ok = ("HTTP/2 200\ncontent-length: 10\n"
                "x-linked-etag: \"" + "a" * 64 + "\"\netag: \"deadbeef\"\n\n")
    assert cli.digest_from_head(hop + final_ok) == "a" * 64, "LFS oid on the final hop"
    assert cli.digest_from_head(final_ok.replace("x-linked-etag", "x-other")) == "", \
        "an md5-looking ETag is not a sha256"
    final_sha = "HTTP/2 200\nETag: \"sha256:" + "B" * 64 + "\"\n\n"
    assert cli.digest_from_head(hop + final_sha) == "b" * 64, "sha256: prefix stripped, lowercased"
    assert cli.digest_from_head("HTTP/2 302\netag: \"" + "c" * 64 + "\"\n\n"
                            "HTTP/2 200\ncontent-length: 1\n\n") == "", \
        "a sha256-looking ETag on a redirect hop is not the file's"
    # Hugging Face's two chains, 2026-12-23: the hop to the CDN names the oid and
    # the Xet hash, and the CDN's own ETag is the Xet hash.
    def hf(linked: str) -> str:
        return (f'HTTP/2 302\nx-linked-etag: "{linked}"\nx-xet-hash: {"e" * 64}\n\n'
                f'HTTP/2 200\netag: "{"e" * 64}"\n\n')
    assert cli.digest_from_head(hf("d" * 64)) == "d" * 64, "a repo file: the LFS oid"
    assert cli.digest_from_head(hf("e" * 64)) == "", "a bucket file: a Xet hash is no sha256"
    assert cli.digest_from_head("") == ""

    env = {"STRAWMANN_DATA": "/a", "STRAWMANN_CACHE": "/b", "XDG_CACHE_HOME": "/c"}
    cfg = {"datasets": "/cfg", "cache": "/cfgcache"}
    assert cli.default_root(env, cfg) == Path("/a"), "STRAWMANN_DATA wins"
    assert cli.default_root({k: v for k, v in env.items() if k != "STRAWMANN_DATA"}, cfg) \
        == Path("/cfg"), "then the config file, over any cache root"
    assert cli.default_root({"STRAWMANN_CACHE": "/b", "XDG_CACHE_HOME": "/c"}, {}) \
        == Path("/b/datasets"), "then the cache root"
    assert cli.default_root({"XDG_CACHE_HOME": "/c"}, {"cache": "/cfgcache"}) \
        == Path("/cfgcache/datasets"), "a config cache root, when it names no datasets dir"
    assert cli.default_root({"XDG_CACHE_HOME": "/c"}, {}) == Path("/c/strawmann/datasets"), \
        "then XDG, and the datasets dir is under the project's own root"
    assert cli.config_file({"XDG_CONFIG_HOME": "/x"}) == Path("/x/strawmann/config.toml")
    assert cli.config_file({"STRAWMANN_CONFIG": "/x/other.toml"}) == Path("/x/other.toml")
    assert cli.read_config(Path("/nonexistent/config.toml")) == {}, "no file is not an error"

    plain = cli.Dataset({"name": "d", "extract": {"members": [{"path": "vectors.npy",
                                                           "bytes": 1, "role": "base"}]}})
    assert plain.extract_dir(Path("/r")) == Path("/r/d"), "default: the dataset's own dir"
    assert cli.bfb_path(plain) == "d", "bfb opens the directory holding vectors.npy"
    shared = cli.Dataset({"name": "d", "extract": {"dir": "up/stream",
                                               "members": [{"path": "vectors.npy",
                                                            "bytes": 1, "role": "base"}]}})
    assert shared.extract_dir(Path("/r")) == Path("/r/up/stream"), "extract.dir wins"
    assert cli.bfb_path(shared) == "up/stream"
    nested = cli.Dataset({"name": "s", "extract": {"members": [{"path": "sift/base.fvecs",
                                                            "bytes": 1, "role": "base"}]}})
    assert cli.bfb_path(nested) == "s/sift", "the member's own directory, not the archive's"

    assert cli.bfb_path(cli.Dataset({
        "name": "raw", "bundle": "raw/bundle",
        "files": [{"path": "docs.f32", "link": "", "bytes": 1, "sha256": ""}]})) == "raw/bundle", \
        "a converted bundle is what bfb opens, not the file it was made from"
    assert all(d.raw.get("bundle_builder") for d in cli.load() if d.raw.get("bundle")), \
        "whoever lacks a bundle is told what makes it"
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        raw = cli.Dataset({"name": "raw", "status": "available",
                           "bundle": "raw/bundle", "bundle_builder": "make.py",
                           "files": [{"path": "docs.f32", "link": "", "bytes": 1,
                                      "sha256": ""}]})
        state = lambda: cli.inventory([raw], root, check_digest=False)[0]
        assert not state()["unbuilt"], "nothing to build from yet"
        raw.files[0].local(root).parent.mkdir(parents=True)
        raw.files[0].local(root).write_bytes(b"x")
        assert (state()["state"], state()["unbuilt"]) == ("complete", "make.py"), \
            "downloaded, and nothing bfb can open"
        (root / "raw" / "bundle").mkdir()
        assert not state()["unbuilt"]

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        d = cli.Dataset({"name": "one", "status": "available",
                     "extract": {"dir": "shared/place",
                                 "members": [{"path": "vectors.npy", "bytes": 4,
                                              "role": "base"}]}})
        assert cli.on_disk(d, root) == 0, "nothing on disk is not an error"
        (root / "one").mkdir()
        (root / "one" / "archive.tgz").write_bytes(b"x" * 10)
        (root / "shared" / "place").mkdir(parents=True)
        (root / "shared" / "place" / "vectors.npy").write_bytes(b"y" * 4)
        # Converted artefacts count: they are on the disk and the disk is what
        # is being reported.
        (root / "one" / "gt").mkdir()
        (root / "one" / "gt" / "k100.json").write_bytes(b"z" * 6)
        assert cli.on_disk(d, root) == 20, "the archive, the extract dir, and what we made"
        same = cli.Dataset({"name": "one", "status": "available",
                        "extract": {"members": [{"path": "v", "bytes": 1, "role": "base"}]}})
        assert cli.on_disk(same, root) == 16, "one directory counted once, not twice"

        assert cli.stale_links(d, root) == [], "no link farm is not a stale one"
        links = root / "one" / "bfb-parts"
        links.mkdir()
        (links / "part_0.parquet").symlink_to(root / "one" / "archive.tgz")
        (links / "part_1.parquet").symlink_to(root / "gone" / "moved.parquet")
        assert [p.name for p in cli.stale_links(d, root)] == ["part_1.parquet"], \
            "only the link that does not resolve"
        # The shards are all present and verified in this case; the farm is what
        # broke. `inventory` has to carry it separately or the row reads clean.
        row = cli.inventory([d], root, check_digest=False)[0]
        assert row["stale_links"] == 1, "inventory carries it to the doctor"

        # Right size, wrong digest: removed before the transfer, or curl's
        # resume would fetch nothing. A good file is left alone.
        good, bad, long, part = (cli.File("one", n, "", 4, "0" * 64)
                                 for n in ("good", "bad", "long", "part"))
        for f, size in ((good, 4), (bad, 4), (long, 5), (part, 3)):
            f.local(root).write_bytes(b"x" * size)
        todo = cli.to_fetch([cli.FileState(good, cli.OnDisk.PRESENT),
                             cli.FileState(bad, cli.OnDisk.CORRUPT),
                             cli.FileState(long, cli.OnDisk.ABSENT),
                             cli.FileState(part, cli.OnDisk.ABSENT)], root)
        assert todo == [bad, long, part], "every file but the good one is fetched"
        assert not bad.local(root).exists(), "and it is gone before curl sees it"
        assert not long.local(root).exists(), "as is one longer than the pinned size"
        assert good.local(root).exists(), "a present file is not touched"
        assert part.local(root).exists(), "a partial transfer is resumed, not restarted"
    check_archive_commands(cli)
    check_add(cli)

    # The descriptor itself: `check.py` calls this the consistency gate, so the
    # claims it makes about every entry are asserted rather than assumed.
    hexdigits = set("0123456789abcdef")
    for d in cli.load():
        if d.status != "available":
            assert not d.files, f"{d.name}: declared, but files are pinned"
            continue
        assert d.files, f"{d.name}: available with no files"
        paths = [f.path for f in d.files]
        assert len(paths) == len(set(paths)), f"{d.name}: two files share a path"
        for f in d.files:
            assert len(f.sha256) == 64 and set(f.sha256) <= hexdigits, \
                f"{d.name}/{f.path}: sha256 is not 64 hex characters"
            assert not f.md5 or (len(f.md5) == 32 and set(f.md5) <= hexdigits), \
                f"{d.name}/{f.path}: md5 is not 32 hex characters"
            assert f.bytes > 0, f"{d.name}/{f.path}: no size, so `present` cannot mean anything"
        if d.extract_members:
            assert any(f.role == "archive" for f in d.files), \
                f"{d.name}: extract members but nothing to extract them from"
            assert any(m["role"] == "base" for m in d.extract_members), \
                f"{d.name}: no base member, so `bfb-config` cannot name a path"
    corpus = ['{"_id": "d1", "title": "Alpha", "text": "beta"}',
              '{"_id": "d2", "title": "", "text": "gamma"}', "",
              '{"_id": 3, "text": "delta"}']
    queries = ['{"_id": "q9", "text": "unjudged"}', '{"_id": "q2", "text": "two\\nlines"}',
               '{"_id": "q1", "text": "one"}']
    qrels = ["query-id\tcorpus-id\tscore", "q1\td2\t1", "q2\t3\t2", "q2\td1\t1"]
    c, texts, ids, qr = cli.beir_to_text(corpus, queries, qrels)
    assert [json.loads(x)["values"] for x in c] == [["Alpha", "beta"], ["", "gamma"], ["", "delta"]], \
        "a document is [title, text], in file order, blank lines skipped"
    assert (texts, ids) == (["two lines", "one"], ["q2", "q1"]), \
        "judged queries only, in queries.jsonl order, line breaks folded"
    assert qr == ["0\t2\t2", "0\t0\t1", "1\t1\t1"], "qrels in row space"
    # A listed dangling document: its judgement goes, its query stays.
    c, texts, ids, qr = cli.beir_to_text(corpus, queries, [*qrels, "q9\tgone\t1"],
                                     dangling=frozenset({"gone"}))
    assert ids == ["q9", "q2", "q1"] and qr == ["1\t2\t2", "1\t0\t1", "2\t1\t1"], \
        "a dangling judgement is dropped and its query kept with nothing judged"
    try:
        cli.beir_to_text(corpus, queries, qrels, dangling=frozenset({"never-named"}))
    except ValueError:
        pass
    else:
        raise AssertionError("a qrels_dangling entry no judgement names must fail")
    for bad, why in ((["q1\tnope\t1"], "an unknown document"),
                     (["q7\td1\t1"], "an unknown query")):
        try:
            cli.beir_to_text(corpus, queries, bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"{why} in the qrels must fail")
    blob = cli.npy_f32(3, (1.0, 0.0, 0.0, 0.0))
    assert blob[:6] == b"\x93NUMPY" and (10 + int.from_bytes(blob[8:10], "little")) % 64 == 0, \
        "an npy header pads to 64 bytes"
    assert len(blob) == 10 + int.from_bytes(blob[8:10], "little") + 3 * 4 * 4
    assert b"'shape': (3, 4)" in blob
    print("datasets.py self-test: ok")
    return 0
