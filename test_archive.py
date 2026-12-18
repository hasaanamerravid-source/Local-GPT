"""
Regression tests for archive.py - from-scratch ZIP/TAR writers.

The real validity check is that a *third-party* unzipper (here Python's
zipfile/tarfile modules) can open the archives we hand-assemble byte-by-byte.
Run with:  python test_archive.py
"""

import io
import sys
import tarfile
import zipfile

from archive import ZipWriter, package, package_files, package_tar

PASS = 0
FAIL = 0


def check(label, got, expected):
    global PASS, FAIL
    if got == expected:
        PASS += 1
        print(f"  ok   {label}")
    else:
        FAIL += 1
        print(f"  FAIL {label}\n         got:      {got!r}\n         expected: {expected!r}")


def check_true(label, condition):
    check(label, bool(condition), True)


def _roundtrip_zip(blob, files):
    """Open our blob with zipfile and verify every file's contents."""
    with zipfile.ZipFile(io.BytesIO(blob)) as zf:
        names = zf.namelist()
        check("zip contains exactly our files", sorted(names), sorted(files))
        for name, data in files.items():
            if isinstance(data, str):
                data = data.encode("utf-8")
            check_true(f"zip entry readable: {name}", name in names)
            check(f"zip contents match: {name}", zf.read(name), data)
        # zipfile validates CRCs on read; bad CRC raises BadZipFile.


def test_zip_basic():
    print("zip: basic roundtrip")
    files = {
        "hello.txt": "hello, world\n",
        "code.py": "print('from a zip')\n",
        "nested/dir/note.md": "# note\n",
    }
    blob = package(files, format="zip")
    check_true("zip is non-empty", len(blob) > 0)
    _roundtrip_zip(blob, files)


def test_zip_compression_mix():
    print("zip: store vs deflate choice")
    tiny = "x"  # stored (deflate would be bigger)
    big = "the quick brown fox " * 200  # deflates well
    blob = package({"tiny.txt": tiny, "big.txt": big}, format="zip")
    with zipfile.ZipFile(io.BytesIO(blob)) as zf:
        infos = zf.infolist()
        methods = {i.filename: i.compress_type for i in infos}
        check("tiny file stored", methods["tiny.txt"] == zipfile.ZIP_STORED, True)
        check("big file deflated", methods["big.txt"] == zipfile.ZIP_DEFLATED, True)
        check("roundtrip contents", zf.read("tiny.txt"), b"x")
        check("roundtrip contents", zf.read("big.txt"), big.encode())


def test_zip_empty_and_special():
    print("zip: empty and special names")
    files = {
        "empty.txt": "",
        "caf\u00e9.txt": "unicode name \u00e9\n",
        "trailing slash/": "dir entry?",
    }
    blob = package(files, format="zip")
    _roundtrip_zip(blob, files)


def test_zip_writer_chaining():
    print("zip: writer chaining")
    w = ZipWriter()
    w.add("a.txt", "a").add("b.txt", "b")
    blob = w.build()
    _roundtrip_zip(blob, {"a.txt": "a", "b.txt": "b"})


def test_tar_basic():
    print("tar: basic roundtrip")
    files = {
        "hello.txt": "hello, world\n",
        "code.py": "print('from a tar')\n",
    }
    blob = package(files, format="tar")
    check_true("tar is non-empty", len(blob) > 0)
    with tarfile.open(fileobj=io.BytesIO(blob)) as tf:
        names = tf.getnames()
        check("tar contains exactly our files", sorted(names), sorted(files))
        for name, data in files.items():
            if isinstance(data, str):
                data = data.encode("utf-8")
            member = tf.getmember(name)
            check_true(f"tar entry is a file: {name}", member.isfile())
            check(f"tar contents match: {name}", tf.extractfile(member).read(), data)


def test_tar_empty():
    print("tar: empty file")
    blob = package({"empty.txt": ""}, format="tar")
    with tarfile.open(fileobj=io.BytesIO(blob)) as tf:
        check("tar empty entry", tf.getmember("empty.txt").size, 0)
        check("tar empty contents", tf.extractfile("empty.txt").read(), b"")


def test_package_unknown_format():
    print("package: unknown format raises")
    try:
        package({"a.txt": "a"}, format="7z")
        check("unknown format raises", False, True)
    except ValueError:
        check("unknown format raises", True, True)


if __name__ == "__main__":
    test_zip_basic()
    test_zip_compression_mix()
    test_zip_empty_and_special()
    test_zip_writer_chaining()
    test_tar_basic()
    test_tar_empty()
    test_package_unknown_format()
    print()
    print(f"{PASS} passed, {FAIL} failed")
    sys.exit(1 if FAIL else 0)
