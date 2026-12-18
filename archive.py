"""archive.py - from-scratch archive writers so the assistant can package files.

Writes ZIP archives byte-by-byte (local file headers, central directory, end of
central directory) with optional DEFLATE compression via zlib. Everything is
standard library; no pretrained weights, no network. The produced archives are
readable by any unzip tool.

This is intentionally *not* a thin wrapper around the :mod:`zipfile` module -
the ZIP container itself is assembled by hand so the assistant can bundle and
export files (code snippets, conversation logs, attachments) without relying on
anyone else's code.
"""

from __future__ import annotations

import struct
import zlib
from datetime import datetime, timezone

_LOCAL_SIG = 0x04034B50
_CENTRAL_SIG = 0x02014B50
_EOCD_SIG = 0x06054B50

# ZIP general-purpose bit flags.
_FLAG_UTF8 = 0x0800  # bit 11: filename is UTF-8


def _dos_datetime(dt=None):
    """Return (dos_date, dos_time) for ``dt`` (defaults to now, UTC)."""
    if dt is None:
        dt = datetime.now(timezone.utc)
    return (
        (dt.year - 1980) << 9 | dt.month << 5 | dt.day,
        dt.hour << 11 | dt.minute << 5 | (dt.second // 2),
    )


class ZipEntry:
    """One file waiting to be written into the archive."""

    __slots__ = ("name", "method", "crc", "csize", "usize", "data", "offset",
                 "flag")

    def __init__(self, name, data):
        self.name = name
        self.data = data                      # final (compressed or stored) bytes
        self.usize = len(data)
        self.crc = 0
        self.csize = 0
        self.offset = 0
        self.flag = 0


class ZipWriter:
    """Build a ZIP archive in memory, one file at a time.

    Sizes and CRCs are written up front (no data descriptor), so the archive is
    immediately valid once finalised.
    """

    def __init__(self):
        self.entries = []
        self.offset = 0

    # -- adding files --------------------------------------------------------

    def add(self, name, data, compress=True):
        """Append ``name`` -> ``data`` (bytes or str). Returns self."""
        if isinstance(data, str):
            data = data.encode("utf-8")
        data = bytes(data)

        entry = ZipEntry(name, data)
        entry.crc = zlib.crc32(data) & 0xFFFFFFFF

        name_bytes = name.encode("utf-8")
        if any(b > 0x7F for b in name_bytes):
            entry.flag |= _FLAG_UTF8

        if compress and data:
            co = zlib.compressobj(6, zlib.DEFLATED, -15)
            compressed = co.compress(data) + co.flush()
            # Stored is smaller for already-compressed / tiny content.
            if len(compressed) < entry.usize:
                entry.method = 8               # DEFLATE
                entry.data = compressed
                entry.csize = len(compressed)
                entry.flag |= 0x0000           # sizes present in header
            else:
                entry.method = 0               # STORED
                entry.csize = entry.usize
        else:
            entry.method = 0
            entry.csize = entry.usize

        entry.offset = self.offset
        self.entries.append(entry)
        self.offset += 30 + len(name_bytes) + entry.csize
        return self

    # -- serialisation -------------------------------------------------------

    def build(self):
        """Return the complete archive as ``bytes``."""
        out = bytearray()

        # Local file headers + file data.
        for entry in self.entries:
            name = entry.name.encode("utf-8")
            ver_needed = 20 if entry.method == 8 else 10
            date, time = _dos_datetime()
            out += struct.pack(
                "<IHHHHHIIIHH",
                _LOCAL_SIG,
                ver_needed,                    # version needed to extract
                entry.flag,
                entry.method,
                date,
                time,
                entry.crc,
                entry.csize,
                entry.usize,
                len(name),
                0,                             # extra field length
            )
            out += name
            out += entry.data

        # Central directory.
        cd_start = len(out)
        for entry in self.entries:
            name = entry.name.encode("utf-8")
            date, time = _dos_datetime()
            out += struct.pack(
                "<IHHHHHHIIIHHHHHII",
                _CENTRAL_SIG,
                20,                            # version made by
                20 if entry.method == 8 else 10,
                entry.flag,
                entry.method,
                date,
                time,
                entry.crc,
                entry.csize,
                entry.usize,
                len(name),
                0,                             # extra field length
                0,                             # file comment length
                0,                             # disk start number
                0,                             # internal file attributes
                0o100644 << 16,                # external attrs: regular file
                entry.offset,                  # local header offset
            )
            out += name

        cd_end = len(out)

        # End of central directory record.
        out += struct.pack(
            "<IHHHHIIH",
            _EOCD_SIG,
            0,                                 # number of this disk
            0,                                 # disk where central dir starts
            len(self.entries),                 # entries on this disk
            len(self.entries),                 # total entries
            cd_end - cd_start,                 # central directory size
            cd_start,                          # central directory offset
            0,                                 # zip comment length
        )

        return bytes(out)


def package_files(files, compress=True):
    """Convenience: zip ``{name: bytes}`` into a single archive blob."""
    writer = ZipWriter()
    for name, data in files.items():
        writer.add(name, data, compress=compress)
    return writer.build()


# --------------------------------------------------------------------------
# TAR writer ("etc"): simple, uncompressed tar with ustar headers.
# --------------------------------------------------------------------------

_TAR_BLOCK = 512


def _tar_header(name, size, mode=0o644, uid=0, gid=0, uname="", gname=""):
    """Build one 512-byte ustar header for a regular file."""
    name_bytes = name.encode("utf-8")
    if len(name_bytes) > 100:
        raise ValueError("tar names must fit in 100 bytes (no prefix support)")
    header = bytearray(_TAR_BLOCK)
    header[0:len(name_bytes)] = name_bytes
    # mode (octal, null-terminated)
    header[100:108] = b"%07o\0" % (mode & 0x7FFF)
    header[108:116] = b"%07o\0" % uid
    header[116:124] = b"%07o\0" % gid
    header[124:136] = b"%011o\0" % (size & 0x1FFFFFFFF)
    header[136:148] = b"%011o\0" % 0                          # mtime
    header[148:156] = b"        "                             # checksum placeholder (spaces)
    header[156:157] = b"0"                                    # type: regular file
    if uname:
        header[265:265 + len(uname)] = uname.encode("ascii", "ignore")
    if gname:
        header[297:297 + len(gname)] = gname.encode("ascii", "ignore")
    header[257:263] = b"ustar\0"                              # magic
    header[263:265] = b"00"                                   # version
    checksum = sum(header)
    header[148:156] = b"%06o\0 " % checksum   # 6 digits, NUL, space = 8 bytes
    return bytes(header)


def package_tar(files):
    """Pack ``{name: bytes}`` into an uncompressed tar archive."""
    out = bytearray()
    for name, data in files.items():
        data = data.encode("utf-8") if isinstance(data, str) else bytes(data)
        out += _tar_header(name, len(data))
        out += data
        pad = (-len(data)) % _TAR_BLOCK
        out += b"\0" * pad
    # Two 512-byte blocks of zeros to end the archive.
    out += b"\0" * (_TAR_BLOCK * 2)
    return bytes(out)


def package(files, format="zip", compress=True):
    """Pack ``{name: bytes}`` into an archive.

    ``format`` is ``"zip"`` (default, DEFLATE compressed) or ``"tar"``.
    Returns the archive as ``bytes``.
    """
    if format == "zip":
        return package_files(files, compress=compress)
    if format == "tar":
        return package_tar(files)
    raise ValueError("unknown archive format: %r" % (format,))
