"""Read the official TotalSegmentator v2.0.1 archive by validated byte ranges."""

import argparse
from collections import Counter
import csv
import io
import json
from pathlib import Path
import re
import time
from urllib.request import Request, urlopen
from zipfile import ZipFile

URL = "https://zenodo.org/records/10047292/files/Totalsegmentator_dataset_v201.zip"
SIZE = 23581218285
CASE = re.compile(r"s\d{4,6}")


class RemoteArchive(io.RawIOBase):
    """Seekable ZIP byte source with bounds and Content-Range validation."""

    def __init__(self, url=URL, size=SIZE):
        self.url = url
        self.size = size
        self.position = 0
        self.start = 0
        self.cache = b""
        self.received = 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        self.position = (0, self.position, self.size)[whence] + offset
        if self.position < 0:
            raise OSError("Negative archive seek")
        return self.position

    def request(self, start, end):
        for attempt in range(5):
            request = Request(f"{self.url}?download=1&start={start}&end={end}",
                              headers={"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"})
            try:
                with urlopen(request, timeout=70) as response:
                    expected = f"bytes {start}-{end}/{self.size}"
                    if response.status != 206 or response.headers.get("Content-Range") != expected:
                        raise OSError(f"Invalid archive range response for {start}-{end}")
                    data = response.read(end-start+1)
                if len(data) != end-start+1:
                    raise OSError("Short archive range response")
                self.received += len(data)
                return data
            except OSError:
                if attempt == 4:
                    raise
                time.sleep(2**attempt)
        raise AssertionError("unreachable")

    def read(self, size=-1):
        remaining = self.size-self.position
        size = remaining if size < 0 else min(size, remaining)
        if size <= 0:
            return b""
        if not self.start <= self.position or self.position+size > self.start+len(self.cache):
            self.start = self.position
            span = max(size, min(512*1024, remaining))
            self.cache = self.request(self.start, self.start+span-1)
        relative = self.position-self.start
        self.position += size
        return self.cache[relative:relative+size]


def catalog(archive):
    members = {}
    meta = []
    for item in archive.infolist():
        path = Path(item.filename)
        for i, part in enumerate(path.parts):
            if CASE.fullmatch(part):
                members.setdefault(part, {})["/".join(path.parts[i+1:])] = item
                break
        if path.name == "meta.csv":
            meta.append(item)
    if len(meta) != 1:
        raise ValueError("Archive lacks a unique metadata census")
    rows = list(csv.DictReader(archive.read(meta[0]).decode("utf-8-sig").splitlines(), delimiter=";"))
    if len(rows[0]) < 2:
        rows = list(csv.DictReader(archive.read(meta[0]).decode("utf-8-sig").splitlines()))
    return members, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with RemoteArchive() as source, ZipFile(source) as archive:
        cases, rows = catalog(archive)
        assert all("ct.nii.gz" in entries for entries in cases.values())
        args.output.write_text(json.dumps({
            "url": URL, "archive_bytes": SIZE, "transferred_bytes": source.received,
            "members": len(archive.infolist()), "cases": sorted(cases), "meta": rows,
        }, indent=2)+"\n")
        print("Archive census", len(cases), len(rows), source.received, sorted(rows[0]))
        for k in rows[0]:
            print(k, Counter(r[k] for r in rows).most_common(6))

if __name__ == "__main__":
    main()
