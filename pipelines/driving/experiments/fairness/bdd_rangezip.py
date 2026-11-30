"""Read single videos out of the 1.97 TB split BDD100K zip on Hugging Face with HTTP range requests.

The repo is one zip cut byte-for-byte into 19 parts; zipfile only needs a seekable file, so a file
object that maps global offsets onto the parts lets it read the central directory and any member
without downloading the rest.

  python bdd_rangezip.py list                       # count members, show a few names
  python bdd_rangezip.py get <video-id> [<out_dir>]  # extract one video
"""
import io, sys, urllib.request, zipfile

BASE = "https://huggingface.co/datasets/linxxx3/bdd100k_videos/resolve/main/bdd100k_videos/bdd100k_videos.zip.part-%05d"
PART = 107374182400
SIZES = [PART] * 18 + [36420631858]


class RangeFile(io.RawIOBase):
    def __init__(self):
        self.size, self.pos, self.fetched = sum(SIZES), 0, 0

    def seekable(self): return True
    def readable(self): return True
    def tell(self): return self.pos

    def seek(self, off, whence=0):
        self.pos = {0: off, 1: self.pos + off, 2: self.size + off}[whence]
        return self.pos

    def _get(self, part, a, b):
        req = urllib.request.Request(BASE % part, headers={"Range": f"bytes={a}-{b}"})
        with urllib.request.urlopen(req, timeout=120) as r:
            data = r.read()
        self.fetched += len(data)
        return data

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        n = min(n, self.size - self.pos)
        out = []
        while n > 0:
            part, off = divmod(self.pos, PART)
            take = min(n, SIZES[part] - off)
            out.append(self._get(part, off, off + take - 1))
            self.pos += take; n -= take
        return b"".join(out)

    def readinto(self, b):
        d = self.read(len(b)); b[:len(d)] = d
        return len(d)


def open_zip():
    f = io.BufferedReader(RangeFile(), buffer_size=1 << 20)
    return zipfile.ZipFile(f), f.raw


if __name__ == "__main__":
    z, raw = open_zip()
    names = z.namelist()
    if sys.argv[1] == "list":
        vids = [n for n in names if n.endswith(".mov")]
        print("members", len(names), "videos", len(vids), "| central directory fetched %.1f MB" % (raw.fetched / 1e6))
        for n in vids[:3] + vids[-3:]:
            i = z.getinfo(n)
            print(" ", n, "%.1f MB" % (i.file_size / 1e6), "compress", i.compress_type)
        splits = {}
        for n in vids:
            s = n.split("/")[-2] if n.count("/") >= 1 else "?"
            splits[s] = splits.get(s, 0) + 1
        print("folders", splits)
    else:
        vid = sys.argv[2]
        hits = [n for n in names if vid in n]
        print("matches", hits)
        if hits and len(sys.argv) > 3:
            before = raw.fetched
            path = z.extract(hits[0], sys.argv[3])
            print("extracted", path, "downloaded %.1f MB" % ((raw.fetched - before) / 1e6))
