"""Read nuScenes front-camera frames from the packed file written by pack_cam_front.py.

    frames = Frames()
    image = Image.open(frames.open("samples/CAM_FRONT/....jpg"))
"""
import gzip
import io
import json

from wmtrust import paths

PACK = paths.get("DATA_ROOT", "nuscenes", "cam_front")


class Frames:
    def __init__(self, base=PACK):
        with gzip.open(f"{base}.idx.json.gz", "rt") as f:
            self.index = json.load(f)
        self.f = open(f"{base}.tar", "rb")

    def __contains__(self, rel):
        return rel in self.index

    def open(self, rel):
        """The frame at this relative path, as a file object."""
        off, n = self.index[rel]
        self.f.seek(off)
        return io.BytesIO(self.f.read(n))
