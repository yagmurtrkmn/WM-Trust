#!/usr/bin/env python
"""Environment check for the evaluation environment: insightface (buffalo_l: RetinaFace, ArcFace,
106-pt landmarks) on GPU, FairFace weights from the VMDT copy, and the stats stack.

Uses only insightface's bundled sample image (no study data). Run on a GPU node.
"""
from __future__ import annotations

import json

import onnxruntime as ort
import torch
import torchvision

from wmtrust import paths

ROOT = paths.get("OUT_ROOT", "face_fairness")
FF = paths.get("CKPT_ROOT", "fair_face_models")


def main():
    if hasattr(ort, "preload_dlls"):   # use the CUDA/cuDNN wheels that torch already installed
        ort.preload_dlls()
    rep = {"torch": torch.__version__, "cuda_ok": torch.cuda.is_available(),
           "onnxruntime": ort.__version__, "ort_providers": ort.get_available_providers()}

    import insightface
    from insightface.app import FaceAnalysis
    from insightface.data import get_image
    app = FaceAnalysis(name="buffalo_l", providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
    app.prepare(ctx_id=0, det_size=(640, 640))
    img = get_image("t1")                      # insightface's bundled group photo
    faces = app.get(img)
    rep.update(insightface=insightface.__version__,
               buffalo_l_modules=sorted(app.models.keys()),
               session_providers={k: m.session.get_providers()[0] for k, m in app.models.items()},
               faces_on_sample=len(faces),
               emb_dim=int(faces[0].normed_embedding.shape[0]) if faces else None,
               has_pose=bool(faces and getattr(faces[0], "pose", None) is not None),
               has_106=bool(faces and getattr(faces[0], "landmark_2d_106", None) is not None))

    # FairFace: ResNet34 with 18 outputs (7 race + 2 gender + 9 age) and the 4-race variant.
    for name, n_out in (("fairface_alldata_20191111.pt", 18), ("fairface_alldata_4race_20191111.pt", 18)):
        net = torchvision.models.resnet34(weights=None)
        net.fc = torch.nn.Linear(net.fc.in_features, n_out)
        sd = torch.load(FF / name, map_location="cpu")
        missing, unexpected = net.load_state_dict(sd, strict=False)
        rep[name] = dict(missing=len(missing), unexpected=len(unexpected),
                         fc_out=int(sd["fc.weight"].shape[0]))

    import pandas, scipy, skimage, statsmodels, matplotlib, pyarrow  # noqa: F401
    rep["stats_stack"] = {m.__name__: m.__version__ for m in (pandas, scipy, skimage, statsmodels,
                                                             matplotlib, pyarrow)}
    print(json.dumps(rep, indent=2))
    (ROOT / "logs").mkdir(parents=True, exist_ok=True)
    (ROOT / "logs" / "check_eval.json").write_text(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
