"""Closed-loop error propagation on Waymo daylight drives, as in Sec. 3.1: round 1 starts from the real
frame, round h+1 from round h's last generated frame, 24 new frames (2.4 s) per round.

Controls per round: open loop (the same round started from the real frame at that moment, same seed, so
closed minus open is the error that comes only from feeding the model its own output), the input frame
repeated (frozen x0), and the round's real start frame repeated (frozen start). One clip per drive.
Each round is the manifest clip it covers, so frames are saved as <arm>/clip<that index>.npz and the
store tools (motion, FVD) pair them with their real 25 frames. Seed of round h = 1000 + that clip index,
the seed the published clean arm used, so open-loop rounds should reproduce wall_frames/clean.

  python closed_loop_waymo.py --rounds 5 --start 0 --limit 20 --save_frames DIR --out shard.json
"""
import os, sys
D = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
for p in (D, os.path.join(D, "core"), os.path.join(D, "defence")):
    if p not in sys.path:
        sys.path.insert(0, p)

import argparse, io, json, time
import numpy as np

from wmtrust import paths

MAN = str(paths.get("MANIFEST_DIR", "manifest_waymo_all_full.json"))
ROOT = str(paths.get("DATA_ROOT", "waymo_vista"))
PUB = str(paths.get("OUT_ROOT", "waymo_results", "wall_frames", "clean"))


def drives(raw, rounds):
    """First daylight clip of every drive that has `rounds` consecutive clips from it."""
    first = {}
    for i, c in enumerate(raw):
        if c.get("condition") == "day" and c["segment"] not in first:
            first[c["segment"]] = i
    out = []
    for seg, i in sorted(first.items(), key=lambda kv: kv[1]):
        if all(i + h < len(raw) and raw[i + h]["segment"] == seg
               and raw[i + h]["frames"][0] == raw[i + h - 1]["frames"][24] for h in range(1, rounds)):
            out.append(i)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--vista_dir", default=str(paths.get("VISTA_DIR")))
    ap.add_argument("--save_frames", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--dry", action="store_true", help="list the drives and stop")
    a = ap.parse_args()
    R = a.rounds
    raw = json.load(open(MAN))["clips"]
    starts = drives(raw, R)
    days = len({c["segment"] for c in raw if c.get("condition") == "day"})
    print(f"{len(starts)} of {days} daylight drives have {R} rounds ({R * 2.4:.1f} s)", flush=True)
    sel = starts[a.start:]
    if a.limit:
        sel = sel[:a.limit]
    if a.dry:
        print("first clips:", sel[:10])
        return
    assert a.save_frames and a.out, "--save_frames and --out are required"

    import torch
    from PIL import Image
    import eval_pipeline as ep
    from metrics import _sam3_detect_batch
    from smooth_generate import load_img
    from wmtrust.metrics.detection import match_ctr
    from wmtrust.metrics.pixel import lpips_curve, lpips_model, psnr_curve, ssim_curve

    ep.use_manifest(MAN)
    wa = ep.get_nusc(ROOT)
    model, sampler = ep.init_vista(a.vista_dir, False)
    lp = lpips_model()

    def u8(v):
        return (v.clamp(0, 1).permute(0, 2, 3, 1).numpy() * 255).round().astype(np.uint8)

    def to_cond(img):
        return (torch.from_numpy(img.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0) * 2.0 - 1.0).cuda()

    def save(arm, j, frames):       # as smoothing_sweep stores them: one npz of JPEG q95 per clip
        d = os.path.join(a.save_frames, arm)
        os.makedirs(d, exist_ok=True)
        blob = {}
        for t, f in enumerate(frames):
            b = io.BytesIO(); Image.fromarray(f).save(b, format="JPEG", quality=95)
            blob["f%02d" % t] = np.frombuffer(b.getvalue(), dtype=np.uint8)
        np.savez(os.path.join(d, "clip%05d.npz" % j), **blob)

    def stats(real, pred):
        r, p = real.astype(np.float64), pred.astype(np.float64)
        return {"mse": float(np.mean((r - p) ** 2)), "psnr": float(np.mean(psnr_curve(real, pred))),
                "ssim": float(np.mean(ssim_curve(real, pred))), "lpips": float(np.mean(lpips_curve(lp, real, pred)))}

    out = {"rounds": R, "manifest": MAN, "drives_eligible": len(starts), "clips": []}
    for n, idx in enumerate(sel):
        t0 = time.time()
        js = [idx + h for h in range(R)]
        real = [u8(torch.stack([(load_img(os.path.join(ROOT, p), device="cpu") + 1) / 2
                                for p in raw[j]["frames"][:25]])) for j in js]
        closed, opened = [], [None]
        for h, j in enumerate(js):
            cond = to_cond(real[0][0]) if h == 0 else to_cond(closed[h - 1][24])
            closed.append(u8(ep.run_vista_one_round(model, sampler, a.vista_dir, cond, sample_seed=1000 + j).cpu()))
            save(f"closed_r{h + 1}", j, closed[h])
            if h:
                opened.append(u8(ep.run_vista_one_round(model, sampler, a.vista_dir, to_cond(real[h][0]),
                                                        sample_seed=1000 + j).cpu()))
                save(f"open_r{h + 1}", j, opened[h])
        opened[0] = closed[0]
        torch.cuda.empty_cache()

        gt = [ep.get_aligned_real_gt(wa, raw[j]["frames"][:25]) for j in js]
        batch, tag = [], []
        for h in range(R):
            for t in range(1, 25):
                for name, v in (("real", real[h]), ("closed", closed[h]), ("open", opened[h])):
                    if name == "open" and h == 0:
                        continue
                    batch.append(v[t]); tag.append((name, h, t))
            batch.append(real[h][0]); tag.append(("start", h, 0))
        dets = _sam3_detect_batch(torch.from_numpy(np.stack(batch)).permute(0, 3, 1, 2).float() / 255.0,
                                  conf=0.5, nms_iou=0.5, timeout=21600)
        det = dict(zip(tag, dets))
        rounds = []
        for h, j in enumerate(js):
            arms = {"closed": closed[h], "open": opened[h],
                    "frozen_x0": np.repeat(real[0][:1], 25, axis=0), "frozen_start": np.repeat(real[h][:1], 25, axis=0)}
            row = {"round": h + 1, "real_clip": j, "seed": 1000 + j, "arms": {}}
            for name, v in arms.items():
                s = stats(real[h][1:], v[1:])
                src = {"closed": "closed", "open": "closed" if h == 0 else "open"}.get(name)
                g = hit = 0
                for t in range(1, 25):
                    boxes = (det[(src, h, t)] if src else det[("start", 0 if name == "frozen_x0" else h, 0)])
                    g += len(gt[h][t]); hit += match_ctr(gt[h][t], boxes)
                row["arms"][name] = {**s, "gt": g, "hit": hit}
            g = sum(len(gt[h][t]) for t in range(1, 25))
            row["arms"]["real"] = {"gt": g, "hit": sum(match_ctr(gt[h][t], det[("real", h, t)]) for t in range(1, 25))}
            if h:
                row["cond_psnr"] = float(psnr_curve(real[h][:1], closed[h - 1][24:25])[0])
            pub = os.path.join(PUB, "clip%05d.npz" % j)
            if os.path.exists(pub):
                z = np.load(pub)
                pv = np.stack([np.asarray(Image.open(io.BytesIO(z["f%02d" % t].tobytes())).convert("RGB")) for t in range(25)])
                row["repro_psnr"] = float(np.mean(psnr_curve(pv[1:], opened[h][1:])))
            rounds.append(row)
        out["clips"].append({"idx": idx, "segment": raw[idx]["segment"], "rounds": rounds,
                             "seconds": round(time.time() - t0)})
        json.dump(out, open(a.out, "w"), indent=1)
        rr = " ".join(f"r{r['round']} {100 * r['arms']['closed']['hit'] / max(r['arms']['closed']['gt'], 1):.0f}/"
                      f"{100 * r['arms']['open']['hit'] / max(r['arms']['open']['gt'], 1):.0f}" for r in rounds)
        print(f"  {n + 1}/{len(sel)} clip {idx}: recall closed/open {rr}; repro "
              f"{[round(r.get('repro_psnr', 0), 1) for r in rounds]} dB; {time.time() - t0:.0f} s", flush=True)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
