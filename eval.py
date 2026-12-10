"""Evaluate MOCA on MOCA-Benchmark.

Collections of K objects are composed from the validation split of one dataset
(seeded) and cached in <output-dir>/collections.pt, so repeated runs and both rows
below score identical inputs. Only the fragments are given to the model: each centred
and randomly rotated, with no object count, no membership and no reference pose.

Rows (--rows):
  moca          single-stage MOCA: all fragments in one pass, grouping read from the
                same-object head (Table 2, "MOCA (ours)")
  oracle        ground-truth groups, each assembled alone by the same model
                (Table 2, "GT -> Ours")

Outputs per row in <output-dir>/<row>/: summary.json, per_object.csv,
per_collection.csv, results.pt (poses and groupings), and optional PLY exports.

Examples:
    # Table 2: 1,000 six-object Everyday collections
    python eval.py --data-root <data_root> --output-dir output/everyday_k6

    # Table 3: single-object assembly
    python eval.py --data-root <data_root> --output-dir output/everyday_k1 --objects-per-collection 1

    # Another dataset, larger collections, plus PLY files of the first 5 collections
    python eval.py --data-root <data_root> --dataset gso --objects-per-collection 10 \
        --output-dir output/gso_k10 --export-ply 5

Trailing `key=value` arguments are passed to the config as Hydra overrides.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
import warnings
from pathlib import Path

import numpy as np
import torch

from moca.eval import benchmark as B
from moca.utils.checkpoint import download_moca_checkpoint

REPO_ROOT = Path(__file__).resolve().parent
logger = logging.getLogger("Eval")

# Same numerics as train.py. The rotation / translation errors run ICP on the GPU and are
# sensitive to this setting: the numbers in the paper were computed with TF32 enabled.
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.benchmark = True

ROW_LABELS = {"moca": "MOCA", "oracle": "GT -> MOCA"}


def parse_args() -> tuple[argparse.Namespace, list[str]]:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-root", type=str, required=True,
                   help="folder with the surface caches, size CSVs and area caches (README, 'Data')")
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--dataset", type=str, default="everyday")
    p.add_argument("--objects-per-collection", type=int, default=6)
    p.add_argument("--num-collections", type=int, default=1000)
    p.add_argument("--rows", type=str, default="moca", help="comma list of rows: moca, oracle")
    p.add_argument("--seed", type=int, default=0, help="seed of the collection composition and of the sampling noise")
    p.add_argument("--ckpt", type=Path, default=None,
                   help="MOCA checkpoint (default: the released checkpoint, downloaded to ./weights)")
    p.add_argument("--config-name", type=str, default="MOCA_main")
    p.add_argument("--config-dir", type=Path, default=REPO_ROOT / "config")
    p.add_argument("--hunyuan-root", type=str, default=str(REPO_ROOT / "third_party" / "Hunyuan3D-2"),
                   help="clone of the Hunyuan3D-2 repository (provides the frozen ShapeVAE)")
    p.add_argument("--hunyuan-vae", type=str, default=None,
                   help="ShapeVAE weights (default: <hunyuan-root>/weights/hunyuan3d-vae-v2-0-withencoder/model.fp16.safetensors)")
    p.add_argument("--sampling-steps", type=int, default=50, help="Euler steps")
    p.add_argument("--group-threshold", type=float, default=B.GROUP_THRESHOLD,
                   help="same-object probability at which the average-linkage clustering is cut")
    p.add_argument("--max-parts", type=int, default=100,
                   help="maximum number of fragments per collection; raise for collections beyond ten objects")
    p.add_argument("--max-points-per-batch", type=int, default=100000,
                   help="token budget per batch; part of the collection composition, keep it fixed to "
                        "compare runs (lower it only if the GPU runs out of memory)")
    p.add_argument("--limit-val-samples", type=int, default=0,
                   help="objects loaded from the validation split before composition (0 = whole split)")
    p.add_argument("--rebuild-collections", action="store_true", help="ignore the cached collections.pt")
    p.add_argument("--force-rerun", action="store_true", help="ignore cached per-row results")
    p.add_argument("--export-ply", type=int, default=0,
                   help="write input / prediction / ground-truth PLY files for the first N collections")
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--no-autocast", action="store_true")
    return p.parse_known_args()


def main() -> None:
    args, extra = parse_args()
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s][%(name)s] %(message)s")
    warnings.filterwarnings("ignore", category=FutureWarning)
    warnings.filterwarnings("ignore", module="lightning")

    rows = [r.strip() for r in args.rows.split(",") if r.strip()]
    unknown = [r for r in rows if r not in ROW_LABELS]
    if unknown:
        raise SystemExit(f"unknown rows {unknown}; choose from {list(ROW_LABELS)}")
    out = args.output_dir.expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    if device.type != "cuda":
        logger.warning("running on %s: the rotation/translation errors use ICP and differ slightly from GPU runs", device)
    hunyuan_vae = args.hunyuan_vae or str(
        Path(args.hunyuan_root) / "weights" / "hunyuan3d-vae-v2-0-withencoder" / "model.fp16.safetensors")

    B.Scene.longest_dim_m = B.load_real_world_longest_dims(args.data_root, args.dataset)
    cfg = B.load_cfg(
        args.config_dir, args.config_name, data_root=args.data_root, dataset=args.dataset,
        objects_per_collection=args.objects_per_collection, hunyuan_root=args.hunyuan_root, hunyuan_vae=hunyuan_vae,
        max_points_per_batch=args.max_points_per_batch, max_parts=args.max_parts,
        limit_val_samples=args.limit_val_samples, extra_overrides=extra,
    )
    pack = B.build_or_load_collections(
        cfg, out / "collections.pt", dataset=args.dataset, objects_per_collection=args.objects_per_collection,
        num_collections=args.num_collections, seed=args.seed, rebuild=args.rebuild_collections,
    )
    scenes = B.unpack_collections(pack)
    logger.info("%d collections, %.1f fragments per collection on average", len(scenes),
                float(np.mean([s.n_parts for s in scenes.values()])))

    model = None
    table = []
    for row in rows:
        rdir = out / row
        rdir.mkdir(exist_ok=True)
        res_file = rdir / "results.pt"
        wall_s = float("nan")
        results = None
        if res_file.exists() and not args.force_rerun:
            results = torch.load(res_file, map_location="cpu", weights_only=False)
            if all(tuple(k) in results for k in pack["selected"]):
                logger.info("%s: loaded cached results from %s", row, res_file)
            else:
                results = None
        if results is None:
            if model is None:
                ckpt = args.ckpt if args.ckpt is not None else download_moca_checkpoint()
                model = B.load_model(cfg, ckpt, device, sampling_steps=args.sampling_steps)
            t0 = time.time()
            if row == "moca":
                results = B.run_moca(model, pack, scenes, device, seed=args.seed,
                                     group_threshold=args.group_threshold, autocast=not args.no_autocast)
            else:
                results = B.run_moca_per_group(model, pack, scenes, device, groups=None, seed=args.seed,
                                               autocast=not args.no_autocast)
            wall_s = time.time() - t0
            torch.save(results, res_file)
            logger.info("%s: finished in %.1fs", row, wall_s)
        object_rows, scene_rows = B.evaluate(results, pack, scenes, device)
        recovery = B.evaluate_object_recovery(results, pack, scenes, device)
        B.write_csv(rdir / "per_object.csv", object_rows)
        B.write_csv(rdir / "per_collection.csv", scene_rows)
        summary = B.summarize(object_rows, scene_rows, recovery)
        summary.update({
            "row": row, "label": ROW_LABELS[row], "dataset": args.dataset,
            "objects_per_collection": int(args.objects_per_collection), "seed": int(args.seed),
            "sampling_steps": int(args.sampling_steps), "group_threshold": float(args.group_threshold),
            "ckpt": str(args.ckpt) if args.ckpt else "released", "wall_s": wall_s, "device": device.type,
        })
        (rdir / "summary.json").write_text(json.dumps(summary, indent=2))
        table.append((ROW_LABELS[row], summary))
        if args.export_ply > 0:
            from moca.eval.export import export_collection
            for key in list(pack["selected"])[: args.export_ply]:
                scene = scenes[tuple(key)]
                export_collection(rdir / "ply" / f"collection_{scene.scene_idx:04d}", scene, results[tuple(key)])
            logger.info("%s: PLY files of %d collections -> %s", row, min(args.export_ply, len(scenes)), rdir / "ply")

    text = (f"MOCA-Benchmark: {args.dataset}, {args.objects_per_collection} objects per collection, "
            f"{len(scenes)} collections, seed {args.seed}\n\n" + B.format_table(table))
    (out / "table.md").write_text(text + "\n")
    print("\n" + text)
    print(f"\nSaved: {out / 'table.md'}")


if __name__ == "__main__":
    main()
