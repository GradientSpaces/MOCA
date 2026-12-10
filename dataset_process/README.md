# Adding a dataset

MOCA reads a dataset from three files under `data_root`:

| File | Built by | Holds |
|---|---|---|
| `<dataset>_real_world_sizes.csv` | you | metric size of every object |
| `hunyuan_area_cache/<dataset>_part_areas.npz` | `scripts/build_hunyuan_area_cache.py` | surface area per fragment, for token-budget batching |
| `surface_cache/<dataset>_surface_cache.h5` | `scripts/build_surface_cache.py` | surface samples of every fragment, and the train/val split |

Both caches are built once from an HDF5 file of fragment meshes, `<dataset>.hdf5`.
After that, training and evaluation never read the meshes again.

## 1. Fragment meshes as HDF5

One HDF5 file per dataset:

```
data_root/
└── <dataset>.hdf5
    ├── data_split/
    │   └── <dataset>/
    │       ├── train                 : list[str]
    │       └── val                   : list[str]
    └── <dataset>/
        └── <object_name>/            (may be nested, e.g. <category>/<object_id>)
            └── <fracture_name>/
                └── <part_idx>/       (0-based)
                    ├── vertices      : float32[n, 3]
                    ├── faces         : int64[m, 3]
                    └── normals       : float32[n, 3], optional
```

- Each entry of `data_split/<dataset>/{train,val}` is the key of one fractured object,
  `<dataset>/<object_name>/<fracture_name>`. This key is the object's *name*
  everywhere else (size CSV, evaluation outputs).
- Fragments must be meshes with faces: token counts and surface samples are derived
  from the surface area.
- Fragments are stored in their assembled pose, in any consistent unit.
- If one mesh is fractured several times, name the fractures `fractured_<i>` or
  `mode_<i>` (the Breaking Bad convention). The evaluation uses this suffix to
  recognise copies of the same base mesh within a collection.

If your fragments are PLY files, lay them out as

```
data_root/<dataset>/
├── data_split/{train,val}.txt        one "<dataset>/<object_name>/<fracture_name>" per line
└── <dataset>/<object_name>/<fracture_name>/part_000.ply, part_001.ply, ...
```

and convert them:

```bash
python dataset_process/convert_ply_to_h5.py --data_root <data_root> --dataset_name <dataset> \
    --output_path <data_root>/<dataset>.hdf5
```

## 2. Metric sizes

MOCA works at metric scale, so every object needs a size.
`<data_root>/<dataset>_real_world_sizes.csv` has one row per fractured object with at
least these two columns (further columns are ignored):

```csv
name,object_longest_dim_m
mydata/vase_01/fractured_0,0.312
mydata/vase_01/fractured_1,0.312
```

`object_longest_dim_m` is the longest side of the assembled object's axis-aligned
bounding box, in metres. For scanned objects use the measured size; for normalised
meshes assign a plausible size per category (the paper draws it from a per-category
prior).

## 3. Caches

```bash
python scripts/build_hunyuan_area_cache.py --data-root <data_root> --dataset <dataset>
python scripts/build_surface_cache.py --data-root <data_root> --dataset <dataset> --workers 12
```

The surface cache build is resumable and can be sharded over several jobs
(`--shard`, `--num-shards`, then `--merge`); see the docstring of the script. Its
sampling settings are stored in the cache and checked when the cache is read, so a
cache always matches the config it is used with.

Once the surface cache exists, `<dataset>.hdf5` is no longer read: the cache carries the
train/val split. To train or evaluate elsewhere (for example on a cluster), copy only the
three files of the table above.

## 4. Evaluate and train

```bash
# evaluate the released model on the new dataset
python eval.py --data-root <data_root> --dataset <dataset> --output-dir output/<dataset>_k6

# train on it, alone or together with the benchmark datasets
python train.py data_root=<data_root> \
    data.dataset_names=[everyday,gso,toys4k,omniobject3d,<dataset>] \
    data.real_world_scale.datasets=[everyday,gso,toys4k,omniobject3d,<dataset>]
```

For training, the dataset must be listed in `data.real_world_scale.datasets` as well:
a dataset that is not listed is silently treated as already metric (size 1 per mesh
unit). `eval.py` and the cache builders add the dataset to that list themselves.
