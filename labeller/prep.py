#!/usr/bin/env python3
"""NetCDF -> PNG frames + manifest.json for the labeller."""
import argparse, json, random
from pathlib import Path
import numpy as np, xarray as xr
from PIL import Image

ap = argparse.ArgumentParser()
ap.add_argument("files", nargs="+")
ap.add_argument("-o", "--out", default="site")
ap.add_argument("--var", default="image")
ap.add_argument("--index-dim")
ap.add_argument("--vmin", type=float)
ap.add_argument("--vmax", type=float)
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--no-shuffle", action="store_true")
ap.add_argument("--per-file-stretch", action="store_true",
                help="compute the colour stretch separately for each input file")
a = ap.parse_args()

frames_dir = Path(a.out) / "frames"
frames_dir.mkdir(parents=True, exist_ok=True)

def arrange(ds):
    da = ds[a.var]
    dims = list(da.dims)
    if len(dims) != 4:
        raise SystemExit(f"expected 4 dims (index,y,x,rgb), got {dims}")
    idim = a.index_dim or next(
        (d for d in dims if d.lower() in
         ("index", "sample", "n", "record", "idx", "time")), dims[0])
    cdim = next(d for d in dims if d != idim and da.sizes[d] == 3)
    ydim, xdim = [d for d in dims if d not in (idim, cdim)]
    return da.transpose(idim, ydim, xdim, cdim), idim

def make_scaler(pool):
    pool = pool[:: max(1, len(pool) // 4_000_000)]
    if pool.dtype == np.uint8:
        print("uint8 -> using as-is")
        return lambda x: np.asarray(x)
    fin = pool[np.isfinite(pool).all(1)]
    lo_all, hi_all = float(fin.min()), float(fin.max())
    print(f"float, observed range {lo_all:.4g} .. {hi_all:.4g}")
    if a.vmin is not None and a.vmax is not None:
        lo, hi = np.full(3, a.vmin), np.full(3, a.vmax)
        print(f"using supplied {a.vmin} .. {a.vmax}")
    elif -0.01 <= lo_all and hi_all <= 1.01:
        lo, hi = np.zeros(3), np.ones(3)
        print("already 0..1 -> straight x255, no restretch")
    else:
        lo, hi = np.percentile(fin, 1, axis=0), np.percentile(fin, 99, axis=0)
        print(f"per-channel 1-99% stretch\n  lo={lo}\n  hi={hi}")
    def scale(x):
        x = (np.asarray(x, np.float32) - lo) / np.maximum(hi - lo, 1e-9)
        return (np.clip(np.nan_to_num(x), 0, 1) * 255).round().astype(np.uint8)
    return scale


# --- pass 1: stretch stats, pooled over all files (default) or per file ---
# --per-file-stretch keeps each file looking as it would if prepped alone, e.g.
# when interleaving two sites in one session that were previously prepped apart.
pools = {}
for f in a.files:
    da, idim = arrange(xr.open_dataset(f))
    print(f"{f}: {dict(da.sizes)} dtype={da.dtype} index_dim={idim!r}")
    take = np.linspace(0, da.sizes[idim] - 1, min(da.sizes[idim], 60)).astype(int)
    pools[f] = np.asarray(da.isel({idim: take}).values).reshape(-1, 3)
if a.per_file_stretch:
    scalers = {}
    for f, p in pools.items():
        print(f"stretch for {f}:")
        scalers[f] = make_scaler(p)
else:
    pooled = make_scaler(np.concatenate(list(pools.values())))
    scalers = {f: pooled for f in a.files}

# --- pass 2: write ---
recs = []
for f in a.files:
    da, idim = arrange(xr.open_dataset(f))
    scale = scalers[f]
    coord = da[idim].values if idim in da.coords else np.arange(da.sizes[idim])
    for i in range(da.sizes[idim]):
        png = f"{Path(f).stem}_{i:05d}.png"
        Image.fromarray(scale(da.isel({idim: i}).values)).save(
            frames_dir / png, optimize=True)
        recs.append({"png": png, "file": Path(f).name,
                     "pos": i, "index": str(coord[i])})
        if i % 100 == 0:
            print(f"  {Path(f).name} {i}", end="\r")

if not a.no_shuffle:
    random.Random(a.seed).shuffle(recs)
(Path(a.out) / "manifest.json").write_text(
    json.dumps({"seed": a.seed, "frames": recs}))
print(f"\n{len(recs)} frames -> {a.out}")