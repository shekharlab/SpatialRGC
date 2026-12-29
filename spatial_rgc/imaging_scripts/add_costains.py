import argparse
import os
from timeit import default_timer as timer
import anndata as ad
import numpy as np
import pandas as pd
from tifffile import imread


BASE_DIR = os.path.dirname(os.path.realpath(__file__))


def build_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("-n", "--trial_name", help="Name of segmentation file", type=str)
    parser.add_argument("-c", "--channels", nargs="+", help="Stain channels to create new columns in anndata object", type=str, default=None)
    parser.add_argument("-z", "--zlayers", nargs="+", type=int, default=None)
    parser.add_argument("-s", "--downsample_ratio", help="downsample factor to use", type=int, default=1)
    parser.add_argument("-S", "--subdirectory", type=str, default=None)
    parser.add_argument("-m", "--max_z", action="store_true", default=False)
    return parser


def _resize_image(img, downsample_ratio):
    if downsample_ratio == 1:
        return img
    import cv2

    return cv2.resize(img, (img.shape[1] // downsample_ratio, img.shape[0] // downsample_ratio))


def _update_stain_arrays(mask_mat, img, intensities, n_counts):
    """Vectorized per-cell intensity and pixel-count accumulation in O(H * W)."""
    flat_mask = np.asarray(mask_mat, dtype=np.int64).ravel()
    flat_img = np.asarray(img, dtype=np.float64).ravel()
    minlength = len(intensities)
    intensities += np.bincount(flat_mask, weights=flat_img, minlength=minlength)
    n_counts += np.bincount(flat_mask, minlength=minlength)


# updates c_intensity and c_counts in place; expects 2d matrix
def _update_stain(mask_mat, img, intensities, n_counts):
    flat_mask = np.asarray(mask_mat, dtype=np.int64).ravel()
    flat_img = np.asarray(img, dtype=np.float64).ravel()
    if flat_mask.size == 0:
        return
    max_id = int(flat_mask.max())
    counts = np.bincount(flat_mask, minlength=max_id + 1)
    sums = np.bincount(flat_mask, weights=flat_img, minlength=max_id + 1)
    for cid in np.flatnonzero(counts):
        key = str(int(cid))
        intensities[key] += float(sums[cid])
        n_counts[key] += int(counts[cid])


def _finalize_channel_series(c_intensity, c_counts):
    nz = np.flatnonzero(c_counts)
    means = c_intensity[nz] / c_counts[nz]
    bg_mean = float(c_intensity[0] / c_counts[0]) if c_counts[0] > 0 else 0.0
    return pd.Series(means, index=nz.astype(str)), bg_mean


def add_costain(trial_name, channels, zlayers, downsample_ratio, seg_f, output_dir, im_dir):
    f = os.path.join(output_dir, f"Cellpose_model_{trial_name}.h5ad")
    adata = ad.read_h5ad(f)
    raw_mask = np.load(seg_f, allow_pickle=True)
    mask_mat = raw_mask if np.issubdtype(raw_mask.dtype, np.integer) else raw_mask.astype(np.int64)
    n_ids = int(mask_mat.max()) + 1 if mask_mat.size > 0 else 1

    for c in channels:
        c_intensity = np.zeros(n_ids, dtype=np.float64)
        c_counts = np.zeros(n_ids, dtype=np.int64)

        for z in zlayers:
            im_f = os.path.join(im_dir, f"mosaic_{c}_z{z}.tif")
            assert os.path.exists(im_f), f"Data file {im_f} is not present for given channel: {c}' and z_stack: {z}"
            img = _resize_image(imread(im_f), downsample_ratio)

            z_l = mask_mat[z]
            _update_stain_arrays(mask_mat=z_l, img=img, intensities=c_intensity, n_counts=c_counts)
            print(f"Finished checking intensity in z{z} for stain {c}", flush=True)

        mean_series, bg_mean = _finalize_channel_series(c_intensity, c_counts)
        adata.obs[c] = mean_series
        print(f"Note: background intensity for channel {c} is {bg_mean}", flush=True)

    adata.write_h5ad(os.path.join(output_dir, f"Cellpose_model_{trial_name}.h5ad"))
    return adata


def add_costain_maxz(trial_name, channels, zlayers, downsample_ratio, seg_f, output_dir, im_dir):
    f = os.path.join(output_dir, f"Cellpose_model_maxz_{trial_name}.h5ad")
    adata = ad.read_h5ad(f)
    raw_mask = np.load(seg_f, allow_pickle=True)
    mask_mat = raw_mask if np.issubdtype(raw_mask.dtype, np.integer) else raw_mask.astype(np.int64)
    assert len(mask_mat.shape) == 2
    n_ids = int(mask_mat.max()) + 1 if mask_mat.size > 0 else 1

    for c in channels:
        c_intensity = np.zeros(n_ids, dtype=np.float64)
        c_counts = np.zeros(n_ids, dtype=np.int64)
        max_img = None
        for z in zlayers:
            fname = os.path.join(im_dir, f"mosaic_{c}_z{z}.tif")
            assert os.path.exists(fname), f"Data file {fname} is not present for given channel: '{c}' and z_stack: {z}"
            img = imread(fname)

            if max_img is None:
                max_img = img
            else:
                max_img = np.maximum(max_img, img)

        max_img = _resize_image(max_img, downsample_ratio)

        _update_stain_arrays(mask_mat=mask_mat, img=max_img, intensities=c_intensity, n_counts=c_counts)
        print(f"Finished checking intensity in maxz for stain {c}", flush=True)

        mean_series, bg_mean = _finalize_channel_series(c_intensity, c_counts)
        adata.obs[c] = mean_series
        print(f"Note: background intensity for channel {c} is {bg_mean}", flush=True)

    adata.write_h5ad(os.path.join(output_dir, f"Cellpose_model_maxz_{trial_name}.h5ad"))
    return adata


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    subdir = "" if args.subdirectory is None else args.subdirectory
    output_dir = os.path.join(BASE_DIR, "outputs", subdir)
    im_dir = os.path.join(BASE_DIR, "images", subdir)
    seg_f = os.path.join(output_dir, f"stitched_masks_{args.trial_name}_comb.npy")
    seg_f_maxz = os.path.join(output_dir, f"{args.trial_name}_mosaic_maxz.npy")

    start = timer()
    if args.channels is not None:
        if args.max_z:
            add_costain_maxz(
                trial_name=args.trial_name,
                channels=args.channels,
                zlayers=args.zlayers,
                downsample_ratio=args.downsample_ratio,
                seg_f=seg_f_maxz,
                output_dir=output_dir,
                im_dir=im_dir,
            )
        else:
            add_costain(
                trial_name=args.trial_name,
                channels=args.channels,
                zlayers=args.zlayers,
                downsample_ratio=args.downsample_ratio,
                seg_f=seg_f,
                output_dir=output_dir,
                im_dir=im_dir,
            )
    else:
        print("No channels, not doing anything")
    end = timer()
    print("Time elapsed: ", end - start)


if __name__ == "__main__":
    main()
