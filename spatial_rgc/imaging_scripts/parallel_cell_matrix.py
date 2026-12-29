import argparse
import os
import time
import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp


BASE_DIR = os.path.dirname(os.path.realpath(__file__))


def build_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("-b", "--boundaries", help="Boundaries if running test", nargs="+", type=int, default=None)
    parser.add_argument("-n", "--trial_name", help="Name of segmentation file", type=str)
    parser.add_argument("-p", "--num_processes", type=int, default=1)
    parser.add_argument("-s", "--downsample_ratio", help="downsample factor to use", type=int, default=1)
    parser.add_argument("-S", "--subdirectory", type=str, default="")
    parser.add_argument("-m", "--max_z", action="store_true", default=False)
    return parser


def compute_sizes_centroids(seg_m, cell_ids):
    """Compute `(volume, mean_y, mean_x, max_area)` for `cell_ids` in one O(Z*H*W) pass."""
    cell_ids = np.asarray(cell_ids, dtype=np.int64)
    if cell_ids.size == 0:
        return np.empty((0, 4), dtype=np.float64)

    max_id = max(int(seg_m.max()), int(cell_ids.max()))
    minlength = max_id + 1

    counts = np.zeros(minlength, dtype=np.int64)
    sum_y = np.zeros(minlength, dtype=np.float64)
    sum_x = np.zeros(minlength, dtype=np.float64)
    max_area = np.zeros(minlength, dtype=np.int64)

    if seg_m.ndim == 2:
        planes = (seg_m,)
    elif seg_m.ndim == 3:
        planes = seg_m
    else:
        raise ValueError(f"Segmented mask is neither 2D nor 3D and has shape {seg_m.shape} instead")

    width = seg_m.shape[-1]
    for plane in planes:
        flat = np.asarray(plane).ravel()
        nz = np.flatnonzero(flat)
        if nz.size == 0:
            continue
        ids = flat[nz].astype(np.int64, copy=False)
        y = nz // width
        x = nz - y * width

        z_counts = np.bincount(ids, minlength=minlength)
        counts += z_counts
        np.maximum(max_area, z_counts, out=max_area)
        sum_y += np.bincount(ids, weights=y, minlength=minlength)
        sum_x += np.bincount(ids, weights=x, minlength=minlength)

    sel_counts = counts[cell_ids]
    mean_y = sum_y[cell_ids] / sel_counts
    mean_x = sum_x[cell_ids] / sel_counts
    sel_max_area = max_area[cell_ids]

    return np.column_stack((sel_counts, mean_y, mean_x, sel_max_area)).astype(np.float64, copy=False)


def build_cell_by_gene_anndata(cell_ids, genes):
    """Build a sparse CSR `AnnData` cell-by-gene matrix sorted by `(cell_id, gene)`."""
    row_idx, uniq_cells = pd.factorize(cell_ids, sort=True)
    col_idx, uniq_genes = pd.factorize(genes, sort=True)

    data = np.ones(len(row_idx), dtype=np.float64)
    mat = sp.csr_matrix(
        (data, (row_idx, col_idx)),
        shape=(len(uniq_cells), len(uniq_genes)),
        dtype=np.float64,
    )
    mat.sum_duplicates()

    obs = pd.DataFrame(index=pd.Index(uniq_cells.astype(str)))
    var = pd.DataFrame(index=pd.Index(uniq_genes.astype(str)))
    return ad.AnnData(X=mat, obs=obs, var=var), np.asarray(uniq_cells, dtype=np.int64)


def make_matrix_parallel(
    base_dir,
    trial_name,
    boundaries,
    downsample_ratio,
    num_processes=1,
    z_thick=1.5,
    transcripts_f="detected_transcripts.csv",
    transform_f="micron_to_mosaic_pixel_transform.csv",
    subdirectory="",
    max_z=False,
    seg_m=None,
    output_dir=None,
    mapping_dir=None,
):
    if output_dir is None:
        output_dir = os.path.join(base_dir, "outputs", subdirectory)
    if mapping_dir is None:
        mapping_dir = os.path.join(base_dir, "mappings", subdirectory)

    if seg_m is None:
        if max_z:
            seg_file = os.path.join(output_dir, f"{trial_name}_mosaic_maxz.npy")
        else:
            seg_file = os.path.join(output_dir, f"stitched_masks_{trial_name}_comb.npy")
        raw_seg = np.load(seg_file, allow_pickle=True)
        seg_m = raw_seg if np.issubdtype(raw_seg.dtype, np.integer) else raw_seg.astype(np.int64)

    test = False
    if boundaries is not None:
        YL, YU, XL, XU = boundaries
        test = True

    run2D = seg_m.ndim == 2

    tdf = pd.read_csv(os.path.join(mapping_dir, transcripts_f), index_col=0)
    tdf["global_z"] = tdf["global_z"].astype(int)
    tdf = tdf.drop(columns=["fov", "x", "y"])
    tdf = tdf[tdf["transcript_id"] != "-1"]

    A = pd.read_csv(os.path.join(mapping_dir, transform_f), header=None, sep=" ").values
    XY = tdf[["global_x", "global_y"]].to_numpy(dtype=np.float64)
    pixel_coords_xy = XY @ A[:2, :2].T + A[:2, 2]
    tdf["p_x"] = pixel_coords_xy[:, 0]
    tdf["p_y"] = pixel_coords_xy[:, 1]

    if test:
        mask_bounds = (
            (tdf["p_x"] >= XL)
            & (tdf["p_x"] < XU)
            & (tdf["p_y"] >= YL)
            & (tdf["p_y"] < YU)
        )
        tdf = tdf[mask_bounds].copy()
        tdf["p_x"] = tdf["p_x"] - XL
        tdf["p_y"] = tdf["p_y"] - YL

    px = (tdf["p_x"].to_numpy() // downsample_ratio).astype(np.int64)
    py = (tdf["p_y"].to_numpy() // downsample_ratio).astype(np.int64)
    tdf["p_x"] = px
    tdf["p_y"] = py

    print("Assigning transcripts cell_ids", flush=True)
    if run2D:
        tdf["cell_id"] = seg_m[py, px]
    elif seg_m.ndim == 3:
        pz = tdf["global_z"].to_numpy(dtype=np.int64)
        tdf["cell_id"] = seg_m[pz, py, px]
    else:
        raise AssertionError(f"Segmented mask is neither 2D nor 3D and has shape {seg_m.shape} instead")

    tdf.to_csv(os.path.join(output_dir, f"transcripts_mapped_{trial_name}.csv"), index=False)
    tdf = tdf[tdf["cell_id"] != 0]

    cell_by_gene, uniq_cell_ids = build_cell_by_gene_anndata(tdf["cell_id"], tdf["gene"])
    print("Number of cells with non zero # of transcripts: ", len(uniq_cell_ids))

    # Calculate cell areas/volumes and centroids in space for the cells that have AT LEAST 1 transcript
    # SIZE REFERS TO VOLUME FOR 3D SEGMENTATION, 2D FOR AREA
    print("Calculating areas and volumes", flush=True)
    tic = time.time()
    outputs = compute_sizes_centroids(seg_m, uniq_cell_ids)
    abs_jac = np.abs(np.linalg.det(A[:-1, :-1]))
    print("Jacobian determinant: (before correcting for downsampling) ", abs_jac)
    sizes = outputs[:, 0] * (downsample_ratio**2) / abs_jac
    centroids_y = (outputs[:, 1] * downsample_ratio - A[1, 2]) / A[1, 1]
    centroids_x = (outputs[:, 2] * downsample_ratio - A[0, 2]) / A[0, 0]
    max_areas = outputs[:, 3] * (downsample_ratio**2) / abs_jac
    toc = time.time()
    print(f"Time to calculate areas and volumes: {toc - tic}", flush=True)
    if not run2D:
        sizes = sizes * z_thick

    cell_by_gene.obs["Size"] = sizes
    cell_by_gene.obs["center_x"] = centroids_x
    cell_by_gene.obs["center_y"] = centroids_y
    cell_by_gene.obs["max_areas"] = max_areas

    if not run2D:
        fname = os.path.join(output_dir, f"Cellpose_model_{trial_name}.h5ad")
    else:
        fname = os.path.join(output_dir, f"Cellpose_model_maxz_{trial_name}.h5ad")
    cell_by_gene.write_h5ad(fname)
    print(f"Finished saving anndata to: {fname}")
    return cell_by_gene


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    make_matrix_parallel(
        BASE_DIR,
        args.trial_name,
        args.boundaries,
        args.downsample_ratio,
        num_processes=args.num_processes,
        z_thick=1.5,
        transcripts_f="detected_transcripts.csv",
        transform_f="micron_to_mosaic_pixel_transform.csv",
        subdirectory=args.subdirectory,
        max_z=args.max_z,
    )


if __name__ == "__main__":
    main()
