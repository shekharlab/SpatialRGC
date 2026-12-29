import argparse
import os
import time
import numpy as np


BASE_DIR = os.path.dirname(os.path.realpath(__file__))


def build_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("-s", "--stitch_threshold", help="Run stitch and threshold to use", type=float, default=0)
    parser.add_argument("-z", "--zlayers", help="Z_layers to use", nargs="+", type=int, default=[0, 1, 2, 3, 4, 5, 6])
    parser.add_argument("-n", "--trial_name", help="Name of segmentation file", type=str)
    parser.add_argument("-p", "--num_processes", type=int, default=1)
    parser.add_argument("-S", "--subdirectory", type=str, default="")
    return parser


def stitch_layer(prev_mask, mask, num_cells, stitch_threshold=0.0):
    """Stitch 2D cell labels in `mask` against `prev_mask` in O(H * W) time.

    Computes exact pairwise Jaccard overlap for all co-occurring (new_id, prev_id)
    pairs in a single vectorized pass using `np.bincount` and packed `int64` keys,
    breaking exact Jaccard ties in favor of the smallest `prev_id`.
    """
    prev_arr = np.asarray(prev_mask)
    curr_arr = np.asarray(mask)
    if not np.issubdtype(prev_arr.dtype, np.integer):
        prev_arr = prev_arr.astype(np.int64)
    if not np.issubdtype(curr_arr.dtype, np.integer):
        curr_arr = curr_arr.astype(np.int64)
    prev_flat = prev_arr.ravel()
    curr_flat = curr_arr.ravel()

    max_new_id = int(curr_flat.max()) if curr_flat.size > 0 else 0
    if max_new_id == 0:
        return np.zeros(mask.shape, dtype=np.int32), num_cells, np.empty(0, dtype=np.int64)

    area_new = np.bincount(curr_flat, minlength=max_new_id + 1)
    max_prev_id = int(prev_flat.max()) if prev_flat.size > 0 else 0
    area_prev = np.bincount(prev_flat, minlength=max_prev_id + 1)

    output_ids = np.full(max_new_id, -1, dtype=np.int64)

    nz = (curr_flat > 0) & (prev_flat > 0)
    if np.any(nz):
        u = curr_flat[nz].astype(np.int64, copy=False)
        v = prev_flat[nz].astype(np.int64, copy=False)
        # Pack (new_id, prev_id) into a single int64 key (safe for IDs < 2^31)
        packed = (u << 32) | v
        uniq_packed, overlap = np.unique(packed, return_counts=True)
        u_pair = uniq_packed >> 32
        v_pair = uniq_packed & 0xFFFFFFFF

        union = area_new[u_pair] + area_prev[v_pair] - overlap
        jaccard = overlap / union

        above = jaccard > stitch_threshold
        if np.any(above):
            u_ab = u_pair[above]
            v_ab = v_pair[above]
            j_ab = jaccard[above]
            # Sort by (u_ab asc, -jaccard asc, v_ab asc) so the first entry per
            # u_ab has maximum Jaccard and smallest prev_id on exact ties.
            order = np.lexsort((v_ab, -j_ab, u_ab))
            u_s = u_ab[order]
            v_s = v_ab[order]
            first = np.empty(len(u_s), dtype=bool)
            first[0] = True
            first[1:] = u_s[1:] != u_s[:-1]
            output_ids[u_s[first] - 1] = v_s[first]

    to_add = output_ids == -1
    n_new = int(np.count_nonzero(to_add))
    if n_new > 0:
        output_ids[to_add] = np.arange(num_cells + 1, num_cells + 1 + n_new, dtype=np.int64)
        num_cells += n_new

    out_dtype = np.int32 if num_cells <= np.iinfo(np.int32).max else np.int64
    lut = np.empty(max_new_id + 1, dtype=out_dtype)
    lut[0] = 0
    lut[1:] = output_ids
    new_mask = lut[curr_flat].reshape(mask.shape)
    return new_mask, num_cells, output_ids


def stitch_masks(masks, zlayers=None, stitch_threshold=0.0, verbose=True):
    """Stitch a 3D stack of 2D segmentation masks `(Z, H, W)` across `zlayers`."""
    if zlayers is None:
        zlayers = list(range(masks.shape[0]))

    comb = np.zeros(masks.shape, dtype=np.int32)
    num_cells = 0

    for z in zlayers:
        if verbose:
            print(f"Stitching layer {z}")
        if z == 0:
            layer0 = np.asarray(masks[z])
            max_id = int(layer0.max()) if layer0.size > 0 else 0
            if max_id > np.iinfo(comb.dtype).max:
                comb = comb.astype(np.int64)
            comb[z, :, :] = layer0
            num_cells = max_id
            if verbose:
                print(f"Num cells: {num_cells}")
            continue

        mask = masks[z, :, :]
        max_new_id = int(np.max(mask)) if mask.size > 0 else 0
        if verbose:
            print(
                f"Z is {z}. There are {max_new_id} cells segmented in this layer. "
                f"Beginning to find which ids to replace.",
                flush=True,
            )
        tic = time.time()
        prev_num_cells = num_cells
        new_mask, num_cells, _ = stitch_layer(
            comb[z - 1, :, :], mask, num_cells, stitch_threshold=stitch_threshold
        )
        if new_mask.dtype != comb.dtype and np.can_cast(comb.dtype, new_mask.dtype):
            comb = comb.astype(new_mask.dtype)
        comb[z, :, :] = new_mask
        toc = time.time()
        if verbose:
            print(num_cells - prev_num_cells)
            print(f"Num cells after merging layer {z}: {num_cells}", flush=True)
            print(f"Time to stitch layer {z}: {toc - tic} seconds", flush=True)

    return comb


def check_args(args):
    assert args.trial_name is not None


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    check_args(args)
    output_dir = os.path.join(BASE_DIR, "outputs", args.subdirectory)
    masks = np.load(os.path.join(output_dir, f"masks_combined_{args.trial_name}.npy"), allow_pickle=True)
    print(f"Stitch threshold: {args.stitch_threshold}")
    comb = stitch_masks(masks, zlayers=args.zlayers, stitch_threshold=args.stitch_threshold, verbose=True)
    output_f = os.path.join(output_dir, f"stitched_masks_{args.trial_name}_comb")
    print(f"Saving stitched matrix: {output_f}", flush=True)
    np.save(output_f, arr=comb, allow_pickle=True)
    print("Finished stitching", flush=True)
    print("-------------------", flush=True)


if __name__ == "__main__":
    main()




