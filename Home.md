# Using fscpy with MRtrix3 outputs

Minimal examples for both FSC workflows, starting from typical MRtrix3 processing.
Written for fscpy ≥ 2.1.2.

> **Note:** fscpy is an independent project. It is not affiliated with, endorsed
> by, or otherwise connected to MRtrix3 or its developers. MRtrix3 is fabulous
> software, but here it serves only as a practical example of how the structural
> inputs can be prepared. Any software that produces equivalent outputs (FOD
> images in the expected spherical-harmonic convention, tractograms with
> per-streamline parcel assignments, connectivity matrices) can be used instead.
> MRtrix3 commands and options may vary between versions, so please consult its
> documentation for details.

```bash
pip install "fscpy[voxel,amg]"     # voxel workflow + faster solver, parcellation needs only "fscpy"
```

**Common input: functional connectivity.** fscpy takes FC as a square, symmetric
matrix in the same node order as the structural data. Compute it with suitable fMRI/EEG/MEG
software, typically Pearson correlations of parcel-mean time series, Fisher
*z*-transformed (`np.arctanh`), diagonal set to 0. Only finite, positive values are used.

---

## Part 1: Parcellation FSC

### MRtrix3: tractogram and parcellation

Example of multi-shell processing (adapt file names to your data). FSC can be done using single-shell as well:

```bash
dwi2response dhollander dwi.mif wm.txt gm.txt csf.txt
dwi2fod msmt_csd dwi.mif wm.txt wmfod.mif gm.txt gm.mif csf.txt csf.mif -mask mask.mif
mtnormalise wmfod.mif wmfod_norm.mif gm.mif gm_norm.mif csf.mif csf_norm.mif -mask mask.mif
5ttgen fsl T1_in_dwi.mif 5tt.mif
tckgen wmfod_norm.mif tracks.tck -act 5tt.mif -backtrack -crop_at_gmwmi \
       -seed_dynamic wmfod_norm.mif -select 1M
```

The parcellation must be an integer label image (1…N) in diffusion space, in the same
order as the FC matrix. For example, FreeSurfer's Desikan–Killiany via `labelconvert`
(`fs_default.txt`) or an atlas such as Schaefer200 warped to diffusion space with
nearest-neighbour interpolation.

### Option A: streamline counts as conductances

```bash
tck2connectome tracks.tck nodes.mif sc_counts.csv -symmetric -zero_diagonal \
               -out_assignments assignments.txt
```

### Option B: SIFT2-weighted connectivity

SIFT2 gives each streamline a weight so that streamline densities match the FOD-based
fibre densities. It needs the same FOD and 5TT image that were used for tracking.

```bash
tcksift2 tracks.tck wmfod_norm.mif sift2_weights.txt -act 5tt.mif -out_mu sift2_mu.txt
tck2connectome tracks.tck nodes.mif sc_sift2.csv -symmetric -zero_diagonal \
               -tck_weights_in sift2_weights.txt -out_assignments assignments.txt
```

Multiplying `sc_sift2.csv` by the value in `sift2_mu.txt` gives fibre bundle capacity in
absolute units. 

### Python: FSC support matrix

```python
import numpy as np
import fsc

sc = np.loadtxt("sc_sift2.csv", delimiter=",")       # or sc_counts.csv (Option A)
fc = np.load("fc_z.csv")                             # same node order, Fisher z
np.fill_diagonal(fc, 0)

support = fsc.solve_from_parcellations(sc, fc)       # method="pairwise" (default)
np.savetxt("fsc_support.csv", support, delimiter=",")
```

`support[i, j]` is the FSC current on the structural connection between parcels *i*
and *j*, summed over all FC pairs.

**Two methods.** The default `method="pairwise"` solves every FC pair separately and
works for any FC matrix. `method="joint"` solves all constraints in one system, as in
the Network Neuroscience paper (Eq. 11). The latter is suitable but only when the FC
pairs contain no cycles, for example a few disjoint pairs:

```python
fc_sparse = np.zeros_like(fc)
fc_sparse[3, 17] = fc_sparse[17, 3] = fc[3, 17]
fc_sparse[40, 52] = fc_sparse[52, 40] = fc[40, 52]
joint = fsc.solve_from_parcellations(sc, fc_sparse, method="joint")
```

A dense FC matrix always has cycles (three mutually correlated regions are enough), so
`method="joint"` raises an error for it.

### Mapping support back to streamlines

```python
from fsc.parcellation import streamline_support

assignments = np.loadtxt("assignments.txt", dtype=int)     # two labels per streamline
weights = np.loadtxt("sift2_weights.txt").ravel()          # omit for Option A
values = streamline_support(support, assignments, weights)
np.savetxt("fsc_streamline_weights.txt", values)           # one value per streamline
```

Each parcel pair's support is split among its streamlines in proportion to their
weights, so the values of each pair's streamlines sum to `support[i, j]`. Use the same
weights the SC was built from: none for counts, the SIFT2 weights for Option B, or
something else according to your imagination.

The output has one value per streamline as ordered in tractogram.

**Keep only streamlines that carry support**, as in the tractogram filtering of the
Network Neuroscience paper:

```bash
tckedit tracks.tck tracks_fsc.tck -tck_weights_in fsc_streamline_weights.txt \
        -minweight 1e-9 -tck_weights_out fsc_streamline_weights_kept.txt
```

`-minweight` discards streamlines below the given value. The tiny threshold above
removes only streamlines with zero support. Use a higher value, for example a
percentile of the values to keep only the strongest. `-tck_weights_out` writes the
values of the kept streamlines in their new order, ready for display.

**Colour the streamlines by their support** in `mrview`:

```bash
mrview T1_in_dwi.mif -tractography.load tracks_fsc.tck \
       -tractography.tsf_load fsc_streamline_weights_kept.txt \
       -tractography.tsf_colourmap 3
```

`-tractography.tsf_range min,max` and `-tractography.tsf_thresh min,max` adjust the
colour scaling and hide streamlines outside a range. The colourmap index follows the
colourmap menu in the tractography tool.

Requirements for the assignments file: exactly two labels per streamline (the default
`-out_assignments` output, not `-assignment_all_voxels`), numbered in SC order. Do not
use `-keep_unassigned`, which adds a row for node 0.

### Conductances can be any structural measure

fscpy treats SC values as **conductances**: larger values mean current flows more
easily. Counts and SIFT2 weights are only two choices. Any per-connection measure that
expresses "how well can this connection carry signal" can be used, for example:

- **Fibre density:** SIFT2 weights, or apparent fibre density (AFD) sampled along streamlines.
- **Myelination:** a myelin-sensitive map (e.g. MT saturation, T1w/T2w ratio, or a
  g-ratio estimate) averaged along each streamline.
- **Combinations:** for example SIFT2 weight × mean myelin along the streamline.

Example: SIFT2 weights scaled by mean myelination along each streamline.

```bash
tcksample tracks.tck myelin_in_dwi.mif myelin_mean.txt -stat_tck mean
```

```python
w = np.loadtxt("sift2_weights.txt").ravel() * np.loadtxt("myelin_mean.txt").ravel()
np.savetxt("sift2_x_myelin.txt", w)
```

```bash
tck2connectome tracks.tck nodes.mif sc_sift2_myelin.csv -symmetric -zero_diagonal \
               -tck_weights_in sift2_x_myelin.txt
```

Then use `sc_sift2_myelin.csv` as `sc`, and `sift2_x_myelin.txt` as the weights in
`streamline_support`.

Things to keep in mind when choosing conductances:

- **Direction of the measure.** Quantities where *larger* means *harder to pass*, such as
  length or resistance-like measures, must be inverted first (e.g. `1 / length`, or
  `tck2connectome -scale_invlength`).
- **Sum versus mean.** Summing per-streamline weights over a connection, which is what
  `tck2connectome` does, treats streamlines as parallel conductors: a bundle with more
  streamlines conducts more. Averaging a property instead (e.g. `-scale_file` with
  `-stat_edge mean`) describes the bundle's quality but not its size. Both are valid
  models but they answer different questions.
- **Scale.** Multiplying all conductances by a constant only scales the currents. So
  relative values matter not units.

---

## Part 2: Voxelwise FSC

The voxel workflow builds its structural graph directly from the FODs. No tractogram
is needed.

### MRtrix3

Use the normalised WM FOD from Part 1 (`wmfod_norm.mif`) and export it as NIfTI:

```bash
mrconvert wmfod_norm.mif wmfod_norm.nii.gz
```

The parcellation (labels 1…N in FC order) must be registered to diffusion space.
fscpy resamples it to the FOD grid with nearest-neighbour interpolation. No
image registration is done in fscpy.

Optional white-matter mask from the 5TT image (volume 2 is WM partial volume),
resampled to the FOD grid:

```bash
mrconvert 5tt.mif -coord 3 2 wm_pv.mif
mrgrid wm_pv.mif regrid -template wmfod_norm.mif wm_pv_fodgrid.nii.gz
```

### Python

```python
import nibabel as nib
import numpy as np
import fsc
from fsc.voxel import graph_from_fod, labels_in_fod_space, add_roi_nodes, sum_pairwise_support

fod_image = nib.load("wmfod_norm.nii.gz")
labels = labels_in_fod_space(nib.load("nodes_in_dwi.nii.gz"), fod_image)
fc = np.load("fc_z.csv")
np.fill_diagonal(fc, 0)
roi_labels = np.arange(1, len(fc) + 1)                 # label of each FC row

wm_mask = nib.load("wm_pv_fodgrid.nii.gz").get_fdata() > 0.5     # optional
wm_graph, voxel = graph_from_fod(fod_image, wm_mask=wm_mask)
graph, parcellation = add_roi_nodes(wm_graph, voxel, fod_image, labels,
                                    roi_labels=roi_labels)

pairs = [(0, 1), (0, 5), (1, 5)]                       # zero-based FC indices; None = all positive pairs
support = sum_pairwise_support(graph, voxel, parcellation, fc, pairs=pairs)
nib.save(nib.Nifti1Image(support, fod_image.affine), "fsc_voxel_support.nii.gz")
```

View the result in `mrview` as an overlay on the FOD or a T1 image.

Notes:

- **FC pairs:** Example above used arbitrary pairs. User can use anything between one pair to
  whole-brain including specific networks such as the Default Mode Network.
- **SH convention:** fscpy expects MRtrix3 `dwi2fod` output, which is the default
  (`legacy=False`). FODs must use the image's world coordinates, as MRtrix3 writes them.
- **`fod_norm_threshold`** (default 0.25) selects graph voxels by the norm of their SH
  coefficients. It suits `mtnormalise`d FODs. Check it if your FODs are scaled differently.
- **Run time:** each FC pair needs one linear solve. About 3 s per pair on a whole-brain
  HCP graph (1.25 mm) with PyAMG installed. A network of a few hundred pairs takes minutes
  to tens of minutes. For many pairs or batch processing, see "Running pairs in parallel"
  in the README.
- **Supernodes without WM contacts** are reported in a warning and contribute no current.
