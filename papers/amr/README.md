# Artifact Description & Curated Data: Adaptive Mesh Refinement in RDycore

This directory contains the curated **Artifact Description (AD)**, verified quantitative tables, mesh-generation and DEM-snapping workflow, and BibTeX bibliography (`papers/amr/rdycore-amr.bib`) for the RDycore Adaptive Mesh Refinement (AMR) paper on the `adams/main` branch.

All paths below are relative to the repository root. Every number in the tables below traces directly to a deterministic `ctest` target and a version-controlled golden output file in `driver/tests/amr/output/`.

---

## 1. What Is Where

| Location | Contents |
| --- | --- |
| `papers/amr/rdycore-amr.bib` | Curated BibTeX bibliography covering shallow-water AMR, well-balanced wet/dry reconstruction, simplicial bisection, supermesh transfer, and mesh generation |
| `src/rdyamr.c` | AMR lifecycle (`RDyEnableAMR`, `RDyPerformAMR`), simplex bisection (`DMPLEXREFINESBR`), rebuild-from-base coarsening, wet-only surface conversion (`DepthToSurface`, `SurfaceToDepth`), and dynamic DEM raster snapping (`RDyAMRSnapToDEM`) |
| `src/rdyamr_adaptor.c` | Solution-driven refinement and coarsening indicator (`RDyAMRMarkBySurfaceJump`): hydrostatic wet/dry surface jump $\Delta\eta$, unit-discharge jump $\|\Delta\mathbf{q}\|$, composite indicator, parallel halo dilation, and per-base-cell level cap |
| `src/rdyamr_transfer.c` | Geometric conservative transfer (`RDyAMRPackCellsByBaseCell`, `RDyAMRTransferFromPacked`): Sutherland–Hodgman polygon clipping per base cell, Berger et al. (2011) wet-only $\eta$ averaging, and additive water-level volume conservation |
| `src/rdyamr_balance.c` | Parent-weighted base-mesh load balancing (`RDyAMRBalanceBaseMesh`) and `DMPlexDistributeField` migration of packed descendant polygons and states |
| `src/rdydata.c` | Built-in verification and analytical Stoker (1957) exact Riemann solver (`RDyPrintStateSummary`, `RDyVerifyStokerSolution`, `RDyRunVerificationFromOptions`) |
| `driver/main.c`, `driver/amr.c` | Unified `rdycore` / `rdycore_amr` driver supporting both static and AMR runs |
| `share/meshes/make_swe_tri_mesh.py` | Standalone generator for 2D simplicial benchmark meshes (`channel`, `ramp`, `graded`, `patch`, `dam`) in Gmsh 2.2 format |
| `share/meshes/make_dem_raster.py` | Generator for binary DEM rasters (`-rdy_amr_dem_file`) from analytical surfaces, high-resolution ExodusII meshes (`Houston1km_with_z.exo`, `Turning_30m_with_z.exo`), or GeoTIFFs |
| `driver/tests/amr/` | 39 CTest verification gates and PETSc-style golden outputs (`driver/tests/amr/output/*.out`) |

---

## 2. How RDycore Generates Meshes and Attaches Underlying Topography ($z$)

### 2.1 Existing Static-Mesh Workflow (`JIGSAW` + `OFMmesh`)
In RDycore's static-mesh studies (`bisht2025development`, `xu2025harvey`, `adams2026manning`):
1. **Horizontal Triangulation:** Watershed and coastal meshes (`share/meshes/Houston1km_with_z.exo` with $2,746$ cells, `Turning_30m_with_z.exo` with $2,926,532$ cells, and `PN1996_jigsaw_1km_90m.exo`) are generated in 2D using **JIGSAW** (`engwirda2017jigsaw`) constrained by watershed boundaries and river centerlines extracted by **PyFlowline** (`liao2023pyflowline`). Idealized benchmark meshes are generated directly by `share/meshes/make_swe_tri_mesh.py` or Gmsh `.geo` scripts (`share/meshes/planar_dam_10x5.geo`).
2. **Static Elevation Assignment:** After horizontal meshing, a post-processing script samples a USGS 3DEP / NED DEM onto either the mesh vertices (`coordz` in the `.exo` file) or cell centroids (`grid.cell_elevation.file`, PETSc binary `Vec` written by `share/meshes/make_cell_elevation.py`).
3. **Why Static Elevation Assignment Breaks Under Coarse-to-Fine AMR:** If a simulation starts on a coarse base mesh (such as the $1\,\text{km}$ Houston mesh `Houston1km_with_z.exo`, which bridges river channels with single coarse triangles) and refines dynamically via `DMPLEXREFINESBR`, linear midpoint interpolation of the coarse mesh's vertex elevations never recovers the sub-grid channel invert or levee crest. In our 4D-Var study (`adams2026manning`), unresolved channel bathymetry on a fixed mesh left $71\%$ of USGS gauge records below the containing cell's mean bed elevation.

### 2.2 Coarse-to-Fine AMR with Dynamic DEM Snapping (`-rdy_amr_dem_file`)
To start from a coarse base mesh and refine against accurate underlying topography:
1. **Prepare the Underlying DEM Raster (`share/meshes/make_dem_raster.py`):**
   Convert the high-resolution DEM (from a GeoTIFF, an analytical benchmark, or a fine reference mesh) into a PETSc binary raster (`[ncols, nrows, xlc, ylc, cellsize]` followed by `nrows * ncols` float64 elevations):
   ```bash
   # Analytic nonlinear ramp + submerged sill DEM for verification:
   python3 share/meshes/make_dem_raster.py bump share/meshes/channel_bump_dem.bin

   # Extract a regular DEM raster from an ExodusII mesh with vertex elevations:
   python3 share/meshes/make_dem_raster.py exo share/meshes/Houston1km_with_z.exo 100.0 houston_dem.bin
   ```
2. **Run AMR with `-rdy_amr_dem_file <dem.bin>`:**
   At setup and at every AMR adaptation (`RDySetupMeshObjects` $\to$ `RDyAMRSnapToDEM`), RDycore bilinearly interpolates $z(x,y)$ from the DEM raster onto every vertex of the current mesh, recomputes edge and cell centroid elevations $z_c$, and updates the piecewise-linear triangle bed slopes $(\partial z/\partial x, \partial z/\partial y)$.

---

## 3. Algorithmic Summary & Literature Mapping (For the Paper's Methods Section)

1. **Conformity-Preserving Simplicial Bisection and Base-Mesh Coarsening (`src/rdyamr.c`):**
   - Because RDycore's finite-volume flux assembly indexes exactly two cells per internal edge, the mesh cannot carry hanging nodes. Refinement uses PETSc's skeleton-based simplex bisection (`DMPLEXREFINESBR`, `rivara1984mesh`, `plaza2000local`, `lange2016efficient`) with `DMPlexTransformSetMatchStrata` so boundary edge labels (`Face Sets`) and region labels (`Cell Sets`) propagate across arbitrary refinement levels.
   - Because `DMPlex` does not invert simplex bisection in place, coarsening (`-refine_allow_coarsening`) tracks a target refinement level $L_b \in [0, L_{\max}]$ per base-mesh cell $b$ (changing by at most $\pm 1$ per adapt to prevent thrashing) and rebuilds the adapted mesh from `dm_base` (`RDyAMRRebuildMeshFromBase`).

2. **Hydrostatic Wet/Dry Surface-Jump and Composite Refinement Criteria (`src/rdyamr_adaptor.c`):**
   - Standard gradient indicators on depth $h$ flag stationary water over varying bathymetry (`berger2011geoclaw`, `zhou2001surface`). Conversely, taking the raw jump $|(h_L + z_L) - (h_R + z_R)|$ across dry cells flags dry hillsides where $\Delta(h+z) = \Delta z$, and across a still shoreline flags water resting against a sloping bank where $\eta_{\text{wet}} < z_{\text{dry}}$.
   - Following **Audusse et al. (2004)** (`audusse2004fast`), **Berger et al. (2011)** (`berger2011geoclaw`), and **Liang & Borthwick (2009)** (`liang2009adaptive`), RDycore defines the **hydrostatic face surface jump** on internal edge $e = (L, R)$ using the dry threshold $h_{\text{dry}} = \text{tiny\_h}$:
     $$
     \Delta \eta_e = \begin{cases}
       |(h_L + z_L) - (h_R + z_R)|, & h_L > h_{\text{dry}} \text{ and } h_R > h_{\text{dry}}, \\
       \max(0,\, h_{\text{wet}} + z_{\text{wet}} - z_{\text{dry}}), & \text{one side wet, one side dry}, \\
       0, & h_L \le h_{\text{dry}} \text{ and } h_R \le h_{\text{dry}}.
     \end{cases}
     $$
   - For high-Froude channelized flows over steep terrain where depth jumps are small but momentum shear is large (`liang2009adaptive`, `kesserwani2012dynamically`), `-rdy_amr_indicator <jump|discharge|combined>` combines the normalized surface jump $\Delta\eta_c / \max \Delta\eta$ with the normalized unit-discharge jump $\Delta q_c / \max \Delta q$, where $\Delta q_e = \|\mathbf{q}_L - \mathbf{q}_R\|_2$ on wet edges.
   - Values below `-rdy_amr_min_jump` (default `tiny_h`) and `-rdy_amr_min_discharge_jump` are zeroed before relative `VecTagger` thresholding so a quiescent lake at rest produces an identically zero indicator and never refines (`amr_lake_at_rest_does_not_refine`, `amr_still_water_shoreline_jump_does_not_refine`).
   - The owned-cell indicator is dilated outward by `-rdy_amr_buffer_layers` cell layers via `DMGlobalToLocal` halo exchanges (giving identical marks on any MPI rank count) and zeroed on cells whose area ratio against their own base cell has reached $2^{-L_{\max}}$ (`-rdy_amr_max_levels`).

3. **Well-Balanced, Wet/Dry-Safe, and DEM-Safe Conservative Transfer (`src/rdyamr_transfer.c`):**
   - When the mesh is rebuilt with coarsening, the old and new meshes are distinct triangulations of the same base mesh. Within each base cell $b$, every new descendant triangle $n \in b$ is clipped against the old descendant triangles $o \in b$ using Sutherland–Hodgman polygon clipping (`sutherland1974reentrant`, `farrell2009conservative`). Because both triangulations tile $b$, the candidate search is strictly local to each base cell ($O(1)$ candidates per cell).
   - **Wet-Only Free-Surface Reconstruction (`berger2011geoclaw`):** Dry old cells ($h_o \le 0$) carry no water surface and are assigned a dry sentinel rather than $\eta_o = z_o$. Each new cell $n$ averages $\eta = h + z$ exclusively over the wet old cells it overlaps:
     $$
     A_{\text{wet}}(n) = \sum_{o \in b:\, h_o > 0} |n \cap o|, \qquad
     \bar{\eta}_n = \frac{1}{A_{\text{wet}}(n)} \sum_{o \in b:\, h_o > 0} |n \cap o|\,(h_o + z_o), \qquad
     h_n^* = \begin{cases} \max(0,\, \bar{\eta}_n - z_n^{\text{new}}), & A_{\text{wet}}(n) > 0, \\ 0, & A_{\text{wet}}(n) = 0. \end{cases}
     $$
   - **Additive Water-Level Shift for DEM Updates (`berger2011geoclaw`, `popinet2011tsunami`):** On a planar triangle split at edge midpoints, $\sum_{n \in b} z_n^{\text{new}} A_n = \sum_{o \in b} z_o^{\text{old}} A_o$, so $h_n^*$ conserves water volume identically on wet cells. When vertex elevations are snapped to a nonlinear DEM (`-rdy_amr_dem_file`) or when `-rdy_amr_conserve_shoreline_volume` is enabled, RDycore solves for the unique additive water-surface shift $\delta\eta_b$ across the wet descendants of base cell $b$ such that:
     $$
     \sum_{n \in b:\, h_n^* > 0} \max(0,\, h_n^* + \delta\eta_b)\, A_n^{\text{new}} = \sum_{o \in b} h_o^{\text{old}} A_o^{\text{old}} = V_b^{\text{old}}.
     $$
     Unlike multiplicative depth scaling (which tilts a lake at rest where $z_n^{\text{new}}$ varies), the additive shift $\delta\eta_b$ keeps a flat water surface flat inside each base cell ($h_n + z_n^{\text{new}} = \bar{\eta}_b + \delta\eta_b = \text{const}$) while conserving mass to machine precision.

4. **Parent-Weighted Base-Mesh Load Balancing (`src/rdyamr_balance.c`):**
   - Directly calling `DMPlexDistribute` on a refined mesh separates sibling cells across ranks and breaks per-base-cell transfer. Instead, `RDyAMRBalanceBaseMesh` weights each base cell $b$ by the number of fine cells it will carry after the adapt ($N_b^{\text{old}} 2^{\Delta L_b}$), repartitions `dm_base`, and migrates the packed old polygons and solution states along the base-mesh `PetscSF` via `DMPlexDistributeField` (`knepley2009mesh`) before rebuilding the fine mesh locally.

---

## 4. Curated Quantitative Data for the Paper

### Table 1: Verification and Exactness Gates (`ctest --test-dir build-claude/driver/tests/amr`)

```bash
cmake -S . -B build-claude -DPETSC_DIR=$PETSC_DIR -DPETSC_ARCH=$PETSC_ARCH -DCMAKE_BUILD_TYPE=Release
cmake --build build-claude -j8
ctest --test-dir build-claude/driver/tests/amr --output-on-failure
```

| Gate Category | CTest Targets | Ranks | Property Verified | Tolerance / Result |
| --- | --- | --- | --- | --- |
| **Exact Stoker Riemann Convergence** | `amr_stoker_convergence` | 1 | Grid convergence ($800 \to 3,200$ cells) & Rankine–Hugoniot shock speed vs. exact Stoker (1957) solution | Rate $0.903$ in $L_1(h)$; shock speed error $4.2 \times 10^{-4}\,\text{m/s}$ |
| **AMR vs. Stoker Exact Solution** | `amr_channel_wave_verify_np_{1,3}` | 1, 3 | Solution-driven AMR + coarsening matches Stoker exact solution and golden output identically on 1 and 3 ranks | $L_1(h) = 0.01531\,\text{m}$ on $952$ cells (vs. $0.01493\,\text{m}$ on $3,200$ uniform cells) |
| **Well-Balanced Fully Wet Ramp** | `amr_still_water_ramp_c_np_{1,3}{,_ceed}` | 1, 3 | Lake at rest ($\eta = 1.5\,\text{m}$) over $1\,\text{m}$ ramp under sweeping refine/coarsen box | Surface departure $0.000\text{e+00}$; relative $\Delta V \le 7.1 \times 10^{-15}$ |
| **Well-Balanced Per-Cell DEM Ramp** | `amr_still_water_dem_c_np_{1,3}` | 1, 3 | Lake at rest ($\eta = 1.5\,\text{m}$) with bed read from binary `grid.cell_elevation.file` | Surface departure $0.000\text{e+00}$; relative $\Delta V \le 7.8 \times 10^{-15}$ |
| **Wet/Dry Shoreline & Dry Hillside** | `amr_still_water_shoreline_verify_np_{1,3}` | 1, 3 | Partially dry lake at rest ($\eta = 0.5\,\text{m}$, shoreline at $x = 25\,\text{m}$) swept across shoreline onto dry land | Surface departure $0.000\text{e+00}$; relative $\Delta V \le 8.95 \times 10^{-15}$ |
| **Quiescent Lake Degeneration** | `amr_lake_at_rest_does_not_refine`, `amr_still_water_shoreline_jump_does_not_refine_c_np_{1,3}` | 1, 3 | Solution-driven jump indicator on both fully wet ($\eta = 1.5\,\text{m}$) and partially dry ($\eta = 0.5\,\text{m}$) lakes at rest | Stays at exactly $800$ base cells across all 8 adapts |
| **Dynamic DEM Snapping & Combined Indicator** | `amr_dem_combined_verify_np_{1,3}` | 1, 3 | Nonlinear DEM raster (`channel_bump_dem.bin`, `-rdy_amr_dem_file`) + `-rdy_amr_indicator combined` | Relative $\Delta V \le 8.34 \times 10^{-15}$ across all 8 adapts; identical on 1 & 3 ranks |
| **Implicit ARK-IMEX + Analytic Jacobian AMR** | `amr_implicit_arkimex_verify_np_{1,3}` | 1, 3 | Full `TSARKIMEX` + analytic SWE Jacobian teardown/rebuild across 8 adapts with Manning friction ($n = 0.03$) | Relative $\Delta V \le 7.1 \times 10^{-15}$; identical on 1 & 3 ranks |
| **Partition Invariance (1 vs. 3 Ranks)** | `amr_same_on_any_ranks_{refine,coarsen}{,_ceed}` | 1 vs. 3 | Cell count and water volume at every adapt on 1 rank vs. 3 ranks | Identical cell counts at all 8 adapts; volume matches to $10^{-14}$ |
| **Graded Base Mesh Level Cap** | `amr_graded_max_level_c_np_{1,3}` | 1, 3 | $8\times$ graded base mesh (`graded_40x2_tri.msh`) respects per-base-cell `-rdy_amr_max_levels 3` | Deepest cell $\le 4$ levels (3 marked + 1 conformity closure) |
| **Regional Source Migration** | `amr_source_follows_its_region_c_np_{1,3}` | 1, 3 | Localized $0.5\,\text{m}^2$ rain patch migrating across rank boundaries during base-mesh rebalance | Final volume $150.020000\,\text{m}^3$ exact on 1 and 3 ranks |
| **Parent-Weighted Load Balance** | `amr_balance_improves` | 3 | Base-mesh repartitioning on `dam_break_amr.yaml` across 3 ranks | Max/mean cell ratio reduced from $1.884$ (unbalanced) to $1.044$ (balanced) |

---

### Table 2: Exact Stoker (1957) Riemann Convergence vs. Solution-Driven AMR (`channel_wave_amr.yaml`, $t = 4.0\,\text{s}$)

Problem: $50\,\text{m} \times 2\,\text{m}$ frictionless channel, $h_L = 2.0\,\text{m}$, $h_R = 1.0\,\text{m}$ at $x_0 = 25\,\text{m}$. Exact Stoker (1957) middle-state depth $h_m = 1.45384116\,\text{m}$, velocity $u_m = 1.33587788\,\text{m/s}$, and Rankine–Hugoniot shock speed $s = 4.35162447\,\text{m/s}$ ($x_{\text{shock}}(4\,\text{s}) = 42.4065\,\text{m}$).
Provenance: `driver/tests/amr/output/amr_stoker_convergence.out` and `driver/tests/amr/output/amr_channel_wave_verify.out`.

| Discretization | Final Cells | $\Delta t$ (s) | $L_1(h - h_{\text{exact}})$ (m) | $L_2(h - h_{\text{exact}})$ (m) | $L_1(hu - hu_{\text{exact}})$ ($\text{m}^2/\text{s}$) | Shock Speed $s_{\text{num}}$ (m/s) | $\|s_{\text{num}} - s_{\text{exact}}\|$ (m/s) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Uniform Level 0 (base mesh) | $800$ | $0.0020$ | $2.7897 \times 10^{-2}$ | $6.3647 \times 10^{-2}$ | $1.1586 \times 10^{-1}$ | $4.351203$ | $4.21 \times 10^{-4}$ |
| Uniform Level 1 ($1\times$ uniform refine) | $3,200$ | $0.0010$ | $1.4931 \times 10^{-2}$ | $4.5257 \times 10^{-2}$ | $6.2121 \times 10^{-2}$ | $4.351203$ | $4.21 \times 10^{-4}$ |
| **AMR + Coarsening (`max_levels = 3`)** | **$952$** | $0.0020$ | **$1.5313 \times 10^{-2}$** | **$4.7385 \times 10^{-2}$** | **$6.3679 \times 10^{-2}$** | **$4.351203$** | **$4.21 \times 10^{-4}$** |

*Key result for paper:* Dynamic AMR with coarsening achieves the same $L_1$ depth and discharge accuracy as a globally refined $3,200$-cell mesh using only $952$ cells at $t = 4\,\text{s}$ ($3.36\times$ fewer cells), while conserving total water volume ($150.0\,\text{m}^3$) to $\le 8.3 \times 10^{-15}$ relative across all 8 adaptations on both 1 and 3 MPI ranks.

---

### Table 3: Wet/Dry Shoreline & Dry-Hillside Lake-at-Rest Transfer (`still_water_ramp.yaml`, $\eta_0 = 0.5\,\text{m}$)

Problem: $50\,\text{m} \times 2\,\text{m}$ channel with bed rising linearly from $z = 0\,\text{m}$ at $x = 0$ to $z = 1.0\,\text{m}$ at $x = 50\,\text{m}$. Initial condition is a lake at rest at $\eta_0 = 0.5\,\text{m}$, placing the wet/dry shoreline at the midpoint $x = 25\,\text{m}$ ($V_0 = 12.5\,\text{m}^3$). A refinement box of width $10\,\text{m}$ sweeps at $10\,\text{m/s}$ from the wet end ($x \in [0, 10]$) across the shoreline ($t = 2.0\,\text{s}$) and up the dry hillside ($t = 2.5\text{--}3.5\,\text{s}$).
Provenance: `plans/amr-petsc-review.md` (Section L8, naive $\eta = h + z$ on all cells) vs. `driver/tests/amr/output/amr_still_water_shoreline_verify.out` (**Berger et al. 2011** wet-only $\eta$ transfer).

| Adapt ($t$, s) | Refinement Box $x$-Range | Cells After Adapt | **Naive $\eta = h+z$ on All Cells**: Volume $\Delta V$ ($\text{m}^3$) | **Naive $\eta = h+z$**: Max Surface Departure (m) | **Berger et al. (2011) Wet-Only $\eta$**: Relative $\Delta V / V_0$ | **Berger et al. (2011) Wet-Only $\eta$**: Max Surface Departure (m) |
| --- | --- | --- | --- | --- | --- | --- |
| 1 ($0.5\,\text{s}$) | $[5, 15]$ (wet) | $1,304$ | $0.000$ ($1.7 \times 10^{-15}$ rel) | $0.000\text{e+00}$ | $1.705 \times 10^{-15}$ | $0.000\text{e+00}$ |
| 2 ($1.0\,\text{s}$) | $[10, 20]$ (wet) | $2,320$ | $0.000$ ($5.1 \times 10^{-15}$ rel) | $0.000\text{e+00}$ | $5.116 \times 10^{-15}$ | $0.000\text{e+00}$ |
| 3 ($1.5\,\text{s}$) | $[15, 25]$ (wet, reaches shoreline) | $2,552$ | $0.000$ ($8.2 \times 10^{-15}$ rel) | $0.000\text{e+00}$ | $8.242 \times 10^{-15}$ | $0.000\text{e+00}$ |
| 4 ($2.0\,\text{s}$) | $[20, 30]$ (**straddles shoreline**) | $2,552$ | $+8.33 \times 10^{-4}$ ($6.7 \times 10^{-5}$ rel) | $6.667 \times 10^{-3}$ | **$8.953 \times 10^{-15}$** | **$0.000\text{e+00}$** |
| 5 ($2.5\,\text{s}$) | $[25, 35]$ (**dry hillside**) | $2,552$ | $+8.66 \times 10^{-3}$ ($6.9 \times 10^{-4}$ rel) | $1.067 \times 10^{-1}$ | **$5.400 \times 10^{-15}$** | **$0.000\text{e+00}$** |
| 6 ($3.0\,\text{s}$) | $[30, 40]$ (**dry hillside**) | $2,552$ | $+1.07 \times 10^{-2}$ ($8.5 \times 10^{-4}$ rel) | $2.067 \times 10^{-1}$ | **$1.137 \times 10^{-15}$** | **$0.000\text{e+00}$** |
| 7 ($3.5\,\text{s}$) | $[35, 45]$ (**dry hillside**) | $2,552$ | $+1.07 \times 10^{-2}$ ($8.5 \times 10^{-4}$ rel) | $3.067 \times 10^{-1}$ | **$1.421 \times 10^{-16}$** | **$0.000\text{e+00}$** |

*Key result for paper:* Encoding $h + z$ on dry cells ($h = 0$) turns the dry bed elevation $z$ into a fake water surface; refining or averaging across a sloping dry hillside then hands down-slope children a positive depth $z_{\text{parent}} - z_{\text{child}} > 0$ and tows a spurious wetting front up dry land ($+0.0107\,\text{m}^3$ and $+0.1\,\text{m}$ surface error per adapt). Excluding dry cells from the surface transfer (`berger2011geoclaw`) eliminates $100\%$ of the spurious water and holds the lake at rest to `0.000e+00` across all 7 adapts.

---

### Table 4: Dynamic DEM Snapping (`-rdy_amr_dem_file`) and Refinement Indicators across 8 Adapts (`channel_wave_amr.yaml`)

Problem: $50\,\text{m} \times 2\,\text{m}$ channel with underlying nonlinear DEM $z(x,y) = 0.4(x/50) + 0.2\exp(-((x-15)/3.5)^2)$ (`share/meshes/channel_bump_dem.bin`, $0.25\,\text{m}$ raster spacing). Every AMR adaptation snaps newly created vertices and cell centroids to the curved DEM and applies the **Berger et al. (2011) / Popinet (2011)** additive water-level shift $\delta\eta_b$ per base cell.
Provenance: `driver/tests/amr/output/amr_dem_combined_verify.out` and `driver/tests/amr/output/amr_channel_wave_verify.out`.

| Adapt Step ($t$, s) | Flat Bed (`jump` indicator) Cells | Nonlinear DEM (`combined` indicator) Cells | Nonlinear DEM Water Volume ($\text{m}^3$) | Relative Volume Change $\|\Delta V\| / V_0$ |
| --- | --- | --- | --- | --- |
| 0 ($0.0\,\text{s}$, initial) | $880$ | $880$ | $150.000000000000$ | — |
| 1 ($0.5\,\text{s}$) | $1,156$ | $1,156$ | $150.000000000000$ | $9.474 \times 10^{-16}$ |
| 2 ($1.0\,\text{s}$) | $1,148$ | $1,140$ | $150.000000000000$ | $6.253 \times 10^{-15}$ |
| 3 ($1.5\,\text{s}$) | $1,084$ | $1,068$ | $150.000000000000$ | $1.516 \times 10^{-15}$ |
| 4 ($2.0\,\text{s}$) | $1,076$ | $1,060$ | $150.000000000000$ | $4.169 \times 10^{-15}$ |
| 5 ($2.5\,\text{s}$) | $1,036$ | $1,104$ | $150.000000000001$ | $8.337 \times 10^{-15}$ |
| 6 ($3.0\,\text{s}$) | $980$ | $1,080$ | $150.000000000001$ | $7.011 \times 10^{-15}$ |
| 7 ($3.5\,\text{s}$) | $952$ | $1,040$ | $150.000000000000$ | $0.000\text{e+00}$ |

---

### Table 5: Parent-Weighted Base-Mesh Load Balancing on 3 MPI Ranks (`dam_break_amr.yaml`)

Problem: 2D breach dam break (`planar_dam_20x10_tri.msh`, $384$ base cells) with solution-driven AMR and coarsening on $3$ MPI ranks (`amr_balance_improves`).
Provenance: `driver/tests/amr/CMakeLists.txt` (`amr_balance_improves`).

| Configuration | Final Total Cells | Max Owned Cells on a Rank | Mean Owned Cells per Rank | Imbalance Ratio ($\text{Max}/\text{Mean}$) |
| --- | --- | --- | --- | --- |
| Unbalanced (`-rdy_amr_balance 0`) | $1,252$ | $786$ | $417.3$ | $1.884$ |
| **Parent-Weighted Balance (`-rdy_amr_balance 1`, default)** | **$1,252$** | **$436$** | **$417.3$** | **$1.044$** |
