# Physical Validation Benchmarks

To guarantee that `3D_Print_FEA_Solver` captures real layer-by-layer and raster-direction 3D-printing anisotropy (not just idealized isotropic FEA), Phase 3 validates against a **two-tier experimental benchmark**:

---

## 1. Song et al. (2017) — Pure Intrinsic Orthotropy Benchmark
- **Citation:** Y. Song, Y. Li, W. Song, K. Yee, K.-Y. Lee, V.L. Tagarielli, *"Measurements of the mechanical response of unidirectional 3D-printed PLA"*, **Materials & Design**, 123 (2017), pp. 154–164.
- **Material:** Commercial 1.75 mm PLA filament.
- **Fabrication:** Printed via FDM into **fully dense, strictly unidirectional solid blocks** layer-by-layer (all rasters aligned along a single axis) and then **CNC-machined** into tensile, compression, and fracture specimens along $0^\circ$, $45^\circ$, $90^\circ$, and $Z$-build directions. Removing perimeter shells cleanly isolates intrinsic raster + interlayer orthotropy.
- **Reference Elastic Constants:**
  - $E_1 \approx 2.89\text{ GPa}$ (along extrusion raster)
  - $E_2 \approx 1.46\text{ GPa}$ (transverse in-plane)
  - $G_{12} \approx 0.817\text{ GPa}$
  - $\nu_{12} \approx 0.35$
- **Role in Validation:** Verifies pure 3D orthotropic elasticity, off-axis $45^\circ$ shear coupling, and $Z$-build interlayer anisotropy without perimeter contamination.

---

## 2. AbouelNour et al. (2024) — End-to-End G-code Dog-Bone Benchmark
- **Citation:** Y. AbouelNour, N. Rakauskas, G. Naquila, N. Gupta, *"Tensile testing data of additive manufactured ASTM D638 standard specimens with embedded internal geometrical features"*, **Nature Scientific Data**, 11, Article 506 (2024).
- **DOI:** `10.1038/s41597-024-03369-y`
- **Material:** PLA printed via FFF/FDM.
- **Fabrication:** As-printed **ASTM D638** tensile dog-bone specimens built flat on the bed with **raw modified G-code files** (baseline solid + embedded internal geometrical void/defect variants across specific layer percentages, Types A–Q), tested on a universal testing machine for full stress-strain curves, UTS, and strain at UTS.
- **Role in Validation:** Validates the full pipeline (`G-code -> voxelizer -> local orientation frames -> orthotropic JAX FEA -> effective stiffness & failure zone localization`) against real physical Instron data.

---

## Data Policy
Raw downloaded `.gcode` and `.csv` benchmark files belong in `benchmarks/data/` (gitignored). Phase 3 will add reproducible fetch/verification scripts with SHA-256 checksums so every machine (Windows laptop & Linux RTX 5090) validates against identical benchmark files.
