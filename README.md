# Graft-to-day-30 T-cell clonal continuity analysis

This repository accompanies the Bone Marrow Transplantation submission.

## Public inputs
- GSE295359 and source-study `t_cells_metadata.csv` release
- GSE269338
- GSE307215

Public source files are not redistributed. Place downloaded inputs in `data/` and run scripts from the repository root. Derived patient-level and clone-level tables are in `derived_data/`.

## Analysis hierarchy
The four-component continuity composite is the primary analysis. Graft-rank and conventional repertoire analyses are supportive post hoc analyses using two-sided exact patient-label permutation tests. Patients are the inferential units.

## Reproducibility
The supplied clone-level table contains 491 graft-anchored clonotypes and was reproduced from the public GSE295359 cell-level metadata. Local development paths have been removed from this repository package.

## Permanent links
- GitHub: https://github.com/Salvation-Zhang/graft-day30-tcr-continuity-agvhd
- All-version Zenodo DOI: https://doi.org/10.5281/zenodo.21623428

## License
Analysis code is released under the MIT License. Derived tables should be cited using the Zenodo DOI above; original source datasets remain subject to their source-study terms.
