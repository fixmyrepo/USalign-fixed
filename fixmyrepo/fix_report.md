# USalign Prediction Run Report

## Summary
- **Final Status:** SUCCESS ✅
- **Attempts:** 1
- **Sandbox ID:** sb-kvDxyAneCE7L7N6jFUIv5K
- **Execution Time:** ~0.04 seconds

## Inputs Used
The prediction successfully used the following input files:
- **structure1:** `PDB1.pdb` (uploaded to `/root/structure1.pdb`)
  - Length: 250 residues
- **structure2:** `PDB2.pdb` (uploaded to `/root/structure2.pdb`)
  - Length: 166 residues

## Command Executed
```bash
cd /root/USalign && ./USalign /root/structure1.pdb /root/structure2.pdb
```

## Outputs Found
The USalign tool successfully generated alignment results to stdout:

### Alignment Metrics
- **Aligned length:** 119 residues
- **RMSD:** 2.20 Å
- **Sequence Identity:** 82.4% (98/119 identical residues)
- **TM-score (normalized by Structure_1):** 0.42654 (L=250, d0=5.85)
- **TM-score (normalized by Structure_2):** 0.61629 (L=166, d0=4.80)

### Alignment Visualization
The tool produced a visual alignment showing residue pairs within 5.0 Angstrom (marked with `:`) and other aligned residues (marked with `.`).

## Setup Configuration
- **Setup Method:** pip_install
- **Build Command:** `make` (compiled native C++ binary)
- **GPU Required:** No
- **Working Directory:** `/root/USalign`
- **Environment:** Python 3.13.3 (Debian-slim base)

## Repository Edits
No repository edits were required. The prediction ran successfully on the first attempt with the existing configuration.

## Execution Flow
1. ✅ Created Modal sandbox with pip_install setup method
2. ✅ Uploaded input PDB files to sandbox
3. ✅ Executed USalign binary with two structure files
4. ✅ Retrieved alignment results from stdout
5. ✅ Terminated sandbox cleanly

## Notes
- USalign is a native C++ binary that compiled successfully via `make`
- No Python dependencies were required for execution
- The tool completed structural alignment in minimal time (~0.04s CPU time)
- Modal config was accurate and required no fixes
- Example inputs (PDB1.pdb, PDB2.pdb) were present in the repository and worked correctly
