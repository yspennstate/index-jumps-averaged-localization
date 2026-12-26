# Index jumps for nearest-neighbor and chiral Hamiltonians with bounded critical moments

Yitzchak Shmalo

## Abstract

In every even dimension d≥2 we construct a path of ergodic nearest-neighbor Hamiltonians whose absolute index drops from one to zero while the averaged d-th displacement moment of the Fermi projection stays bounded. Almost surely at each time the spectral subspace near zero is spanned by eigenvectors of simple eigenvalues. The neighborhood depends on time and may be a gap. In every odd dimension at least three a chiral path has the same jump with a complete exponentially localized eigenbasis and simple eigenvalues simultaneously at all times almost surely. The moment bound then holds for all bounded Borel functions of norm at most one, with the supremum inside the average. Both paths can be smooth in operator norm, uniformly in the sample. Conversely, under convergence in probability of the entries of the flattened Hamiltonian, the lower limit of the absolute index change is bounded by a dimensional constant times the critical moment lost at infinity.

Paper: [index-jumps-averaged-localization.pdf](index-jumps-averaged-localization.pdf)

DOI: [10.5281/zenodo.25653078](https://doi.org/10.5281/zenodo.25653078)

## Files

- `index-jumps-averaged-localization.tex`, `index-jumps-averaged-localization.pdf`: the paper
- `figures.py`: computes the data and draws the data figures (Python 3, NumPy, Matplotlib)
- `degrees.csv`, `derivatives.csv`, `functional_calculus.csv`, `ordering.csv`, `tails.csv`, `transfer.csv`: the data behind the figures
- `index-jumps-averaged-localization.notation.json`: the symbol map for the table of notation

## Reproducing the figures

    python figures.py
    pdflatex index-jumps-averaged-localization.tex
    pdflatex index-jumps-averaged-localization.tex
    pdflatex index-jumps-averaged-localization.tex
