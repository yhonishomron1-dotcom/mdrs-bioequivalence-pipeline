# Python-Based MDRS Bioequivalence Assessment for Generic Nasal Spray Products

## Overview

This repository demonstrates a complete Python workflow for Morphologically Directed Raman Spectroscopy (MDRS) bioequivalence assessment of generic nasal spray suspension products using synthetic datasets.
This project was developed as a proof-of-concept workflow demonstrating the application of MDRS, Raman spectroscopy, statistical analysis, and Python automation for bioequivalence assessment.

The workflow integrates:

- Image segmentation
- Raman particle classification
- Particle size distribution (PSD) analysis
- D10, D50, and D90 calculations
- Confidence interval estimation
- Monte Carlo replicate studies
- Automated PDF report generation

## Case Studies

### Case Study A
Bioequivalent generic formulation (PASS)

### Case Study B
Non-bioequivalent generic formulation (FAIL)

## Installation

```bash
pip install numpy scipy pandas scikit-image matplotlib reportlab pillow
```

## Running the Analysis

```bash
python mdrs_be_pipeline.py --scenario equivalent --outdir results_equivalent
python mdrs_be_pipeline.py --scenario different --outdir results_different

python mc_replicates.py --scenario equivalent --seeds 101 102 103
python mc_replicates.py --scenario different --seeds 101 102 103

python build_combined_report.py
```

## Output

The pipeline generates:

- MDRS particle datasets
- Raman classification outputs
- Particle-size metrics
- Confidence intervals
- Comparative bioequivalence assessments
- Graphical visualisations
- Automated PDF reports

## Disclaimer

All images, spectra, datasets, and results are synthetic and intended for educational, research demonstration, and portfolio purposes only. This repository demonstrates analytical and software-development concepts and does not represent a validated regulatory method for FDA, MHRA, EMA, or other regulatory submissions.
