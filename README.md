# Python-Based MDRS Bioequivalence Assessment for Generic Nasal Spray Products
Comparative PASS and FAIL case studies (synthetic data).

    pip install numpy scipy pandas scikit-image matplotlib reportlab pillow
    python mdrs_be_pipeline.py --scenario equivalent --outdir results_equivalent   # Case Study A
    python mdrs_be_pipeline.py --scenario different  --outdir results_different    # Case Study B
    python mc_replicates.py --scenario equivalent --seeds 101 102 103 ...          # replicate study (appends to replicates.csv)
    python mc_replicates.py --scenario different  --seeds 101 102 103 ...
    python build_combined_report.py                                                # MDRS_BE_combined_report.pdf

All images and spectra are simulated. Replace simulate_fov() / classify_raman() inputs to use real instrument data.
