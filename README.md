# Mode Coverage in a Toy Diffusion Model

This notebook compares MSE and L1 training with standard and reduced reverse noise. It then tests four ways to adapt class 0 in a conditional model while preserving the other seven classes.

## Run in Colab

1. Upload `diffusion_mode_coverage.ipynb` to Google Colab.
2. Select a GPU runtime. The notebook uses PyTorch, NumPy, pandas, and Matplotlib. It generates the data directly.
3. Read the predictions at the top, then run all cells in order. The notebook runs the full experiment. Part 1 uses five training seeds. Part 2 uses one pretrained checkpoint and three fine-tuning seeds per strategy.
4. The saved notebook also shows the two figures and both result tables.

## How to read the results

Part 1 selects the lowest mean forward KL on the fixed 40 × 40 histogram. JS is a secondary check. The target histogram is calculated from the Gaussian mixture. The noise floor compares it against 200 independent samples of the same size. L1 with standard sampling had the lowest KL and JS. MSE with standard sampling gave the closest estimate of the 10% rare mode.

Part 2 measures retention with average mode population error over classes 1–7. With the saved settings, 50% replay kept that error closest to the pretrained baseline. Part 2 mode fractions are conditional on inliers, and the uncertainty reflects a single pretrained checkpoint. See [the two-page report](report_revised.pdf) for results and limitations.


