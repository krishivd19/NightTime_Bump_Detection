# Night-time speed bump detection
[Open the notebook in Google Colab](https://colab.research.google.com/github/krishivd19/NightTime_Bump_Detection/blob/main/B0_Roboflow.ipynb)

Open B0_Roboflow.ipynb in Google Colab. Select a GPU and add ROBOFLOW_API_KEY under Secrets, enabling notebook access. Run cells in order. Drive stores checkpoints and videos under MyDrive/BumpsB0. Check the displayed labels before training. Try 2 epochs before the full 100. For inference only, run 1–2 and 9–12 with your own trusted checkpoint path.

[QU Bumps v2](https://universe.roboflow.com/qu-j2rlc/bumps-woskd/dataset/2) • [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Polygons become boxes, the two bump classes merge and other annotations are removed. Exact duplicate images are skipped. Augmented copies may cross splits. Review any missing label files before treating them as background.

Use short authorized night clips. Outputs are silent with approximate frame times. Visual inspection cannot establish night recall or warning lead time. This is an offline research baseline. Keep credentials, footage, other weights and executed notebook outputs out of Git.

Cell 3 checks Roboflow access before export. If access fails, replace the private workspace key in Colab Secrets and retry that cell. Never paste keys into notebook code or commit executed outputs. Cell 7 saves baseline.json with split counts, class IDs, versions and GPU alongside training checkpoints in Drive.

## Run B0 outside Colab

Use Python 3.12 with PyTorch for your device, then install `ultralytics==8.4.250` and `pyyaml`. Extract QU Bumps v2 in YOLOv8 format into raw/ with data.yaml at its root.

```bash
python train_b0.py raw --device cpu --output runs
# After interruption, keep the prepared dataset under runs/ and use the actual run folder.
python train_b0.py raw --resume runs/B0/weights/last.pt --device cpu
```

Use --device 0 for a CUDA GPU. The default is 100 epochs with patience 20, 640 px input, batch 8 and seed 42. Each new run stores prepared data under the output directory. Keep that directory until training and validation finish. Record metrics from results.csv only after completed epochs.

The initial v2 export contained 2,160 training images, 68 validation images and 34 test images. After exact deduplication, the prepared training split contained 1,844 images with 2,064 bump boxes. Validation contained 80 boxes and test contained 45. These counts describe the dataset, not detector performance.

## T4 progress monitoring

The Colab notebook requests and verifies a T4. Run cells 1–7 to start a fresh 100-epoch job. Cell 7 disables early stopping for this run. Colab availability and session limits still apply. Drive receives progress.json after each validation. The standalone CPU script retains patience 20.

Optional public reporting requires a short-lived fine-grained GitHub token restricted to this repository with Contents read/write, stored as B0_GITHUB_TOKEN in Colab Secrets. Review the code before enabling access and set PUBLISH = True in cell 7. The callback commits a run-specific JSON report to main at epoch 1 and every tenth epoch. It sends run ID, GPU name, epoch and validation metrics only. Revoke access after the run. Upload failures do not stop training.


## Shared checkpoint

After publication, clone the repository or [download best.pt](https://github.com/krishivd19/NightTime_Bump_Detection/raw/refs/heads/main/best.pt). Only load trusted weights. In Colab, upload the file to /content and set `best = Path("/content/best.pt")` in section 9 before inference.

To publish, use optional section 17 after training or upload the trained best.pt to the repository root via GitHub. Only the root best.pt is exempt from the weights ignore rule. Training directories remain ignored.
