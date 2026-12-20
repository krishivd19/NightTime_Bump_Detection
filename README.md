# Night-time speed bump detection
[Open the notebook in Google Colab](https://colab.research.google.com/github/krishivd19/NightTime_Bump_Detection/blob/main/B0_Roboflow.ipynb)

Open B0_Roboflow.ipynb in Google Colab. Select a GPU and add ROBOFLOW_API_KEY under Secrets, enabling notebook access. Run cells in order. Drive stores checkpoints and videos under MyDrive/BumpsB0. Check the displayed labels before training. Try 2 epochs before the full 100. For inference only, run 1–2 and 9–12 with your own trusted checkpoint path.

[QU Bumps v2](https://universe.roboflow.com/qu-j2rlc/bumps-woskd/dataset/2) • [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Polygons become boxes, the two bump classes merge and other annotations are removed. Exact duplicate images are skipped. Augmented copies may cross splits. Review any missing label files before treating them as background.

Use short authorized night clips. Outputs are silent with approximate frame times. Visual inspection cannot establish night recall or warning lead time. This is an offline research baseline. Keep credentials, footage, weights and executed notebook outputs out of Git.

Cell 3 checks Roboflow access before export. If access fails, replace the private workspace key in Colab Secrets and retry that cell. Never paste keys into notebook code or commit executed outputs. Cell 7 saves baseline.json with split counts, class IDs, versions and GPU alongside training checkpoints in Drive.
