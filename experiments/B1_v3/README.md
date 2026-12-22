# B1 v3 • Indian low-light background experiment

The goal is to improve detection of unpainted bumps without increasing nuisance alerts. This experiment can only partially evaluate that goal. No new dashcam video with a verified Indian location, car viewpoint, night lighting and an unpainted crossing was identified. Do not interpret a road without visible lane paint as a confirmed speed bump.

## Data and split

[IDD-AW](https://iddaw.github.io/) RGB via the [research mirror](https://huggingface.co/datasets/Furqan7007/IDDAW_OFFICIAL). See frames.csv for exact SHA256 values and groups. Research terms apply. No images committed.

* Training adds 23 reviewed low-light road backgrounds from sequences 148, 159 and 160 already represented in B1 v2. These have no clearly visible bump and may have incomplete ground truth.
* Separate review uses 106 distinct IDD-AW samples from sequences 106 (night transitioning to twilight), 131 (includes narrow roads with little visible paint), 149 and 80 (twilight). Sequence 131 frame 7 duplicates frame 6 and was removed. Samples are presented at four per second for inspection. This is a slideshow. Timestamps, crossing events and false alarms per minute cannot be inferred.
* Existing B1 v2 contributes 197 training images. Every other sorted a-prefixed training frame is repeated once, giving 220 unique images and 252 presentations per epoch. These night positives originate from Shenoy et al. Their vehicle type and capture locations are unverified. No new positive examples.
* The 38 original validation frames determine checkpoint selection. The additional 35 challenge frames are unchanged. They have been used for previous comparisons, so they are a regression check. Keep a separate unseen route for a future final test.

## Reproduction

Use Python 3.12, ultralytics 8.4.250, CPU, OpenCV and FFmpeg. Place the B1 v2 data directory at v2, and save a trusted B1 v2 checkpoint as pilot_v2.pt. Run in a fresh directory.

```bash
python reproduce.py /path/to/IDD-AW
bash run.sh
```

The comparison uses confidence 0.25, NMS IoU 0.50, input size 640 and positive match IoU 0.50. Count reviewed negative frames with one or more predictions. Separately count predictions on the unlabelled Indian sequences. A candidate must improve unpainted matches without increasing background alarms or losing striped matches to be recommended. Real Indian crossing evaluation remains necessary.

## Next recordings

Use original constant-frame-rate clips with location evidence such as a route log or recognizable landmark, a confirmed car mount and continuous footage before and after the vehicle passes over the hump. Check adjacent frames for raised geometry, shadow and the vehicle passing over the same feature. Exclude ambiguous seams and rumble strips. Manually review the entire frame before assigning an empty label. Keep whole roads, including repeat passes, in one split.

```bash
python extract.py recording.mp4 --start 10 --end 17 --route route_A --split train --location-evidence "describe verified location" --crossing-evidence "describe crossing and time"
```

The extractor samples about four frames per second, records provenance and rejects route or file reuse across splits. It creates a review queue only. Verify labels and duplicates manually before training.
