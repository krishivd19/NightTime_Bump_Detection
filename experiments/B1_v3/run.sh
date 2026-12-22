set -e
export OMP_NUM_THREADS=4
python prepare.py && python train.py pilot_v2.pt >train.log 2>&1
python evaluate.py candidate runs/B1_v3/weights/best.pt >candidate.log
python compare.py >compare.log
