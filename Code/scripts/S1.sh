

python IFS+HALO_main.py\
  --stage s1 \
  --data playground/data/chip.parquet \
  --image-root playground/images \
  --out ckpt_s1 \
  --llava-model liuhaotian/llava-v1.5-7b \
  --batch-size 16 \
  --epochs 25 \
  --device cuda \
  --num-perturb 100 \
  --mask-ratio 0.97 \
  --log-every 5
51

