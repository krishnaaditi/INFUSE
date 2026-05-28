
python IFS+HALO_main.py \
  --stage s2 \
  --data playground/data/chip.parquet \
  --image-root playground/images \
  --out ckpt_s2 \
  --llava-model liuhaotian/llava-v1.5-7b \
  --s1-ckpt ckpt_s1/checkpoint-s1-epoch \
  --batch-size 16 \
  --epochs 25 \
  --device cuda \
  --log-every 5
  
  
  
  
