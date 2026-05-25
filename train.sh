CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
HF_HOME=../hf_cache \
HF_DATASETS_CACHE=../hf_cache/datasets \
torchrun --nproc_per_node=8 main.py \
  --data_set hf_parquet \
  --data_path ./imagenet_1k \
  --nb_classes 1000 \
  --model vit_base_patch16_224 \
  --batch_size 128 \
  --epochs 50 \
  --lr 1e-3 \
  --warmup_epochs 5 \
  --num_workers 8 \
  --drop_path 0.1 \
  --model_ema true \
  --model_ema_eval true \
  --output_dir ./outputs/imagenet1k_vit_1 \
  --log_dir ./outputs/imagenet1k_vit_1/tb \
  --save_ckpt_freq 50 \
  --remove_layernorm_1 true \
  --remove_layernorm_2 false \
  --dynamic_tanh False