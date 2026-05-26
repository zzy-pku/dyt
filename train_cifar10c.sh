CUDA_VISIBLE_DEVICES=0 \
HF_HOME=./data/hf_cache \
HF_DATASETS_CACHE=./data/hf_cache/datasets \
torchrun --nproc_per_node=1 main.py \
  --data_set hf_cifar10_c \
  --data_path ./data/hf_cifar10/plain_text \
  --id_data_path ./data/hf_cifar10/plain_text \
  --ood_data_path ./data/hf_cifar10_c \
  --nb_classes 10 \
  --model convnext_tiny \
  --input_size 32 \
  --batch_size 128 \
  --epochs 100 \
  --lr 1e-3 \
  --warmup_epochs 5 \
  --num_workers 8 \
  --mixup 0 \
  --cutmix 0 \
  --smoothing 0 \
  --model_ema false \
  --model_ema_eval false \
  --output_dir ./outputs/cifar10c_convnext_tiny \
  --log_dir ./outputs/cifar10c_convnext_tiny/tb \
  --save_ckpt_freq 10 \
  --dynamic_tanh false
