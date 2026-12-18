# UDGCN

PyTorch implementation of **UDGCN** (Uncertainty-Aware Dynamic Graph Convolutional Network with Regional Super-Nodes for Multi-Site Photovoltaic Power Forecasting).

## Requirements & Installation

- Python >= 3.10
- PyTorch >= 2.1 (CUDA recommended)

```bash
conda create -n udgcn python=3.10 -y
conda activate udgcn
pip install -r requirements.txt
```

## Datasets

All benchmarks use publicly available multi-site PV datasets (not included in this repository):

- **US NREL (Eastern 228 sites / Western 195 sites, 5-min)**: [NREL Solar Power Data](https://www.nrel.gov/grid/solar-power-data.html)
- **Netherlands Utrecht (47 sites, 15-min)**: Visser et al., *J. Renew. Sustain. Energy*, 2022
- **Australia UNISOLAR (41 sites, 15-min)**: Wimalaratne et al., *BuildSys*, 2022

Convert raw NREL 5-min CSVs to `data/<region>/dataset.npz`:

```bash
python scripts/prepare_nrel_data.py \
    --input /path/to/nrel_csvs \
    --out-dir data/eastern \
    --max-sites 228 --seq-len 16 --horizon 16 --split 0.8 0.1 0.1
```

## Usage

```bash
# 1. Train & evaluate UDGCN on NREL Eastern and Western clusters
python run_v5_experiment.py

# Or train / test a single cluster directly
python train.py --region eastern --out-dir runs/eastern_v5_fair \
    --stage both --stage-a-loss mse --epochs-a 40 --epochs-b 20 --patience 5 \
    --batch-size 64 --lr 1e-3 --channels 32 --heads 4 --rank 4 \
    --topk 8 --attn-neighbours 12 --n-regions 12 --geo-weight 0.0 \
    --moe-aux-weight 1e-5 --train-stride 4 --seed 42 \
    --use-region --use-moe --multihop --vel-pool \
    --use-st-interleave --st-cheb-v5 --use-phys-inp \
    --use-horizon-dec-v5 --use-het-cov --directed-gconv
python test.py --region eastern --ckpt runs/eastern_v5_fair/best.pt --cal-mode daylight

# 2. Ablation study & hyperparameter sensitivity (R, N_R)
python run_v5_section6_suite.py --part all
python run_v5_section7_ablation_3seed.py

# 3. Cross-country real-world benchmarks (Utrecht & UNISOLAR)
python run_external_benchmark.py

# 4. Intraday spinning reserve dispatch evaluation
python eval_reserve_dispatch.py
```

## License

[MIT License](LICENSE)
