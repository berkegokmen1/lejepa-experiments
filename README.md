# LeJEPA

A reimplementation of [LeJEPA](https://arxiv.org/abs/2511.08544) (Balestriero & LeCun, 2025) for learning purposes.

This is my attempt to understand and reproduce the core ideas from the paper. Also most of the code is taken from [this](https://github.com/galilai-group/lejepa) repository.

## Setup

```bash
pip install -r requirements.txt
```

Or use the environment script:
```bash
bash sh/env.sh
```

## Training

```bash
# single gpu
python train.py --config-path=configs --config-name=default

# multi-gpu
accelerate launch train.py --config-path=configs --config-name=default
```

Override any config on the fly:
```bash
python train.py --config-path=configs --config-name=default epochs=50 bs=128 lr=1e-3
```

### Slurm

```bash
sbatch sh/train.sh                    # uses default config
sbatch sh/train.sh imagenet_vit_s8    # full imagenet run
```

## Config

Edit `configs/default.yaml` or pass overrides:

| param | default | what it does |
|-------|---------|--------------|
| `backbone` | vit_small_patch8_224 | any timm model works |
| `proj_dim` | 16 | projector output dim |
| `lamb` | 0.02 | sigreg vs invariance tradeoff |
| `V` | 4 | number of augmented views |
| `epochs` | 100 | training epochs |
| `bs` | 256 | batch size per gpu |
| `lr` | 2e-3 | learning rate |

## References

Balestriero, R., & LeCun, Y. (2025). LeJEPA: Provable and Scalable Self-Supervised Learning Without the Heuristics. [arXiv:2511.08544](https://arxiv.org/abs/2511.08544)