# SumDiff: Sum-of-Costs Guided Diffusion for Collision-Free Motion Planning

Official implementation of **Sum-of-Costs Guided Diffusion for Collision-Free Motion Planning** for the 7-DoF Franka Emika Panda manipulator.

Experiments use the MπNets benchmark (Hybrid, Both and Global test sets; tabletop, cubby, merged cubby and dresser scenes) in PyBullet.

---

## Installation

1. Clone the repository with its submodules:

   ```bash
   git clone --recurse-submodules https://github.com/aysukaplan/SumDiff.git
   cd SumDiff
   ```

2. Set up `robofin`:

   ```bash
   cd robofin
   git checkout v0.0.1
   pip install geometrout==0.0.3.4
   pip install urchin
   pip install -e .
   cd ..
   ```

3. Install the remaining packages:

   ```bash
   pip install torch torchvision h5py einops autolab_core wandb scipy pybullet
   ```

---

## Data and model

1. **Datasets.** Download the test problems from [this link](https://drive.google.com/drive/folders/1PhNjMhYHWwq9IjHTeyR2ydqEhaHxBdUW?usp=drive_link) into the `./datasets` folder:

   ```
   ./datasets/global_solvable_problems.pkl
   ./datasets/hybrid_solvable_problems.pkl
   ./datasets/both_solvable_problems.pkl
   ```

2. **Model folder.** Download the weights from [this link](https://drive.google.com/file/d/14rjbBYeO_TFwtuFl3Lz6hU9Td52hLbIX/view?usp=sharing) and and place it in `./models/.


The expected layout is:

```
SumDiff/
├── benchmark/cfgs/        # evaluation configs
├── datasets/              # *_solvable_problems.pkl
├── models/                # model folder
├── robofin/
├── mpinets/
├── diffusion/
├── guides/
├── lib/
├── urdfs/
├── metrics.py
├── rrt_bridge.py
├── train.py
└── infer.py

```



## Evaluation


| Argument | Description |
|---|---|
| `--cfg_path` | Evaluation config. The test set is chosen by the config, e.g. `both_10iv.yaml` for the Both test set with the 10 intersection-volume costs. |
| `--scene_type` | One of `tabletop`, `cubby`, `merged_cubby`, `dresser`. |
| `--model_path` | Path to the trained weights. |
| `-k`, `--particles` | Number of trajectories denoised in parallel (default: `500`). |
| `-ss`, `--start_step` | Diffusion step at which gradient guidance starts (default: `256`, i.e. guidance at every step). |
| `-g`, `--n_goals` | Number of IK goal configurations tried in order, the top-G setting (default: `10`). |

**Example.** Both test set, merged cubby scenes:

```bash
python infer.py --cfg_path benchmark/cfgs/both_10iv.yaml \
                --scene_type merged_cubby \
                --model_path weights/weights_10000.pt
```

**Top-G setting.** To use only the lowest-cost goal configuration (top-1), or fewer trajectories per goal:

```bash
python infer.py --cfg_path benchmark/cfgs/both_10iv.yaml \
                --scene_type merged_cubby \
                --model_path weights/weights_10000.pt \
                -g 1 -k 500
```


## Acknowledgements

This code builds on [EDMP](https://github.com/vishal-2000/EDMP) and uses the [MπNets](https://github.com/NVlabs/motion-policy-networks) dataset and the [robofin](https://github.com/fishbotics/robofin) library.

