# IndoorMem: Floorplan as Spatial Scaffold for Consistent Indoor Video Worlds

## [Paper](https://arxiv.org/abs/2611.35610) | [Project page](https://riga2.github.io/indoormem/)

![Teaser](user-imgs/teaser.png)

**TL;DR:** We use a coarse **floorplan** as a shared spatial scaffold for *recalling the past and guiding the future*, enabling consistent long-horizon indoor video generation.

## Setup

Follow [ENVIRONMENT.md](ENVIRONMENT.md) to create the **IndoorMem** environment and download the required weights.

## Quick start

Run from the repository root using the bundled `examples/` directory:
```bash
conda activate IndoorMem

# Validate the examples and local weight files.
python infer.py validate --data-root examples

# Generate one example.
python infer.py all --data-root examples --case case_1 --output-dir outputs/example
```
The default uses **8 GPUs** jointly for each clip. Set `--num-gpus` to `1`, `2`, `4`, or `8` for your hardware; sufficient GPU memory is still required.

To process all 43 examples, or resume the same run:

```bash
python infer.py all --data-root examples --output-dir outputs/examples
python infer.py all --data-root examples --output-dir outputs/examples --resume
```

Use `--case case_1 case_2` to select scenes.

## Input format

Each scene contains four files:

```text
examples/
  case_1/
    000000_832x480.png
    floorplan.dsl
    camera.json
    captions.json
  case_2/
    ...
```

The initial image must be **832 x 480**. `camera.json` contains a complete 24 FPS timeline with `baked_timeline: true`, per-frame camera poses, intrinsics, and door states. Captions must cover every full **243-frame** clip; adjacent clips overlap by one frame.


## Outputs

The single-example command saves its generated video to:

```text
outputs/example/results/case_1/trajectory_000/generated.mp4
```

Prepared controls, caches, and run records are stored under the same output root.
Use `--resume` with unchanged inputs and settings. Choose a new `--output-dir` after changing inputs, weights, or generation settings.

## Citation
If you find this repository useful in your project, please cite the following work. :)
```
@article{li2026indoormem,
  title={IndoorMem: Floorplan as Spatial Scaffold for Consistent Indoor Video Worlds},
  author={Li, Jia and Chen, Yihang and Yan, Han and Ma, Xin and Jin, Yanghua and Cai, Jianfei and Wong, Tien-Tsin},
  journal={arXiv preprint arXiv:2611.35610},
  year={2026}
}
```

## Acknowledgments
Many thanks to the authors for sharing their codes and models:
- [DiffSynth-Studio](https://github.com/modelscope/diffsynth-studio)
- [MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3)
- [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B)
- [VGGT-Omega](VGGT-omega.github.io)
- [Lingbot-map](https://github.com/robbyant/lingbot-map)
