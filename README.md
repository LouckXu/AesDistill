<p align="center">
  <img src="assets/banner.svg" width="100%" alt="AesDistill: Distilling Generative Aesthetics for Image Color Enhancement">
</p>
<p align="center">
  Chuanzhi Xu · Chengkun Yue · Huiqi Liang · Haoyang Li<br>
  Zihan Deng · Qingwen Zeng · Pengfei Ye · Weidong Cai
</p>
<p align="center">
  <a href="https://arxiv.org/abs/2611.25635"><strong>arXiv paper</strong></a> &nbsp;·&nbsp;
  <a href="weights/aesdistill_student.pt?raw=true"><strong>Download student weights</strong></a> &nbsp;·&nbsp;
  <a href="#quick-start">Quick start</a> &nbsp;·&nbsp;
  <a href="#results">Results</a>
</p>

**AesDistill** learns how four generative image editors adjust color and tone. Its **1.13M-parameter student** takes a source image and a choice of teacher style. It predicts color transforms from a small preview and applies them at the original pixel positions, keeping the geometry of the scene intact.

![Three FiveK scenes showing the input, expert edit, four teacher edits, and the AesDistill Student output.](assets/teaser.webp)

## Quick start

From the repository root, install the dependencies in a Python 3.12 environment. Replace `photo.jpg` with your own sRGB image.

```bash
python -m pip install -r requirements.txt
python infer.py --input photo.jpg --output enhanced.png --teacher flux2_dev
```

The command loads the bundled best student checkpoint and writes a full-resolution PNG. It runs on CUDA when available and otherwise on CPU. To enhance a folder with a gentler adjustment, use a strength between 0 (original) and 1 (full edit).

```bash
python infer.py --input photos --output enhanced --teacher firered_edit_v1p1 --strength 0.6
```

One checkpoint supports all four editing styles. Select the style with `--teacher`.

| FLUX.2-dev | Step1X-Edit | HunyuanImage | FireRed-Image-Edit |
| :--- | :--- | :--- | :--- |
| `flux2_dev` | `step1x_v1p2` | `hunyuan3_distil` | `firered_edit_v1p1` |

## How it works

![AesDistill's training and inference pipeline.](assets/pipeline.webp)

Generative teachers sometimes change scene details while editing color. During training, **Confidence-Aware Correspondence** finds matching regions between the source and teacher edit. **Confidence-Weighted Color Supervision** gives reliable pixel matches more weight. A regional loss also teaches the student how colors are distributed within each area.

At inference, the student uses its **Teacher-Conditioned Color Transforms** alone. It predicts RGB curves, a global affine transform, and local color corrections in a bilateral grid. Only color rendering runs at full resolution.

## Results

The student ranks **first among 21 enhancement methods**, directly behind the four generative teachers. The table shows Joint Score for the student, the two highest-ranked baselines, and the input. Higher is better.

| Method | FiveK | PPR10K | Joint Score across both |
| :--- | ---: | ---: | ---: |
| **AesDistill Student** | **74.25** | **75.25** | **74.75** |
| DeepLPF | 74.00 | 61.00 | 67.50 |
| HDRNet | 66.00 | 62.25 | 64.12 |
| Unedited input | 25.25 | 46.50 | 35.88 |

The evaluation covers 500 FiveK images and 2,286 PPR10K images. The same student uses the FLUX.2-dev condition on FiveK and the FireRed-Image-Edit condition on PPR10K. Joint Score averages percentile ranks over 12 aesthetic and 4 image-quality assessments, then weights the two datasets equally.

To reproduce the joint ranking from the included dataset-level assessment means, run `python joint_score.py`.

## Dataset and training

The **AesDistill Dataset** pairs 16,161 source images from FiveK and PPR10K with 64,644 teacher edits. **The dataset will be released upon acceptance.** To train with your own paired images, follow the [training guide](docs/training.md).

## Citation

```bibtex
@article{xu2026aesdistill,
  title   = {{AesDistill}: Distilling Generative Aesthetics for Image Color Enhancement},
  author  = {Xu, Chuanzhi and Yue, Chengkun and Liang, Huiqi and Li, Haoyang and
             Deng, Zihan and Zeng, Qingwen and Ye, Pengfei and Cai, Weidong},
  journal = {arXiv preprint arXiv:2611.25635},
  year    = {2026},
  url     = {https://arxiv.org/abs/2611.25635}
}
```

The project code is released under the [MIT License](LICENSE). The teaser and pipeline reproduce figures from the [AesDistill paper](https://arxiv.org/abs/2611.25635) by the authors above, converted to WebP under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). See the [third-party notices](THIRD_PARTY.md) for dependencies and pretrained components.
