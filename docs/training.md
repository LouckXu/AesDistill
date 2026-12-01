# Training AesDistill Student

The training code takes source images and corresponding teacher edits. It first caches patch matches and confidence weights with DINOv2-Small, then fits one student across all four teacher conditions. The AesDistill dataset will be released upon acceptance.

## Prepare your own images

Run the commands from the repository root with Python 3.12. Install the training dependencies and use a PyTorch and torchvision pair compatible with your device.

```bash
python -m pip install -r requirements-train.txt
```

Use an sRGB PNG for each source and each edit. The file stem is the source ID. The four directory names under `teachers/` are the condition IDs in [the configuration](../configs/aesdistill.yaml).

```text
dataset/
  my_photos/
    sources/scene01.png
    teachers/flux2_dev/scene01.png
    teachers/step1x_v1p2/scene01.png
    teachers/hunyuan3_distil/scene01.png
    teachers/firered_edit_v1p1/scene01.png
```

Create a CSV with one row per source image. The `dataset` field names the image collection under `dataset/`. Assign each source and its four edits to one split. Keep related captures together when splitting a collection.

```csv
dataset,source_id,split
my_photos,scene01,train
my_photos,scene02,validation
```

## Cache matches and train

```bash
python build_manifest.py --splits splits.csv
python cache_correspondence.py --data-root dataset --cache-root cache --device cuda
python train.py --data-root dataset --cache-root cache --output runs/student --device cuda
```

The cache step downloads DINOv2-Small on first use. Training initializes the student encoder from torchvision's MobileNetV3-Small weights. Both commands read the manifest at `data/pairs.jsonl` and use the training and validation splits.

The paper trains with 384 × 384 views and an effective batch size of 16 for 30 epochs. The global transform trains first, and the local transform reaches full strength at epoch six. Every two epochs, validation averages the color loss plus 0.25 times the regional distribution loss within each dataset and teacher group, then weights the groups equally. The released weights come from epoch 12.

`best.pt` holds the student with the lowest validation loss. To render an image with your trained model, run

```bash
python infer.py --checkpoint runs/student/best.pt --input input.jpg --output enhanced.png --teacher flux2_dev
```
