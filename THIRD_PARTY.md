# External components

- MobileNetV3-Small is instantiated through torchvision. Its ImageNet weights initialize the student encoder during training. The supplied student checkpoint includes the trained encoder. See https://pytorch.org/vision/stable/models/mobilenetv3.html and the torchvision BSD-3-Clause license at https://github.com/pytorch/vision/blob/main/LICENSE.
- Offline correspondence uses DINOv2-Small through Hugging Face Transformers: https://huggingface.co/facebook/dinov2-small. DINOv2 is released under Apache-2.0. Its weights are downloaded separately and are not included.
- PyTorch, torchvision, NumPy, Pillow, PyYAML, and Transformers are external dependencies distributed under their respective licenses. The torchvision BSD notice is included in [licenses/torchvision.txt](licenses/torchvision.txt).
- FiveK and PPR10K are distributed by their dataset providers. The paper uses FLUX.2-dev, Step1X-Edit, HunyuanImage and FireRed-Image-Edit to generate training targets. The released student runs independently of these models.
