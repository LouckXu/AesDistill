"""Render full-resolution images with the supplied AesDistill Student."""

import argparse
from pathlib import Path

import torch
from PIL import Image

from aesdistill.data import load_image
from aesdistill.model import AesDistillStudent


def load_student(checkpoint, device):
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = AesDistillStudent(state["model_config"], len(state["teachers"]), load_pretrained=False)
    model.load_state_dict(state["model"], strict=True)
    return model.to(device).eval(), state["teachers"]


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path(__file__).resolve().parent / "weights" / "aesdistill_student.pt",
    )
    parser.add_argument(
        "--input", type=Path, required=True, help="An image or directory of images."
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="A PNG file or output directory."
    )
    parser.add_argument(
        "--teacher",
        required=True,
        choices=["flux2_dev", "step1x_v1p2", "hunyuan3_distil", "firered_edit_v1p1"],
    )
    parser.add_argument("--strength", type=float, default=1.0)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--full-precision", action="store_true")
    args = parser.parse_args()
    if not 0 <= args.strength <= 1:
        parser.error("--strength must be between 0 and 1.")
    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    )
    model, teachers = load_student(args.checkpoint, device)
    if args.teacher not in teachers:
        parser.error(f"The checkpoint supports these teacher conditions: {', '.join(teachers)}")
    teacher = torch.tensor([teachers.index(args.teacher)], device=device)
    batch = args.input.is_dir()
    paths = (
        sorted(
            p
            for p in args.input.rglob("*")
            if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".tif", ".tiff")
        )
        if batch
        else [args.input]
    )
    if not paths:
        parser.error("No input images found.")
    for path in paths:
        source = load_image(path)[None].to(device)
        use_bf16 = (
            device.type == "cuda" and not args.full_precision and torch.cuda.is_bf16_supported()
        )
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            image = model(source, teacher, strength=args.strength)["image"][0]
        pixels = (
            (image.float().clamp(0, 1) * 255).round().to(torch.uint8).cpu().permute(1, 2, 0).numpy()
        )
        dest = (
            args.output / path.relative_to(args.input).with_suffix(".png") if batch else args.output
        )
        dest.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(pixels).save(dest, format="PNG")
    print(f"Rendered {len(paths)} images with {args.teacher}.")


if __name__ == "__main__":
    main()
