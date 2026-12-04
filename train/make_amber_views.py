from pathlib import Path
from PIL import Image, ImageEnhance, ImageOps

SRC = Path("/home/hq1351@ad.wayne.edu/home/hal/datasets/AMBER/images/image")
OUT = Path("/home/hq1351@ad.wayne.edu/home/hal/datasets/AMBER/perturbed_images/equivalent_mild")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}

def make_mild_view(image):
    width, height = image.size

    # Resize down slightly, then back to the original dimensions.
    smaller = image.resize(
        (max(1, int(width * 0.9)), max(1, int(height * 0.9))),
        Image.Resampling.LANCZOS,
    )
    image = smaller.resize((width, height), Image.Resampling.LANCZOS)

    image = ImageEnhance.Brightness(image).enhance(1.03)
    image = ImageEnhance.Contrast(image).enhance(1.03)
    return image

def main():
    if not SRC.is_dir():
        raise FileNotFoundError(f"Source image folder not found: {SRC}")

    OUT.mkdir(parents=True, exist_ok=True)
    files = sorted(
        path for path in SRC.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not files:
        raise RuntimeError(f"No images found in {SRC}")

    for path in files:
        with Image.open(path) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
            image = make_mild_view(image)

            output_path = OUT / path.name
            if path.suffix.lower() == ".png":
                image.save(output_path, format="PNG")
            else:
                image.save(output_path, format="JPEG", quality=95)

    print(f"Wrote {len(files)} images to: {OUT}")

if __name__ == "__main__":
    main()