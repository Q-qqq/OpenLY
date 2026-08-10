## 🐛 Bug: `autocast_list` loses image filename after `exif_transpose`

### Environment

- ultralytics version: latest
- Pillow version: 10.x+

### Description

When passing a list of image file paths to `model.predict()`, the `autocast_list()` function in `ultralytics/data/loaders.py` converts them to PIL Images via `ImageOps.exif_transpose(Image.open(...))`. However, `exif_transpose` returns a **copy** of the image (either via `.transpose()` or `.copy()`), which does **not** preserve the `filename` attribute from the original `ImageFile` object.

This causes `LoadPilAndNumpy.__init__` to fall back to generated names like `image0.jpg` instead of the real file path, which then propagates to `result.path` in the prediction results.

### Steps to Reproduce

```python
from PIL import Image, ImageOps

# Open an image from a file path
img = Image.open("/path/to/image.jpg")
print(img.filename)  # → "/path/to/image.jpg"  ✅

# After exif_transpose
transposed = ImageOps.exif_transpose(img)
print(transposed.filename)  # → ""  ❌ (attribute missing or empty)
```

Or with ultralytics:
```python
from ultralytics import YOLO

model = YOLO("yolo11n.pt")
results = model.predict(["/path/to/image1.jpg", "/path/to/image2.jpg"])

for r in results:
    print(r.path)  # → "image0.jpg", "image1.jpg"  ❌ (should be real paths)
```

### Root Cause

In `ultralytics/data/loaders.py:643-646`:

```python
ImageOps.exif_transpose(Image.open(urllib.request.urlopen(im) if str(im).startswith("http") else im))
```

`Image.open(path)` returns an `ImageFile` object with `filename` set to the real path. But `ImageOps.exif_transpose(image, in_place=False)` always returns a new image:

- **With EXIF rotation**: returns `image.transpose(method)` → new image, no `filename`
- **Without rotation**: returns `image.copy()` → copy, no `filename`

Then in `LoadPilAndNumpy.__init__` (line 516):

```python
self.paths = [getattr(im, "filename", "") or f"image{i}.jpg" for i, im in enumerate(im0)]
```

Since `filename` is lost, `getattr` returns `""`, falling back to `f"image{i}.jpg"`.

### Proposed Fix

Preserve the filename after `exif_transpose`. For example:

```python
im = Image.open(urllib.request.urlopen(im) if str(im).startswith("http") else im)
im = ImageOps.exif_transpose(im)
# Preserve filename from original ImageFile
if hasattr(im, "filename") and not im.filename:
    im.filename = original_filename
```

Or use `in_place=True` where possible:

```python
im = Image.open(urllib.request.urlopen(im) if str(im).startswith("http") else im)
filename = getattr(im, "filename", "")
im = ImageOps.exif_transpose(im)
if filename and not getattr(im, "filename", ""):
    im.filename = filename
```

### Impact

- `result.path` returns fake filenames like `image0.jpg` instead of the actual file path
- Downstream code relying on `result.path` for saving labels, associating results with source images, etc. will fail or produce incorrect output
