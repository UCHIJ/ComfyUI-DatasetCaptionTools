"""ComfyUI Dataset Caption Tools

Three small nodes for captioning an image dataset in one run:

* Load Images From Folder (Batch)  - every image in a folder, as a list, plus
                                     matching filenames and the folder path.
* Save Image (Exact Name)          - writes <folder>/<subfolder>/<name>.png
* Save Text (Exact Name)           - writes <folder>/<subfolder>/<name>.txt

Outputs go into a subfolder (default "cropped") created INSIDE the dataset
folder you loaded from, and keep the original file names, so image and caption
pairs line up for trainers.
"""

import os
import re

import numpy as np
import torch
from PIL import Image, ImageOps

import folder_paths

CATEGORY = "dataset"
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
_EXT_RE = re.compile(r"^[A-Za-z0-9]{1,10}$")
_DRIVE_RE = re.compile(r"^[A-Za-z]:")


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def _resolve_source(folder):
    """Relative paths are looked up inside ComfyUI's input folder."""
    folder = folder.strip().strip('"')
    if not folder:
        raise ValueError("Set the 'folder' field to the folder containing your images.")
    folder = os.path.expanduser(folder)
    if not os.path.isabs(folder):
        folder = os.path.join(folder_paths.get_input_directory(), folder)
    folder = os.path.abspath(folder)
    if not os.path.isdir(folder):
        raise ValueError(f"Folder not found: {folder}")
    return folder


def _clean_name(name):
    """Keep only the final path component so a name can never escape the folder."""
    stem = os.path.basename(str(name).replace("\\", "/")).strip()
    if not stem or stem in (".", ".."):
        raise ValueError(f"Invalid filename: {name!r}")
    return stem


def _clean_subfolder(subfolder):
    """A simple relative folder name. Absolute paths and '..' are rejected."""
    raw = subfolder.strip().strip('"').replace("\\", "/")
    if not raw.strip("/"):
        raise ValueError(
            "'subfolder' must not be empty (this protects your original images "
            "from being overwritten)."
        )
    parts = [p for p in raw.split("/") if p]
    if raw.startswith("/") or _DRIVE_RE.match(raw) or any(p in (".", "..") for p in parts):
        raise ValueError("'subfolder' must be a simple relative name like 'cropped'.")
    return os.path.join(*parts)


def _target_dir(folder, subfolder):
    folder = folder.strip().strip('"')
    if folder:
        base = os.path.abspath(os.path.expanduser(folder))
    else:  # no folder connected: fall back to ComfyUI's output folder
        base = folder_paths.get_output_directory()
    path = os.path.join(base, _clean_subfolder(subfolder))
    os.makedirs(path, exist_ok=True)
    return path


# --------------------------------------------------------------------------
# nodes
# --------------------------------------------------------------------------
class DCT_LoadImagesFromFolder:
    """Loads every image in a folder as a list. Downstream nodes then run once
    per image. Also outputs the file names (no extension) and the folder."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"folder": ("STRING", {"default": "", "multiline": False})}}

    RETURN_TYPES = ("IMAGE", "STRING", "STRING")
    RETURN_NAMES = ("images", "filenames", "folder")
    OUTPUT_IS_LIST = (True, True, False)
    FUNCTION = "load"
    CATEGORY = CATEGORY

    @classmethod
    def IS_CHANGED(cls, folder):
        return float("nan")  # always re-scan the folder

    def load(self, folder):
        path = _resolve_source(folder)

        files = sorted(
            f for f in os.listdir(path)
            if os.path.isfile(os.path.join(path, f))
            and os.path.splitext(f)[1].lower() in IMAGE_EXTS
        )
        if not files:
            raise ValueError(f"No images found in: {path}")

        stems = [os.path.splitext(f)[0] for f in files]
        dupes = sorted({s for s in stems if stems.count(s) > 1})
        if dupes:
            raise ValueError(
                "Several images share a name and would overwrite each other's "
                f"output (e.g. {dupes[0]}.png and {dupes[0]}.jpg). Rename them first."
            )

        images = []
        for f in files:
            try:
                with Image.open(os.path.join(path, f)) as img:
                    img = ImageOps.exif_transpose(img).convert("RGB")
                    arr = np.array(img).astype(np.float32) / 255.0
            except Exception as e:
                raise ValueError(f"Could not read image '{f}': {e}")
            images.append(torch.from_numpy(arr)[None,])

        return (images, stems, path)


class DCT_SaveImage:
    """Saves <folder>/<subfolder>/<filename>.png using the exact name given."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
                "filename": ("STRING", {"forceInput": True}),
                "folder": ("STRING", {"forceInput": True}),
                "subfolder": ("STRING", {"default": "cropped", "multiline": False}),
                "overwrite": ("BOOLEAN", {"default": True}),
            }
        }

    RETURN_TYPES = ()
    FUNCTION = "save"
    OUTPUT_NODE = True
    CATEGORY = CATEGORY

    def save(self, images, filename, folder, subfolder, overwrite):
        out_dir = _target_dir(folder, subfolder)
        stem = _clean_name(filename)
        for i in range(len(images)):
            name = stem if i == 0 else f"{stem}_{i}"
            path = os.path.join(out_dir, f"{name}.png")
            if os.path.exists(path) and not overwrite:
                continue
            arr = (images[i].cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)
            Image.fromarray(arr).save(path, compress_level=4)
        return {}


class DCT_SaveText:
    """Saves <folder>/<subfolder>/<filename>.<extension> using the exact name."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "text": ("STRING", {"forceInput": True}),
                "filename": ("STRING", {"forceInput": True}),
                "folder": ("STRING", {"forceInput": True}),
                "subfolder": ("STRING", {"default": "cropped", "multiline": False}),
                "extension": ("STRING", {"default": "txt", "multiline": False}),
                "overwrite": ("BOOLEAN", {"default": True}),
            }
        }

    RETURN_TYPES = ()
    FUNCTION = "save"
    OUTPUT_NODE = True
    CATEGORY = CATEGORY

    def save(self, text, filename, folder, subfolder, extension, overwrite):
        out_dir = _target_dir(folder, subfolder)
        stem = _clean_name(filename)
        ext = extension.strip().lstrip(".") or "txt"
        if not _EXT_RE.match(ext):
            raise ValueError("'extension' may only contain letters and digits, e.g. txt")
        path = os.path.join(out_dir, f"{stem}.{ext}")
        if os.path.exists(path) and not overwrite:
            return {}
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)
        return {}


NODE_CLASS_MAPPINGS = {
    "DCT_LoadImagesFromFolder": DCT_LoadImagesFromFolder,
    "DCT_SaveImage": DCT_SaveImage,
    "DCT_SaveText": DCT_SaveText,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "DCT_LoadImagesFromFolder": "Load Images From Folder (Batch)",
    "DCT_SaveImage": "Save Image (Exact Name)",
    "DCT_SaveText": "Save Text (Exact Name)",
}

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
