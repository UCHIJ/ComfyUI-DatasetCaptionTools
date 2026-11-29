# ComfyUI Dataset Caption Tools

Caption a whole image dataset in a single ComfyUI run.

Point the workflow at a folder of images. Each image is cropped/resized, captioned by a vision-language model, and saved with its caption under the **same file name**, ready to use in a LoRA trainer:

```
my_dataset/
├── horse.jpg            <- originals, never touched
├── fox.png
└── cropped/             <- created for you
    ├── horse.png
    ├── horse.txt
    ├── fox.png
    └── fox.txt
```

## What's included

| Item | What it does |
| --- | --- |
| **Load Images From Folder (Batch)** | Loads every image in a folder as a list. Outputs the images, their file names (no extension), and the folder path. |
| **Save Image (Exact Name)** | Saves `<folder>/<subfolder>/<name>.png`. No counter suffix. |
| **Save Text (Exact Name)** | Saves `<folder>/<subfolder>/<name>.txt` (extension configurable). No counter suffix. |
| `workflows/dataset_caption_workflow.json` | Ready-made workflow: load → crop to 1024x1024 → caption → save pairs. |

ComfyUI's stock save nodes add a counter (`image_00001_.png`), so an image and its caption never end up with matching names. These nodes write the exact name instead.

## Install

**Git**

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/<your-username>/ComfyUI-DatasetCaptionTools
```

**Manual**: download the repo, put the `ComfyUI-DatasetCaptionTools` folder in `ComfyUI/custom_nodes/`.

Then **fully restart ComfyUI** (not just refresh the browser). The nodes appear under the `dataset` category. No extra Python packages are needed; it uses what ComfyUI already ships with (torch, numpy, Pillow).

## Quick start

1. Drag `workflows/dataset_caption_workflow.json` onto the ComfyUI canvas.
2. Set the loader's `folder` to your image folder (full path, or a folder name inside ComfyUI's `input` directory).
3. Check the model loader (see [Model](#model)).
4. Press **Run once**. Captions are written when the run finishes.

## Where files are saved

Outputs go to `<dataset folder>/<subfolder>`. The dataset folder comes from the loader's `folder` output, so every dataset gets its own `cropped` folder next to its images, and different datasets never overwrite each other.

- Change the output folder name with the `subfolder` field on the save nodes (default `cropped`).
- `subfolder` must be a simple relative name. Empty values, absolute paths and `..` are rejected, so the nodes can't overwrite your originals or write outside the dataset folder.
- If the save nodes' `folder` input is left unconnected, they fall back to ComfyUI's `output` folder.
- `overwrite` (default on): turn it off to skip files that already exist, which is handy for resuming a partial run.

## Model

The workflow uses ComfyUI's built-in **TextGenerate** node with a Qwen3-VL text encoder loaded through **CLIPLoader**. Download it into `ComfyUI/models/text_encoders/`:

- [qwen3vl_4b_fp8_scaled.safetensors](https://huggingface.co/Comfy-Org/Qwen3-VL/resolve/main/text_encoders/qwen3vl_4b_fp8_scaled.safetensors)

Then select it in the CLIPLoader. You need a recent ComfyUI that includes the `TextGenerate` node. Any other vision-language model that works with `TextGenerate` can be swapped in.

Larger vision-language models generally describe fine detail and colors more accurately than small ones, so use the biggest one your hardware handles.

## The caption prompt

The prompt in the TextGenerate node asks for two to four paragraphs of plain prose, 150 to 300 words, covering the style and line work, main subjects, secondary elements, background, and composition, with precise color names for color images and tonal values for monochrome ones. It forbids markdown, symbolism and artist names.

Things you may want to change:

- **Caption content only, not style.** If you're training a style LoRA, delete the phrase "including the specific art style and line work". Whatever the captions don't describe is more likely to be absorbed by the LoRA as the style itself.
- **Length.** Change "150 to 300 words" to suit your trainer.
- **Max tokens.** `max_length` is 1024. If captions are cut off mid-sentence, raise it. To check a finished run for cut-off captions:

  ```bash
  grep -L '[.!?"”]$' my_dataset/cropped/*.txt
  ```

- **Trigger words.** Add one to every caption afterwards, for example:

  ```bash
  sed -i '1s/^/mytrigger style. /' my_dataset/cropped/*.txt
  ```

## How it behaves

- ComfyUI runs each node over **all** images before moving to the next node. Cropped images are saved first, and the **captions are written at the end**, once every image has been captioned. If you stop the run early you'll have the images but no text files.
- The loader reads **every image into memory** at once. Very large folders (thousands of images) can use a lot of RAM. Split big datasets into batches.
- Supported formats: png, jpg, jpeg, webp, bmp, tif, tiff. Transparency is dropped (images are converted to RGB).
- Two images with the same name but different extensions (`a.png` and `a.jpg`) would overwrite each other's output, so the loader stops with an error. Rename one.
- The nodes always re-scan the folder, so adding images and running again works.

## Security note

These nodes write files wherever the workflow tells them to. That's what lets them save next to your dataset, but it also means you should **only run workflows you trust**, as with any workflow that uses custom nodes. File names are reduced to a bare name and `subfolder` can't contain `..` or absolute paths, but the `folder` value is taken as given.

## Troubleshooting

| Problem | Fix |
| --- | --- |
| Nodes don't appear | The folder must be directly inside `custom_nodes/`, and ComfyUI must be fully restarted. Check the startup log's import list for this pack. |
| "Folder not found" | Use the full path, or a folder name inside ComfyUI's `input` directory. |
| "subfolder must not be empty" | Enter a folder name such as `cropped`. This is deliberate. |
| Only one caption is produced | Check that the loader's `images` output goes through to TextGenerate and the save nodes without being batched. Report it as an issue with your ComfyUI version. |
| Captions have `###` or `**` | Make sure the prompt still contains the "No markdown" instruction, or switch to a larger model. |

## License

Choose a license for this repository and add it here (MIT is a common choice for custom nodes).
