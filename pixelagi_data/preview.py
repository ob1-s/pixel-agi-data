"""Generate an honest, labeled contact sheet of source images, never invented sprites."""
from __future__ import annotations
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
from .core import jsonl_read


def checker(size: tuple[int, int], cell: int = 8) -> Image.Image:
    bg = Image.new("RGBA", size, (33, 39, 55, 255))
    dr = ImageDraw.Draw(bg)
    for y in range(0, size[1], cell):
        for x in range(0, size[0], cell):
            if ((x // cell) + (y // cell)) % 2:
                dr.rectangle((x, y, x + cell - 1, y + cell - 1), fill=(51, 59, 78, 255))
    return bg


def contact_sheet(root: Path, manifest: Path, target: Path, max_items: int = 32, columns: int = 4) -> None:
    records = jsonl_read(manifest)[:max_items]
    tw, th, label_h = 220, 244, 34
    rows = max(1, (len(records) + columns - 1) // columns)
    sheet = Image.new("RGB", (tw * columns, th * rows), (16, 20, 32))
    draw = ImageDraw.Draw(sheet)
    for i, it in enumerate(records):
        p = (manifest.parent / it["image"]) if "image" in it else (root / it["path"])
        im = Image.open(p).convert("RGBA")
        # Preview only: crop around art to make thin silhouettes readable.
        # Dataset targets remain unmodified full-frame RGBA images.
        bbox = im.getchannel("A").getbbox()
        if bbox:
            pad = 2
            im = im.crop((max(0, bbox[0] - pad), max(0, bbox[1] - pad),
                          min(im.width, bbox[2] + pad), min(im.height, bbox[3] + pad)))
        scale = max(1, min(8, 184 // max(im.size)))
        scaled = im.resize((im.width * scale, im.height * scale), Image.Resampling.NEAREST)
        panel = checker((tw - 16, th - label_h - 16), 12)
        panel.alpha_composite(scaled, ((panel.width - scaled.width) // 2, (panel.height - scaled.height) // 2))
        x0, y0 = (i % columns) * tw + 8, (i // columns) * th + 8
        sheet.paste(panel.convert("RGB"), (x0, y0))
        label = it["unit_id"].replace("kenney_", "Kenney ").replace("boss_", "boss: ").replace("_", " ")
        draw.text((x0, y0 + panel.height + 4), label[:31], fill=(228, 235, 248))
        st = it["stats"]
        draw.text((x0, y0 + panel.height + 17), f'{st["width"]}x{st["height"]} · {st["colors_rgba"]} colors · CC0', fill=(143, 160, 189))
    target.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(target)
