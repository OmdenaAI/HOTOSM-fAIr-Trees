"""Sheets for drawing the crowns nobody mapped in a packaged area: one item per tile with vegetation, shown 2x
with a pixel grid and the mapped OSM trees as magenta circles (the crowns to leave alone).
usage: python -m experiments.relabel.build_unmapped RAW OUT_DIR ID_PREFIX
Writes items.json (id, tile_id, x, y, z), skipped.json (tiles under MIN_GREEN), sheets/, ids_by_sheet.txt."""

import io
import json
import math
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from PIL import Image, ImageDraw, ImageEnhance

from experiments.label_study.hot import TILE_PX, read_hot
from fair_trees.georef import ORIGIN_SHIFT

MIN_GREEN = 0.01
EXCESS_GREEN = 20
SCALE = 2
GRID_STEP, LABEL_STEP = 16, 64  # tile px
MARGIN_M = 2.0  # points this far outside the tile are still drawn (their crown reaches in)
PER_SHEET = 4
GAP = 10
MAGENTA = (255, 0, 255)


def green_share(rgb: np.ndarray) -> float:
    """Share of valid pixels with excess green 2G - R - B above 20 (an alpha of 0 marks a pixel invalid)."""
    valid = rgb[..., 3] > 0 if rgb.shape[-1] == 4 else np.ones(rgb.shape[:2], bool)
    if not valid.any():
        return 0.0
    r, g, b = (rgb[..., i].astype(np.int32) for i in range(3))
    return float(((2 * g - r - b > EXCESS_GREEN) & valid).sum() / valid.sum())


def _tile_images(raw: Path) -> dict[str, bytes]:
    images = {}
    for path in sorted((raw / "data").glob("*.parquet")):
        for batch in pq.ParquetFile(path).iter_batches(columns=["tile_id", "image"], batch_size=256):
            images.update((row["tile_id"], row["image"]["bytes"]) for row in batch.to_pylist())
    return images


def _tile_points(trees, x: int, y: int, z: int) -> list[tuple[float, float]]:
    """Tile pixel positions of the trees within the tile plus MARGIN_M."""
    world = TILE_PX * 2**z
    gx = (trees.geometry.x.to_numpy() + 180) / 360 * world
    gy = (1 - np.arcsinh(np.tan(np.radians(trees.geometry.y.to_numpy()))) / math.pi) / 2 * world
    m_per_px = 2 * ORIGIN_SHIFT / world * math.cos(math.radians(trees.geometry.y.mean()))
    margin = MARGIN_M / m_per_px
    px, py = gx - x * TILE_PX, gy - y * TILE_PX
    near = (px >= -margin) & (px < TILE_PX + margin) & (py >= -margin) & (py < TILE_PX + margin)
    return list(zip(px[near], py[near], strict=True))


def render_item(image: bytes, points: list[tuple[float, float]], item_id: str) -> Image.Image:
    rgb = Image.open(io.BytesIO(image)).convert("RGBA")
    background = Image.new("RGBA", rgb.size, (40, 40, 40, 255))
    tile = Image.alpha_composite(background, rgb).convert("RGB")
    tile = ImageEnhance.Brightness(tile).enhance(1.2).resize((TILE_PX * SCALE,) * 2, Image.NEAREST)
    draw = ImageDraw.Draw(tile)
    for v in range(0, TILE_PX + 1, GRID_STEP):
        colour = (255, 255, 0) if v % LABEL_STEP == 0 else (255, 255, 255)
        d = v * SCALE
        for a, b in (
            ((d, 0), (d, 6)),
            ((0, d), (6, d)),
            ((d, tile.width - 6), (d, tile.width)),
            ((tile.width - 6, d), (tile.width, d)),
        ):
            draw.line([a, b], fill=colour)
        if v % LABEL_STEP == 0:
            draw.text((d + 2, 8), str(v), fill=colour)
            draw.text((8, d + 2), str(v), fill=colour)
    for v in range(GRID_STEP, TILE_PX, GRID_STEP):
        for t in range(0, tile.width, 8):
            draw.point((v * SCALE, t), fill=(200, 200, 200))
            draw.point((t, v * SCALE), fill=(200, 200, 200))
    for px, py in points:
        cx, cy, r = px * SCALE, py * SCALE, 8
        draw.ellipse([cx - r, cy - r, cx + r, cy + r], outline=MAGENTA, width=2)
    draw.text((tile.width - 70, tile.height - 14), item_id, fill=(0, 255, 255))
    return tile


def build(raw: Path, out: Path, prefix: str) -> int:
    """Write the batch for the area packaged at ``raw`` into ``out``; return the number of items."""
    data = read_hot(raw / "labels.parquet", raw / "tiles.parquet")
    images = _tile_images(raw)
    (out / "sheets").mkdir(parents=True, exist_ok=True)
    items, skipped, rendered = [], [], []
    for tile in data.tiles.sort_values("tile_id").itertuples():
        if tile.tile_id not in images:
            continue
        rgba = np.asarray(Image.open(io.BytesIO(images[tile.tile_id])).convert("RGBA"))
        share = green_share(rgba)
        if share < MIN_GREEN:
            skipped.append({"tile_id": tile.tile_id, "green_share": round(share, 4)})
            continue
        item = {
            "id": f"{prefix}_{len(items):05d}",
            "tile_id": tile.tile_id,
            "x": int(tile.x),
            "y": int(tile.y),
            "z": int(tile.z),
        }
        items.append(item)
        rendered.append(
            render_item(
                images[tile.tile_id], _tile_points(data.trees, item["x"], item["y"], item["z"]), item["id"]
            )
        )
    n = TILE_PX * SCALE
    lines = []
    for s in range(0, len(items), PER_SHEET):
        sheet = Image.new("RGB", (n * 2 + GAP, n * 2 + GAP), (40, 40, 40))
        for j, im in enumerate(rendered[s : s + PER_SHEET]):
            sheet.paste(im, ((j % 2) * (n + GAP), (j // 2) * (n + GAP)))
        name = f"s{s // PER_SHEET:04d}"
        sheet.save(out / "sheets" / f"{name}.png")
        lines.append(f"{name}: " + " ".join(i["id"] for i in items[s : s + PER_SHEET]))
    (out / "ids_by_sheet.txt").write_text("\n".join(lines) + "\n" if lines else "")
    (out / "items.json").write_text(json.dumps(items))
    (out / "skipped.json").write_text(json.dumps(skipped))
    return len(items)


if __name__ == "__main__":
    raw_dir, out_dir, id_prefix = sys.argv[1:4]
    count = build(Path(raw_dir), Path(out_dir), id_prefix)
    print("items", count, "sheets", math.ceil(count / PER_SHEET))
