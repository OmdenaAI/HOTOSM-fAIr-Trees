# Unmapped crown protocol

Goal: find the tree crowns nobody mapped, so the model is not punished for finding them. Each sheet = up to 4
tiles (2x2: top-left, top-right, bottom-left, bottom-right), item id in cyan at each tile's bottom-right; ids per
sheet are listed in ids_by_sheet.txt. A tile is 256x256 px aerial imagery shown 2x. Tick labels on the top/left
edges are TILE pixels (0-256): ticks every 16, labels every 64, faint dotted grid every 16. Magenta circles are
trees that are already mapped (including those just outside the tile whose crown reaches in).

For each tile, draw one box (tile px, 0-256) around every tree crown or canopy patch that has NO magenta circle
on it:
- A continuous canopy with no circle gets one box around the whole patch.
- A crown that already has a magenta circle on it gets no box, even if its neighbours are unmapped.
- Shrubs under 1.5 m, grass, crops and shadows get nothing.
- Edges go on the outermost foliage; read each edge against the grid and write integers.

Output CSV, no header, one line per box: `id,x0,y0,x1,y1`. A tile with nothing to mask gets one line `id,none`.
Every tile of your sheet range appears at least once. Append to the file every few sheets (out/part_*.csv).
