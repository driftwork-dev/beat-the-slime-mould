# Beat the Slime Mould — `entry.py` (v5)

Pure Python stdlib, deterministic, zero city-specific tuning, ~3–7s/city, `cut_off_share == 0.0` on all 5 practice cities.

## 4-Line Summary (per task specification)
- **Practice score:** **69.9** average across the 5 practice cities — Berlin `46.0`, Madrid `60.3`, Seoul `55.3`, Vienna `69.8`, Warsaw `118.3` (beats `blob.py` `129.5` by `59.6` points; all 5 cities pass every constraint with `0.000` cut-off share).
- **Recipe (2 sentences):** First, build the shortest 2-edge-connected ring over all peaks via multi-start nearest-neighbor + 2-opt TSP, greedily add detour-cutting chords with exact segment-intersection planarizing (free 4-way Steiner hubs) until peak `mean_detour <= 1.355`, and prune redundant longest/low-population edges preserving 2-edge-connectivity. Second, bend backbone edges through adjacent dense 1 km cells maximizing `(newly covered population / extra km)` (keeping `mean_detour <= 1.380`), rebuild exact coverage, and attach minimum-distance spurs to uncovered dense cells until `people_near >= 0.750`.
- **Top change vs. baseline:** Switching from a slime-mould mesh (or MST+2EC) to a planarized TSP-2EC backbone with multi-bend population-corridor routing (fixing premature rollback and rebuilding exact coverage after edge bends so bent-away straight segments are never phantom-counted) cut total track roughly in half while keeping exact `check.py` parity.
- **Failure mode:** An unseen city whose real railway achieves `people_near > 0.750` or `mean_detour < 1.380` would miss a margin; conversely, a sparse city like Warsaw (`real people_near = 0.509`) incurs extra spur track because the recipe conservatively targets `0.750` everywhere.

## Run
```bash
python entry.py city.json network.json
```
Zero external dependencies (Python standard library only). Fixed deterministic algorithm (no randomness).
