# Pixel-AGI CC0 corpus · dataset card v0.1

**Status:** seed collection. As of this package: five downloaded/locally verified original artworks, 32 selected but *not downloaded here* sprite atlases. Counts change after ingestion; see `data/ingestion_report.json` in any generated corpus.

**Purpose:** evaluate and eventually train small VLM-controlled raster artists on image understanding, coherent silhouettes, palette constraints, local pixel editing and iterative visual feedback.

**Content:** RGBA source frames from pixel-art games, immutable upstream source links, provenance including committed revision and frame coordinates, grouped splits, optional generated repair pairs. Some art contains human/creature representations, weapons or combat fantasy themes.

**Origins / consent / licensing:** Duelyst original CC0 public asset release; Kenney original CC0 game assets. Archive records the artist/game creator and license URL for every item. Do not add mirrors without checking upstream source rights. No private/user art. No non-commercial or restricted model-generated corpora.

**Sampling:** seed is stratified by Duelyst faction/boss to favor artistic variety, not a random sample of all game art. Two frames per animation action, maximum eight frames per character; transparent/empty frames excluded and exact duplicates removed. All target images are original pixels (no resampling or smoothing). Some frames are 100×100 and most pixels transparent; avoid relying on full-canvas accuracy.

**Split policy:** train 80%, validation 10%, test 10% approximately by stable salted hash of character ID; exact ratios vary in the 32-unit seed. More stringent future splits should hold out entire games/artists, because unit-held-out still shares the same game's style and palette.

**Quality limitations:** CC0 only confirms reuse rights, not model quality. Art from a single game is stylistically homogeneous; animated frames are correlated, and metadata are converted from original PLIST by a separate maintainer. No hand-verified captions, brush action sequences, difficulty tiers or human quality ratings yet. Heuristic source-frame checks are not an artistic-quality judgment.

**Leakage:** images for one unit do not cross splits. Similar units and re-skins may still leak style/motifs; manual family grouping and perceptual deduplication are future work. No pixel matrix should be passed to an agent during image-to-code evaluation unless that is deliberately an oracle representation task.

**Recommended metrics:** alpha IoU; exact RGB(A) matching **only on reference foreground**; false positive rate; palette consistency; human preference; visual semantic similarity. Always report executed model tokens and wall-clock cost separately from encoded program bytes.

**Synthetic labels:** generated repair inputs are deliberately damaged source art, with target original. They are not historical drawing trajectories; do not claim the synthetic edit sequence resembles artist workflow.

**Known distribution gap:** game assets are not equivalent to landscapes, full 256×256 scenes, animations with consistent frames, rendered UI, or palette-painting sessions. Expand with more *verified* artist-made CC0 packs and separately annotated real human tool traces.
