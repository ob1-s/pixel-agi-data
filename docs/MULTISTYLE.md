# Multi-artist corpus and out-of-studio benchmark (v1)

**Goal:** Prevent Pixel-AGI from becoming a Duelyst sprite restorer. This pipeline collects distinct, copyright-permissioned styles and *source artwork*, not synthetic imitation sprites.

The pinned candidate registry is [`registry/multistyle_cc0_v1.json`](../registry/multistyle_cc0_v1.json): **40 packs / 12 creators**, spanning monochrome (1-bit), 8px/16px/64px sprites, bright platformers, horror, fantasy RPG, towns, UI, VFX, weapons, landscapes and sci-fi backgrounds. This is **candidate coverage, not 40 packs already downloaded**. A pack only contributes images after passing checks against its bundled `License.txt` at the pinned commit. Current automated metadata tags describe *the pack*, not each individual image.

**Upstream rights:** the library `series-ai/jam-ready-assets` is **not uniformly CC0**. It includes proprietary/project-specific RUN License packs, MIT packs, and CC0 packs. The ingestion registry **only contains hand-selected CC0 packs**, and the collector fails closed on any missing/ambiguous license. The project code license (MIT) never substitutes for the artist's asset license. Never ingests `angais-*`, `codepawl-*` pixel-atlas model outputs, or restricted RUN assets. Licensing claims are made at the **pack** level with exact URLs and a stored license hash; file-level creative provenance still deserves manual inspection.

## Pilot workflow

The GitHub Action `Multi-artist CC0 style-holdout pilot` uses a source SHA-pin, Git sparse checkout, and narrow Git LFS includes. It downloads **7 selected packs** without pulling the full upstream mixed-license repository. Each PNG is checked for valid file signatures, size, foreground occupancy and maximum colors; previews and source/project files are excluded. Selected human-made pixels are copied or deliberately tiled at exact integer pixel sizes, never blurred or upscaled.

```bash
python -m pip install -e .
bash scripts_sparse_fetch_multistyle.sh /tmp/multisource \
  0x72-dungeon-tileset-ii ansimuz-gothicvania-cemetery \
  pixel-adventure foozle-spire-tileset grafxkid-rocky-roads \
  shade-puny-world favabeans-1-bit-graveyard
pixelagi-data ingest-multistyle --source-root /tmp/multisource \
  --pack-ids 0x72-dungeon-tileset-ii,ansimuz-gothicvania-cemetery,pixel-adventure,foozle-spire-tileset,grafxkid-rocky-roads,shade-puny-world,favabeans-1-bit-graveyard
pixelagi-data audit-multistyle
```

## Strict artist-level holdouts

Artist labels are inherited from the permissioned pack manifests. In this *new* cross-studio benchmark, **GrafxKid is validation** and **Ansimuz + Pixel Frog are test-only**. All other selected independent artists go to train. This is much harder than frame-level or character-level held-out data, and helps answer whether pixel patch repair actually generalizes artistically. Art from a held-out author never appears in train even if it is the same object/category. Overlap by artist or exact duplicate RGBA pixels is a hard audit error. Potential perceptual duplicates are emitted for manual review, not automatically removed (legitimate variants can look identical under thumbnail hashes).

**Do not mix the older Duelyst character-split test into a claim of artist-held-out performance**; Duelyst uses a different protocol. Any future shared-source split must be frozen and versioned before training, or the comparisons will be contaminated.

## 5 benchmark families we should actually measure

| Family | Input | Output | Evaluator |
|---|---|---|---|
| 1. Local restoration | Damaged pixels, rest intact | Short palette `tile` | Foreground exact, alpha IoU, invalid-rate, action tokens |
| 2. Guided assembly | Reference + partial persistent canvas | Next region / tiny program | Fidelity after fixed output tokens, final silhouette |
| 3. Coarse-to-fine | Coarse canvas and crop observations | Hierarchical region patches | Error-vs-tokens area-under-curve |
| 4. Style transfer | Source sprite + artistic brief/reference | New variant | Blinded human quality + structure conservation |
| 5. Scene and animation | Frames / landscape context | Extension or new frame | Temporal coherence, seams, human preference |

Only family **1** has fully working task generation and strict scoring today; the others are *planned*, not performed experiments. Exact-match on one target does not prove creative quality, and meaningful creative evaluation needs human preference/judges and inter-rater agreement.

## Scale without fooling ourselves

- Maintain independent counters: **original artists**, **original packs**, **unique RGBA images**, **semantic domains**, **animation groups**, and **synthetic SFT task variants**.
- Cap tasks per image and per artist; balance styles and moods rather than sampling popular creators endlessly.
- Hold out artist, pack, and theme to test out-of-distribution generalization. Also run in-domain controls.
- Freeze a reproducible multi-style v1 benchmark **before** fitting Qwen and never tune on the test output.
- Target supervised learning curves at 10K → 100K → 1M tasks. Expand toward 10M only if source diversity and held-out metrics scale.

No paid model quota is needed to download, validate, hash or generate deterministic task labels. A genuine SFT baseline still requires a GPU/model inference and training run.
