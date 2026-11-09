# Ontology v2

`ontology_v2.json` is the label tree for CLAP v9 and the base dataset `aoxo/t2a-base-ds`. It has 53 leaf classes in 8
groups: vocal, mouth, touch, materials, grooming, liquid, mic and ambient. Each leaf rolls up to exactly one ASMR
Board legacy label (`LABELS` in `scripts/fuse_labels.py`: LABELS_V1 + spraying). v8 labels, the site and v8-style
tools therefore stay compatible.

The draft is in `~/text2asmr-shared/ontology_v2.json` and the resolved file is version 2.1. Rebuild it with:

    python scripts/resolve_ontology_v2.py --draft ~/text2asmr-shared/ontology_v2.json \
        --audioset-ontology ontology.json --audioset-classes class_labels_indices.csv \
        --fsd50k-vocab vocabulary.csv --out ontology/ontology_v2.json

The inputs are AudioSet's `ontology.json` (github.com/audioset/ontology), its `class_labels_indices.csv`, and FSD50K's
`vocabulary.csv`.

## Per-leaf fields

- **`audioset`**: a list of `{name, mid, labelled}`. A name maps to a MID only on an exact match with the official
  ontology. `labelled` is false when the MID is in the ontology but is not one of the 527 classes with clips (Snap,
  Velcro, Fizz).
- **`audioset_unresolved`**: draft names that are not in the ontology. They are dropped, not guessed: Click,
  Clothing, Pop, Brushing teeth and Aerosol.
- **`fsd50k`**: the FSD50K labels with the same MIDs.
- **`legacy_label`** and **`nsfw_hint`**: unchanged from the draft. `nsfw_hint` is a hint only, not a content filter.

`exclude_audioset` at the top level lists child and baby voices, children's music and lullabies. A clip that carries
any of these labels never enters the base dataset, even if it also has a mapped class.

## Changes from the draft

- **AudioSet "Clicking" moves from `tongue_clicking` to `clicking`.** Its official description is "a gentle impact
  between small hard objects", not a tongue click. Rolling it up to oral sounds would have taught that label mechanical
  clicks. The `clicking` leaf's own "Click" does not resolve.
- **"Lullaby" stays mapped to `singing_soft` but is also excluded.** Its definition is child-directed, so in practice
  `singing_soft` gets "Singing" only.

## Leaves with no external data

These leaves rely on soundgasm fine-tuning, ASMR Board labels and the speech part:

- `soft_speech`: the voice session's `speech/` part may fill it.
- `kissing`, `lip_smacking`, `tongue_clicking`, `wet_mouth`, `licking_sucking`
- `nail_tapping`
- `fabric` (Clothing does not resolve)
- `popping` (Pop does not resolve)
- `velcro` (in the ontology but not a labelled class)
- `brushing` (Brushing teeth does not resolve)
- `combing`
- `mic_touching`, `mic_brushing`, `mic_scratching`, `mic_cover`
- `other`

## Weak mappings to know about

These resolve exactly but only loosely match the ASMR sense of the leaf:

- **"Rustle" → `paper`**: AudioSet means dry leaves.
- **"Crunch" → `crunching_food`**: any brittle thing being crushed.
- **"Groan" → `moaning`**: pain or disapproval.
- **"Mechanisms" → `clicking`**: a broad parent class that includes clocks and gears.
- **"Squish" → both `squishing` and `lotion`**: these two leaves get identical external targets.
