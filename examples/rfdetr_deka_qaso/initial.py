"""RF-DETR Large launch overrides for the Deka QASO battery detector, applied on top of recipe.json.

The evaluator reads OVERRIDES (a literal dict), merges it over the production recipe, and fine-tunes 600 steps from
the step-16000 checkpoint of Neon's copy-paste run. Keys are rfdetr TrainConfig fields.
"""

# EVOLVE-BLOCK-START
OVERRIDES = {
    "seed": 1,
    "copy_paste_enabled": True,
    "copy_paste_object_counts": {"Li Battery": 1.5, "Empty Battery Casing": 1.0},
}
# EVOLVE-BLOCK-END
