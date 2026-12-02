# Goal

- Raise validation COCO bbox mAP (IoU 0.50:0.95) of the production RF-DETR Large detector for Deka QASO, a battery
  and e-waste sorting line imaged by X-ray (12 classes: Attenuation, Bi-Polar Lead Acid Battery, Drill Battery,
  E-Waste, Empty Battery Casing, Jump Starter, Lead-Acid Battery, Li Battery, Metal Conveyor, Misc Metal, NiCd
  Battery, Steel Encased Lead Acid Battery).
- Each candidate is one fine-tune: 600 steps (16000 -> 16600, validation every 200 steps) resumed from the step-16000
  checkpoint of an earlier copy-paste run, on the frozen production train/val split. The score is the best validation
  mAP at steps 16200-16600.
- Small gains are the point. Replicates of one recipe with different seeds spread about +/-0.003, so a single run
  that beats the best by less than that may be noise; prefer ideas with a mechanism over seed-hunting.

# The program

`OVERRIDES` is a literal Python dict of rfdetr TrainConfig fields, merged over `recipe.json` (the production recipe:
RFDETRLarge, dinov2_windowed_small encoder, resolution 768, batch 4 x grad_accum 4, lr 1e-4, lr_encoder 1.5e-4,
weight_decay 1e-4, EMA 0.993, ia_bce loss, d4 dihedral augmentation, X-ray copy-paste blend available). Anything else
in the file is ignored. Rules:

- Only TrainConfig fields; no paths, checkpoints, datasets, class lists or step counts (`resume_checkpoint`,
  `pretrain_weights`, `num_classes`, `max_steps`, `*_annotation*`, `visia_*` are rejected).
- The optimizer class cannot change on a resume (its state is the checkpoint's).
- `batch_size` above 4 or a side above 1792 px moves the run to an A100-80GB, which costs about twice as much;
  `resolution` must be a multiple of 64 (with `square_resize_div_64`).
- Useful knobs: `copy_paste_*` (enabled, paste_prob, max_paste_objects, scale_min/max, rotation_min/max,
  object_counts per class name, blend_mode), `train_transform_ops` (a list of {"op": <albumentations-style name>,
  "params": {...}}), `cls_loss_coef`, `giou_loss_coef`, `bbox_loss_coef`, `ema_decay`, `ema_tau`, `drop_path`,
  `lr`, `lr_encoder`, `weight_decay`, `lr_vit_layer_decay`, `multi_scale`, `expanded_scales`, `resolution`,
  `grad_accum_steps`, `dihedral_mode`, `seed`.

# What earlier autoresearch found (gemini-4-neon, Atlas, same start and budget)

| Arm | Val mAP | Overrides |
|---|---|---|
| production weights, unchanged | 0.8615-0.8632 | {} (3 seeds) |
| giou4 | 0.8632 | giou_loss_coef 4.0 |
| copypaste_xray | 0.8637 | copy_paste_enabled |
| cp_weak_cls (this seed) | 0.8667, 0.8676, 0.8637, 0.8688 | + copy_paste_object_counts {Li Battery 1.5, Empty Battery Casing 1.0} (4 seeds) |
| res1024 | 0.8645 | + resolution 1024, batch 2 x accum 8 |
| ms_long | 0.8662 | + multi_scale, batch 2 x accum 8 |

Copy-paste aimed at the weak classes is the only change that clearly helped; resolution, multi-scale and loss-weight
changes did not.
