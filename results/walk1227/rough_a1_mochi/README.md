# walk_rough_a1.onnx

平らな床とでこぼこの床の両方で使える歩行の方策の候補（2026-12-28、1 本目・不整地 1 回目）。

- 元：results/walk-1227 ブランチの `results/walk1227/box1/Mjlab-Velocity-Rough-QddBipedArmsReal_20261228_033732.onnx`。`scripts/attach_policy_io.py` で `policy_io` を足した
- sha256：`a2183add063ffe3d4b2127af2863c3d6d8d70d2f313e7a490f4137b3242868e1`
- 測定：robo の `sim_bridge/tools/walk_directions.py --seconds 15`（`2nd_` は不整地 2 回目、`walk_flat_a_` は平地用）

| 停止した回数 | walk_flat_a | この方策 | 不整地 2 回目 |
|---|---|---|---|
| 平らな床 | 0/40 | 0/40 | 0/40 |
| 2 cm のでこぼこ | 7/20 | 1/40 | 4/40 |
| 平らな床で前へ 30 N を 0.1 秒 | 1/16 | 0/16 | 0/16 |
