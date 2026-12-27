# walk_flat_a.onnx

実機に入れる平地の歩行の方策（2026-12-28）。

- 元：results/walk-1227 ブランチの `results/walk1227/flat/Mjlab-Velocity-Flat-QddBipedArmsReal_20261228_004323.onnx`（sha256 acf42430…）
- `scripts/attach_policy_io.py` で、コントローラが読む情報（`policy_io`・`policy_io_sha256`）だけを足した。計算の中身と重みは元と同じ
- sha256：`97a2a95b0a60c577041e37471ab2017d822c2b64cb7d78df3346d10427c3b794`
- 測定：`walk_directions_seed1.txt`・`walk_directions_seed2.txt`（robo の `sim_bridge/tools/walk_directions.py`）
