# Get-up and jump training, 2026-12-28 (JST)

Code: branch claude/project-thread-irko4r at 11c5adc. Trained through yatai, 4096 envs.
Values in metrics.json come from the training log, not from a separate evaluation.

- jump_run1: Mjlab-Skill-Hop-ArmSwing-QddBipedArmsReal, 2000 iterations, RunPod
- jump_run2: the same task at 9776565 (longer delay, the controller's gravity filter, ramp and entry fade), 2000 iterations, RunPod. Its command delay was later measured 7 ms slower than the robot controller in simulation (robo docs/controller-check.md)
- getup_run1: Mjlab-Getup-Chain-QddBipedArmsReal, Google Colab T4, ended early at iteration 1450 of 3000; the ONNX and the video are from model_1250.pt. Its joint targets differed from the robot controller's by up to 0.23 rad (robo docs/controller-check.md), so it was replaced by getup_run2 (code 6ed3850)
- getup_run1_partial: checkpoints of the same get-up run while it was still training (iterations 500 to 1000)
- jump_run3: Mjlab-Skill-Hop-ArmSwing-QddBipedArmsReal at cc3a939, from scratch, RunPod. Stopped after iteration 1500 (at about 1597 of 2000) because the ankle shake came back on the robot controller in simulation: 8/8 jumps at iteration 500, 8/8 at 1000, 7/8 at 1500. Checkpoints 500, 1000 and 1500 with their ONNX; metrics.json holds the last log values. There is no final video, only the snap_*.mp4 taken while it trained
- getup_run3: Mjlab-Getup-Chain-QddBipedArmsReal at c9b903f, Google Colab T4. Stopped at iteration 1539 of 3000 because it got worse on the robot controller in simulation while the current limit was being tightened (80 A, 60 A, 45 A): from lying 8/8 and after a push 8/8 at iteration 1000, 12/16 and 12/16 at 1500. Checkpoints 500, 1000 and 1500 with their ONNX (no policy_io inside); metrics.json holds the last log values. There is no final video, only the snap_*.mp4 taken while it trained. getup_run2 (6ed3850) was stopped at iteration 15: its joint speed reading lacked the motor part of the leg flex
