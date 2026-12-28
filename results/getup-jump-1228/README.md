# Get-up and jump training, 2026-12-28 (JST)

Code: branch claude/project-thread-irko4r at 11c5adc. Trained through yatai, 4096 envs.
Values in metrics.json come from the training log, not from a separate evaluation.

- jump_run1: Mjlab-Skill-Hop-ArmSwing-QddBipedArmsReal, 2000 iterations, RunPod
- jump_run2: the same task at 9776565 (longer delay, the controller's gravity filter, ramp and entry fade), 2000 iterations, RunPod. Its command delay was later measured 7 ms slower than the robot controller in simulation (robo docs/controller-check.md)
- getup_run1: Mjlab-Getup-Chain-QddBipedArmsReal, 3000 iterations requested, Google Colab T4 (added when it ends)
- getup_run1_partial: checkpoints of the same get-up run while it was still training (iterations 500 to 1000)
