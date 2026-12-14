# Stateful GRU without horizontal flipping

The camera is mounted toward the left, so a horizontal flip creates a view the robot does not use. This run starts all six models from random weights. Neither v1 nor v2 weights are loaded. The augmentation keeps whole-lap brightness, contrast, and small translation changes, plus independent pixel noise. It does not flip images or swap left/right labels. Class weights use the observed class counts instead of mirror-paired counts.

## Data and evaluation

- Training: 48 intact original speed100 laps and 35 new speed100 laps, 16,216 scored targets.
- Validation: 12 original laps and 8 new laps, 2,282 and 1,327 scored targets respectively. The split is identical to v2.
- Original training laps 120 and 121 were overwritten by new data and are not available. Their new versions belong to the new group.
- Raw new labels 4 and 5 are mapped to LEFT and RIGHT because the recorded wheel commands match 2 and 1.
- Scores are FWD/LEFT mean recall on held-out human commands. They do not measure distance to the wall or closed-loop driving success.

| Model | Best epoch | Combined | Original validation | New validation |
|---|---:|---:|---:|---:|
| RGB seed 0 | 66 | 88.28% | 91.01% | 82.57% |
| RGB seed 1 | 56 | 87.74% | 90.02% | 84.49% |
| RGB seed 2 | 80 | 87.96% | 91.10% | 82.50% |
| RGB+US seed 0 | 74 | 88.80% | 91.13% | 84.63% |
| RGB+US seed 1 | 80 | 88.76% | 91.56% | 83.55% |
| RGB+US seed 2 | 74 | 88.64% | 91.05% | 84.67% |

The highest new-validation scores in each input group are RGB seed 1 and RGB+US seed 2. For comparison on the same validation split, v2 with flipping reached 85.03% new and 90.54% original for its best new-validation RGB model; 84.80% new and 90.70% original for RGB+US. These results do not establish that either augmentation policy follows the wall better in the robot.

Each ONNX export was replayed through ONNX Runtime with the hidden state carried between observations. The exported action agreed with the CPU PyTorch action on all 3,609 scored validation observations. The selected RGB seed 1 and RGB+US seed 2 models also loaded in `drive/drive_policy_new_laps.py` with the recorded 30 Hz, pan 135, tilt 20, forward 100, turn 100/0 settings.
