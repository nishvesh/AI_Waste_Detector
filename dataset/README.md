# Dataset Directory Layout

Place custom waste dataset files in standard YOLO structure:

```
dataset/
├── train/
│   ├── images/
│   └── labels/
├── val/
│   ├── images/
│   └── labels/
└── data.yaml
```

## Classes Mapping
- 0: plastic
- 1: paper
- 2: cardboard
- 3: metal
- 4: glass
- 5: organic
