# Summary of results

## AI detection (in-distribution)

| Method | CIFAKE Acc | CIFAKE F1 | CIFAKE AUC | GenImage SD1.4 Acc | F1 | AUC |
|---|---|---|---|---|---|---|
| SVM (hand-crafted) | 93.42 | 93.41 | 0.9823 | 90.80 | 90.77 | 0.9645 |
| XGBoost (hand-crafted) | 94.42 | 94.43 | 0.9880 | 89.75 | 89.82 | 0.9607 |
| Simple CNN | 97.34 | 97.35 | 0.9968 | 87.35 | 87.44 | 0.9459 |
| ResNet-18 | 98.55 | 98.55 | 0.9990 | 96.75 | 96.75 | 0.9949 |
| EfficientNet-B0 | 98.37 | 98.37 | 0.9987 | 97.65 | 97.67 | 0.9966 |
| CLIP probe | 94.61 | 94.60 | 0.9882 | 92.35 | 92.37 | 0.9780 |

## Cross-generator accuracy / AUC (trained on SD v1.4)

| Method | SD v1.4 | SD v1.5 | Midjourney | Wukong | ADM | GLIDE | VQDM | BigGAN | Mean acc (all 8) | Mean AUC (all 8) |
|---|---|---|---|---|---|---|---|---|---|---|
| SVM (hand-crafted) | 90.8/0.964 | 91.9/0.970 | 59.4/0.654 | 88.6/0.955 | 47.5/0.504 | 48.1/0.480 | 48.2/0.481 | 48.0/0.607 | 65.33 | 0.7020 |
| SVM (hand-crafted) (real/fake acc) | 91/90 | 92/92 | 90/28 | 91/87 | 90/5 | 93/4 | 91/5 | 92/4 | | |
| XGBoost (hand-crafted) | 89.8/0.961 | 90.7/0.966 | 58.0/0.577 | 86.9/0.951 | 47.7/0.404 | 46.2/0.237 | 46.9/0.383 | 45.5/0.208 | 63.96 | 0.5858 |
| XGBoost (hand-crafted) (real/fake acc) | 89/90 | 91/90 | 89/27 | 89/85 | 89/6 | 91/1 | 90/4 | 91/0 | | |
| Simple CNN | 87.4/0.946 | 87.3/0.947 | 53.7/0.495 | 87.1/0.941 | 47.1/0.490 | 54.9/0.502 | 51.4/0.510 | 52.2/0.532 | 65.14 | 0.6704 |
| Simple CNN (real/fake acc) | 87/88 | 86/88 | 87/20 | 85/89 | 88/7 | 88/22 | 86/17 | 89/16 | | |
| ResNet-18 | 96.8/0.995 | 96.0/0.993 | 62.0/0.768 | 94.5/0.990 | 49.6/0.503 | 50.9/0.599 | 50.3/0.595 | 49.4/0.584 | 68.69 | 0.7533 |
| ResNet-18 (real/fake acc) | 97/97 | 96/96 | 97/27 | 97/92 | 98/2 | 97/5 | 97/4 | 97/2 | | |
| EfficientNet-B0 | 97.7/0.997 | 98.1/0.997 | 67.7/0.837 | 94.8/0.990 | 49.8/0.505 | 52.5/0.628 | 49.3/0.481 | 48.6/0.417 | 69.80 | 0.7315 |
| EfficientNet-B0 (real/fake acc) | 97/98 | 98/99 | 97/39 | 95/94 | 97/3 | 97/8 | 98/1 | 97/0 | | |
| CLIP probe | 92.3/0.978 | 92.5/0.982 | 82.8/0.917 | 85.3/0.940 | 53.0/0.594 | 66.2/0.795 | 49.5/0.562 | 50.0/0.598 | 71.46 | 0.7957 |
| CLIP probe (real/fake acc) | 92/93 | 91/94 | 91/74 | 91/79 | 91/15 | 90/42 | 91/8 | 93/7 | | |

## Mean over the seven unseen generators

| Method | Acc | AUC |
|---|---|---|
| SVM (hand-crafted) | 61.7 | 0.664 |
| XGBoost (hand-crafted) | 60.3 | 0.532 |
| Simple CNN | 62.0 | 0.631 |
| ResNet-18 | 64.7 | 0.719 |
| EfficientNet-B0 | 65.8 | 0.694 |
| CLIP probe | 68.5 | 0.770 |
| CLIP probe, ViT-B/16 (ablation) | 70.8 | 0.811 |
| ResNet-18, random init (ablation) | 60.5 | 0.602 |

## Instagram-filter classification (IFFI test, 17 classes)

| Method | Acc | Macro-F1 | Top-3 |
|---|---|---|---|
| SVM (hand-crafted) | 79.0 | 79.0 | - |
| XGBoost (hand-crafted) | 81.5 | 81.4 | 96.1 |
| Simple CNN | 88.6 | 88.2 | 98.3 |
| EfficientNet-B0 | 93.5 | 93.3 | 99.2 |
| ResNet-18 | 94.2 | 94.2 | 99.3 |
| CLIP probe | 63.2 | 62.1 | 85.0 |

## Edit-strength estimation (MAE and R2 on all test images, Pearson r on edited images only)

| Parameter | Mean predictor | CLIP + ridge | ResNet-18 (ImageNet init) | ResNet-18 (random init) |
|---|---|---|---|---|
| brightness | 0.221 | 0.237 | 0.237 | 0.205 |
| contrast | 0.214 | 0.227 | 0.229 | 0.206 |
| saturation | 0.230 | 0.244 | 0.266 | 0.261 |
| warmth | 0.219 | 0.239 | 0.238 | 0.207 |
| sharpen | 0.188 | 0.090 | 0.078 | 0.066 |
| blur | 0.183 | 0.069 | 0.079 | 0.065 |
| mean MAE | 0.209 | 0.185 | 0.188 | 0.169 |
| mean R2 | 0.00 | 0.39 | 0.47 | 0.51 |
| mean r (edited) | - | 0.68 | 0.76 | 0.75 |

## Robustness: accuracy on SD v1.4 test images after post-processing

| Perturbation | resnet18 | effnet_b0 | clip | xgb |
|---|---|---|---|---|
| clean | 96.8 | 97.7 | 92.3 | 89.8 |
| jpeg_q90 | 95.0 | 95.2 | 79.7 | 86.3 |
| jpeg_q75 | 92.2 | 91.5 | 81.8 | 86.4 |
| jpeg_q50 | 82.1 | 79.9 | 69.6 | 81.8 |
| resize_0.5 | 77.2 | 82.5 | 83.1 | 52.4 |
| blur_s1 | 79.0 | 86.9 | 84.9 | 53.0 |
| sharpen | 93.3 | 94.5 | 78.6 | 78.2 |
| brightness+ | 92.5 | 95.8 | 90.0 | 66.3 |
| contrast+ | 94.8 | 96.5 | 88.6 | 82.4 |
| saturation+ | 96.5 | 97.7 | 88.1 | 87.8 |
| warm | 96.3 | 97.2 | 88.6 | 86.8 |

## Cross-task tests

- Real IFFI photos flagged as AI: unfiltered 78.9% (CLIP probe), 13.3% (ResNet-18); filtered 68.6% / 15.0%
- Unfiltered ImageNet photos flagged as AI: 7.9% (CLIP), 3.3% (ResNet-18)
- Unfiltered ImageNet photos classified as 'Original' by the filter model: 51.1%
- Mean |predicted edit| on unedited ImageNet photos: 0.105