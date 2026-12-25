# Model card: Point Transformer V3 fine-tuned on Paris-Lille-3D

| | |
|---|---|
| Task | One class per point of a street lidar survey |
| Classes | ground, building, pole/sign/traffic light, bollard, bin, barrier, pedestrian, car, vegetation |
| Architecture | Point Transformer V3 encoder with a classification head |
| Starting weights | Utonia (Pointcept), pretrained, CC BY-NC 4.0 |
| Training | AdamW, OneCycle, cross-entropy plus Lovász loss, 8,000 steps, batches of 4 areas, seed 0 |
| Hardware | One L40S, about 70 minutes and 24 GB of memory per split |
| Weights | Not published (see Licence) |

## Data

[Paris-Lille-3D](https://npm3d.fr/paris-lille-3d) (Roynard, Deschaud and Goulette, IJRR 2018), benchmark version. The model learns on three of the four labelled streets and is scored on the fourth, whole, at full resolution. Unclassified points are left out of the score, as in the benchmark. Utonia's published list of pretraining data does not include Paris-Lille-3D.

## Results

| Test street | Model | mIoU | Overall accuracy | Seeds |
|---|---|---:|---:|---:|
| Lille2 | Point Transformer V3 + Utonia | 91.0% | 99.1% | 1 |
| Lille2 | PointNet++, retrained | 72.5% | 97.6% | 1 |
| Paris | Point Transformer V3 + Utonia | 91.2% | 99.0% | 1 |
| Paris | PointNet++, retrained | 58.1% | 94.9% | 1 |

Read the mIoU first: ground and buildings make up 90.6% of the scored points in Lille2 and 72.5% in Paris, which flatters overall accuracy. Raw figures are in [`reports/2026/`](reports/2026), and scores per class in the [README](README.md) and the [demo](https://segmentation-semantique.vercel.app/en/).

## Limits

- One training run per split. The spread between seeds has not been measured.
- The gap with PointNet++ mixes three things: the architecture, the pretrained weights and the size of the areas. The share of each is unknown.
- The weakest class is the bin on Paris (54.9% IoU), often taken for a barrier or a car. On Lille2, barriers reach 76.6% and vegetation 83.4%.
- Tested on French streets from one benchmark only. Other cities, sensors or weather have not been scored.
- These scores cannot be compared with the official ranking, which uses streets of Ajaccio and Dijon whose labels are not public.

## Intended use

Research and teaching on 3D segmentation. It has not been evaluated for navigation, safety or the identification of people, and should not be used for them.

## Licence

The code is under the MIT licence. The fine-tuned weights derive from Utonia (CC BY-NC 4.0), so they are for non-commercial use only and are not distributed here. The point clouds are under CC BY-NC-ND 3.0: neither the clouds nor modified versions are included. Details in [THIRD_PARTY.md](THIRD_PARTY.md).
