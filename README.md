# Efficient Tomato Leaf Miner Detection on TomatoEbola

The tomato leaf miner (*Tuta absoluta*) can destroy most of a tomato crop if it is not caught early, and it has caused heavy losses to farmers in Nigeria. This project tests whether **small, fast object detection models** can find leaf miner damage accurately enough to run on **low-cost hardware** that smallholder farmers could afford.

**Status:** in progress

## Dataset
[TomatoEbola](https://zenodo.org/records/13324917): 326 images of tomato leaves from three farms in Yobe State, Nigeria (Kasaisa, Dikumari and Kukareta), with bounding boxes labelled *Healthy* and *Infected*.

Original paper (dataset and YOLOv8 baseline): https://pmc.ncbi.nlm.nih.gov/articles/PMC12130032. The authors chose the large YOLOv8l model. This project focuses on the smallest models.

## What this project does
1. Prepares the dataset for training with Ultralytics YOLO
2. Trains a lightweight YOLOv8n model [and other small models]
3. Measures accuracy (mAP), model size and inference speed on a CPU, which stands in for low-cost hardware
4. Tests generalisation by training on two farms and testing on the third

## Results
| Model | mAP@0.5 | Size (MB) | CPU time per image (ms) |
|---|---|---|---|
| YOLOv8n | [ ] | [ ] | [ ] |
| [ ] | [ ] | [ ] | [ ] |

**Cross-farm test:** [results when trained on two farms and tested on the third]

**Findings:** [2–3 sentences on what the results show]

## How to run
Open the notebook in Google Colab:
1. Download the dataset from Zenodo
2. Run the cells in order to prepare the data, train, and evaluate

```bash
pip install ultralytics
```

## Next steps
- Try other lightweight models and model compression
- Test on a phone or a low-cost device such as a Raspberry Pi
- Extend to other pests

## Acknowledgements
Thanks to the authors of the TomatoEbola dataset and paper.

## Author
Gbolahan Edward Awofala
