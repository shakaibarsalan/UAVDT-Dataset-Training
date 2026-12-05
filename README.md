# UAVDT Vehicle Detection

**Fine-tuning a COCO-pretrained Faster R-CNN to find cars, buses and trucks in drone footage from the UAVDT benchmark.**

![Faster R-CNN predictions on six UAVDT test frames, with ground-truth boxes and per-class confidence labels](docs/images/detections-grid.jpg)

## What it does

[`uavdt-dataset-training.ipynb`](uavdt-dataset-training.ipynb) is a complete PyTorch pipeline in one notebook:

- a custom `Dataset` that reads UAVDT frames and their JSON box annotations
- a torchvision **Faster R-CNN (ResNet-50 + FPN)** with its classifier head swapped for the UAVDT classes
- a training loop with SGD, a step learning-rate schedule and checkpoints every 5 epochs
- a simple evaluation pass, plus three visualizers: predictions only, ground truth vs prediction side by side, and a confidence-threshold grid

The aerial frames are hard: small vehicles, dense traffic, night scenes, haze and steep camera angles. That makes UAVDT a good test of how far a COCO-pretrained detector moves with very little fine-tuning.

## How it works

**Data.** Each image `M0603_img000325.jpg` has an annotation `M0603_img000325.jpg.json`, Supervisely style: `objects[]` with a `classTitle` and a rectangle in `points.exterior`. `UAVDTDataset` keeps only images that have an annotation. It fixes box corner order, drops degenerate boxes and builds the class map from the files it loaded:

```
train classes: __background__, bus, car, truck
test classes:  __background__, bus, car, truck, vehicle
```

Images are normalised with ImageNet mean and std. There's no augmentation yet. A `max_images` argument (default 1,000) caps how many images load, so a full run fits in one Kaggle session.

**Model.** `fasterrcnn_resnet50_fpn(pretrained=True)` keeps the COCO backbone, FPN and region proposal network. The box predictor is replaced by a `FastRCNNPredictor` with 4 outputs.

```python
model = fasterrcnn_resnet50_fpn(pretrained=True)
in_features = model.roi_heads.box_predictor.cls_score.in_features
model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
```

**Training.**
- Optimiser: SGD with learning rate 0.005, momentum 0.9 and weight decay 5e-4.
- Schedule: `StepLR(step_size=3, gamma=0.1)`.
- Batch size: 4, with a custom `collate_fn` so images of different sizes can share a batch.
- The loss is the sum of Faster R-CNN's four losses: classifier, box regression, objectness and RPN box.

## Results

These are from the saved notebook run on a Kaggle Tesla T4:

| | |
|---|---|
| Training data | 1,000 of 24,143 annotated training frames |
| Training | 2 epochs × 250 iterations, about 5 min 15 s per epoch |
| Average loss | **0.7252** after epoch 1 → **0.4812** after epoch 2 |
| Test data | 1,000 of 53,676 test frames |
| Detections (score > 0.5) | **11,114** in total, **11.11 per image** |

From the visualisation cells, average detections per image on small random samples were 15.00 at a 0.3 threshold, 10.17 at 0.5 and 5.62 at 0.8.

![Ground truth (left) vs predictions (right) on four test frames](docs/images/gt-vs-prediction.jpg)

**How to read these numbers.** They come from the notebook, which counts detections. The scored results are just below.

### Accuracy on held-out videos (December 2026)

`train.py` re-ran the model and scored it with COCO mAP. Six of the 30 training videos were held out whole (1,000 frames sampled across them), so no frame from a scoring video was seen in training. Both runs used a Kaggle Tesla T4, seed 0, at commit `d28f7fe`. Every number, epoch by epoch, is in [`results/2026-12-06-kaggle-t4/`](results/2026-12-06-kaggle-t4/).

| Run | Training | mAP@[.5:.95] | mAP@.5 | mAP@.75 | Car AP | Bus AP | Truck AP |
|---|---|---|---|---|---|---|---|
| A: notebook settings | 1,000 frames, 2 epochs | 0.205 | 0.376 | 0.197 | 0.316 | 0.199 | 0.100 |
| **B: longer, with flips** | 4,000 frames, 6 epochs, random horizontal flips | **0.277** | **0.444** | **0.305** | **0.351** | **0.324** | **0.157** |

- Run B lifts mAP@[.5:.95] from 0.205 to 0.277, and bus AP from 0.199 to 0.324.
- Training loss in run B went from 0.5416 after epoch 1 to 0.2607 after epoch 6, at about 25 minutes an epoch. Run A took about 6 minutes an epoch.
- **Official test split, class-agnostic** (any predicted vehicle box can match any labelled vehicle, because that split uses a generic `vehicle` class): mAP@.5 0.343 for run A and 0.336 for run B, mAP@[.5:.95] 0.182 and 0.190, on 1,000 test frames.

Next: train on more of the 24,143 frames and add scale jitter for the smallest vehicles.

## Run it

**On Kaggle (easiest).** Open the notebook, attach the dataset `shakaibkaggle/uavdt-dataset`, switch the accelerator to a GPU and click *Run all*. The notebook expects `/kaggle/input/uavdt-dataset`.

**Locally:**

```bash
git clone https://github.com/shakaibarsalan/UAVDT-Dataset-Training.git
cd UAVDT-Dataset-Training
pip install torch torchvision numpy matplotlib tqdm pillow kagglehub jupyter
python -c "import kagglehub; print(kagglehub.dataset_download('shakaibkaggle/uavdt-dataset'))"
jupyter notebook uavdt-dataset-training.ipynb
```

Set `dataset_path`, in the cell that builds the datasets and loaders, to the folder that download printed. It should contain `train/img`, `train/ann`, `test/img` and `test/ann`. The cell before it only demos `max_images` against the Kaggle path, so skip it or change the path there too.

Settings you'll want to change:
- `max_images` loads more data. Pass `float('inf')` to use every annotated frame.
- `num_epochs` in `main()` trains longer.
- `batch_size` should match your GPU memory.
- `confidence_threshold` in the visualisers filters weak boxes.

`main()` writes the final weights to `/kaggle/working/faster_rcnn_final.pth` and a checkpoint every 5 epochs. Change the path when running outside Kaggle. `load_trained_model()` and `predict_single_image()` reload the weights for inference on new frames.

### Training script with mAP

The notebook is the original run and stays as it was. `train.py` runs the same model on a small package (`uavdt_det/`) and scores it with COCO mAP:

```bash
pip install -r requirements.txt
python train.py --root /path/to/uavdt-dataset                               # the notebook's settings
python train.py --root /path/to/uavdt-dataset --train-images 4000 --epochs 6 --hflip
```

- **Held out by video.** UAVDT frames come from videos, and neighbouring frames are nearly the same picture. `train.py` holds out whole training sequences (20% by default) and scores bus, car and truck AP on them.
- **Test split, class-agnostic.** The test split labels many vehicles with a generic `vehicle` class, so there any predicted vehicle box can match any labelled vehicle box.
- **Images go in as [0, 1] tensors.** torchvision's Faster R-CNN normalises with ImageNet mean and std itself; the notebook normalised a second time.
- **Empty frames get empty targets** instead of a dummy background box.
- **Frames are sampled across every sequence**, so one long video can't fill the training set.

`--hflip` adds random horizontal flips. Tests run on every push (`pytest -q`).

## Tech stack

Python 3.11 · PyTorch · torchvision (Faster R-CNN ResNet-50 FPN) · torchmetrics (COCO mAP) · NumPy · Pillow · Matplotlib · tqdm · Kaggle (Tesla T4) · pytest · GitHub Actions

## License

The code is under the [MIT License](LICENSE). The UAVDT dataset and its images belong to their authors and are used here for research. The dataset isn't included in this repo.

## Author

**Muhammad Shakaib Arsalan**: [shakaib.vercel.app](https://shakaib.vercel.app) · [LinkedIn](https://www.linkedin.com/in/shakaib-arsalan)
