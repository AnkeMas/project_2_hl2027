# HL2027 – Project 2: Segmentation and analysis of pelvic bone in CT images 

Course HL2027, project 2 

The project segments the **left femur** (label 2) and the **left hip bone** (label 4) in pelvic CT images, registers the images to each other, uses atlas-based segmentation, evaluates the results against expert segmentations, and detects the sagittal slices through the obturator foramen.

| Task | Notebook |
|---|---|
| 1. Atlas creation | `task1.ipynb` (also contains part of task 4: Dice and Hausdorff distance of the task 1 results on the common images) |
| 2. Registration | `task2.ipynb` (functions also in `registration.py`) |
| 3. Atlas-based segmentation | `task3.ipynb` |
| 4. Accuracy assessment | `task4.ipynb` |
| 5. Image classification | `task5.ipynb` |

## Requirements
- **Python 3.12** (developed and tested with Python 3.12.10)
- Packages in `requirements.txt`
- [ITK-SNAP](http://www.itksnap.org) (only to view the images and to correct the segmentations by hand; not needed to run the notebooks)

## Installation
```bash
python -m venv venv312
# Windows
venv312\Scripts\activate
# macOS / Linux
source venv312/bin/activate

pip install -r requirements.txt
```
In VS Code: open a notebook and choose the `venv312` interpreter as the kernel.

## Data
The CT images are **patient data** and are **not part of this repository**. Place them in the following folders:
```
data/
├── COMMON_images_masks/
│   ├── common_40_image.nii.gz   common_40_mask.nii.gz
│   ├── common_41_image.nii.gz   common_41_mask.nii.gz
│   └── common_42_image.nii.gz   common_42_mask.nii.gz
└── GROUP_images/
    ├── g1_54_image.nii.gz
    ├── g1_55_image.nii.gz
    └── g1_56_image.nii.gz
```

The expert masks in `COMMON_images_masks/` are used **only to evaluate** the results (Dice, Hausdorff), never inside a segmentation or registration method.

## Project structure
```
project_2/
├── data/                  CT images and expert masks (not included, see above)
├── atlases/               manually corrected group segmentations (g1_XX_seg.nii.gz), used as atlases in task 3
├── results/
│   └── task1/             automatic segmentations of task 1 and task1_results.csv
├── task1.ipynb ... task5.ipynb
├── registration.py        registration functions of task 2, imported in task 3
├── requirements.txt
└── README.md
```
The segmentations in `atlases/` are derived from patient images, so they are shared only within the group, like the data.

## How to run
Run the notebooks in this order, each with *Run All*:

1. **`task1.ipynb`** writes the automatic segmentations to `results/task1/`. The group segmentations are then corrected by hand in ITK-SNAP and saved to `atlases/` (see section D of the notebook). The notebook never overwrites `atlases/`.
2. **`task2.ipynb`** tests the registration functions on `g1_54` → `common_40` (about 2–3 minutes).
3. **`task3.ipynb`** needs `registration.py` and the corrected atlases in `atlases/`.
4. **`task4.ipynb`** needs the results of tasks 1 and 3.
5. **`task5.ipynb`** is independent of tasks 1–4 (training on the group images, testing on the common images).

## Conventions
- Labels: **2 = left femur**, **4 = left hip bone** (as in the expert masks).
- Images are in LPS orientation. NumPy arrays are indexed `[z, y, x]`; high x = patient **left**; z = 0 is the lowest (inferior) slice.
- Voxel coordinates copied from ITK-SNAP count from 1; the code converts them to 0-based indices.
