import time
from pathlib import Path
import numpy as np
import SimpleITK as sitk
import matplotlib.pyplot as plt

COMMON_DIR = Path("data/COMMON_images_masks")
GROUP_DIR = Path("data/GROUP_images")
TASK1_DIR = Path("results/task1")
ATLAS_DIR = Path("atlases")
LEFT_FEMUR, LEFT_HIP = 2, 4

# ---- parameters ----------------------------------------------------------------
BONE_HU = 180            # bone threshold for the registration masks (as in Task 1)
MASK_DILATE_MM = 3       # dilate the bone mask so the bone edges are inside it
# linear (affine) registration
LIN_SHRINK = [8, 4, 2]   # multi-resolution levels (down-sampling factors)
LIN_SIGMA_MM = [3, 2, 1] # smoothing per level (mm)
LIN_ITERATIONS = 300
LIN_SAMPLING = 0.05      # fraction of mask voxels used to evaluate the metric
# non-linear (Demons) registration
NL_FACTOR = 2            # Demons runs on images down-sampled by this factor
NL_SHRINK = [4, 2, 1]    # extra multi-resolution levels on top of NL_FACTOR
NL_SIGMA = [3, 2, 1]
NL_ITERATIONS = 50
DEMONS_THRESHOLD = 10.0  # intensity difference regarded as "equal" (HU)
NL_SMOOTH_TOTAL = 1.0    # Gaussian smoothing of the total displacement field (elastic regularisation)


def image_path(case):
    """
        Return the path of the CT image of `case` (e.g. "common_40" or "g1_54").
        Common images are looked up in COMMON_DIR, group images in GROUP_DIR;
        the file may end in .nii or .nii.gz.
    """
    folder = COMMON_DIR if case.startswith("common") else GROUP_DIR
    return next(folder.glob(f"{case}_image.nii*"))

def read_ct(case):
    """
    Read the CT image of `case` as a SimpleITK image with float32 voxels
    (Hounsfield units).
    """
    return sitk.ReadImage(str(image_path(case)), sitk.sitkFloat32)


def bone_mask(img, thr=BONE_HU, dilate_mm=MASK_DILATE_MM):
    """Bone (smoothed HU > thr) inside the body (largest connected component above -400 HU,
    a safety net against the CT table), dilated by `dilate_mm` so the bone edges are inside the mask."""
    body = sitk.RelabelComponent(sitk.ConnectedComponent(sitk.BinaryThreshold(img, -400, 1e6)),
                                 sortByObjectSize=True) == 1
    bone = sitk.BinaryThreshold(sitk.SmoothingRecursiveGaussian(img, 1.0), thr, 1e6) * body
    radius = [int(round(dilate_mm / s)) for s in img.GetSpacing()]
    return sitk.BinaryDilate(bone, radius)


def downsample(img, factor, is_label=False):
    """Down-sample by an integer factor (smoothing first for images, nearest neighbour for masks)."""
    size = [s // factor for s in img.GetSize()]
    spacing = [s * factor for s in img.GetSpacing()]
    origin = img.TransformContinuousIndexToPhysicalPoint([(factor - 1) / 2] * 3)
    if is_label:
        return sitk.Resample(img, size, sitk.Transform(), sitk.sitkNearestNeighbor, origin, spacing,
                             img.GetDirection(), 0, img.GetPixelID())
    smooth = sitk.SmoothingRecursiveGaussian(img, 0.5 * factor * min(img.GetSpacing()))
    return sitk.Resample(smooth, size, sitk.Transform(), sitk.sitkLinear, origin, spacing,
                         img.GetDirection(), -1024, img.GetPixelID())


def dice(ref_seg, seg, label):
    """Dice coefficient of one label"""
    f = sitk.LabelOverlapMeasuresImageFilter()
    f.Execute(sitk.Cast(ref_seg == label, sitk.sitkUInt8), sitk.Cast(seg == label, sitk.sitkUInt8))
    return f.GetDiceCoefficient()


def show_overlay(im_ref, im_mov_on_ref, z, y, title):
    """Reference in magenta, moving (already on the reference grid) in green: aligned bone looks white."""
    R = sitk.GetArrayViewFromImage(im_ref)            # views: no copy of the whole volume
    M = sitk.GetArrayViewFromImage(im_mov_on_ref)
    norm = lambda a: np.clip((a + 200) / 1400, 0, 1)   # applied to one slice only (saves memory)
    sp = im_ref.GetSpacing()
    fig, ax = plt.subplots(1, 2, figsize=(16, 7))
    ax[0].imshow(np.dstack([norm(R[z]), norm(M[z]), norm(R[z])]))
    ax[0].set_title(f"{title} - axial z={z}")
    ax[1].imshow(np.dstack([norm(R[:, y]), norm(M[:, y]), norm(R[:, y])])[::-1], aspect=sp[2] / sp[0])
    ax[1].set_title(f"{title} - coronal y={y}")
    for a in ax:
        a.axis("off")
    plt.tight_layout(); plt.show()

def est_lin_transf(im_ref, im_mov):
    """
    Estimate a linear (affine) transform that aligns `im_mov` to `im_ref`.
    - bone masks of BOTH images restrict the metric to bone
    - initial alignment: centres of mass of the two bone masks (MOMENTS)
    - mutual information, regular-step gradient descent, multi-resolution
    Returns {"transform": affine transform (reference -> moving), "ref": im_ref}.
    """
    mask_ref, mask_mov = bone_mask(im_ref), bone_mask(im_mov)
    init = sitk.CenteredTransformInitializer(
        sitk.Cast(mask_ref, sitk.sitkFloat32), sitk.Cast(mask_mov, sitk.sitkFloat32),
        sitk.AffineTransform(3), sitk.CenteredTransformInitializerFilter.MOMENTS)

    reg = sitk.ImageRegistrationMethod()
    reg.SetMetricAsMattesMutualInformation(numberOfHistogramBins=50)
    reg.SetMetricSamplingStrategy(reg.RANDOM)
    reg.SetMetricSamplingPercentage(LIN_SAMPLING, seed=1)       # fixed seed 
    reg.SetMetricFixedMask(mask_ref)
    reg.SetMetricMovingMask(mask_mov)
    reg.SetInterpolator(sitk.sitkLinear)
    reg.SetOptimizerAsRegularStepGradientDescent(learningRate=2.0, minStep=1e-3,
                                                 numberOfIterations=LIN_ITERATIONS,
                                                 relaxationFactor=0.6, gradientMagnitudeTolerance=1e-8)
    reg.SetOptimizerScalesFromPhysicalShift()
    reg.SetShrinkFactorsPerLevel(LIN_SHRINK)
    reg.SetSmoothingSigmasPerLevel(LIN_SIGMA_MM)
    reg.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()
    reg.SetInitialTransform(init, inPlace=False)
    transform = reg.Execute(im_ref, im_mov)
    return {"transform": transform, "ref": im_ref}


def apply_lin_transf(im_mov, lin_xfm, is_label=False):
    """
    Apply the linear transform `lin_xfm` to `im_mov`; returns the image on the reference grid.
    is_label=True: nearest-neighbour interpolation (segmentations keep their label values).
    """
    interp = sitk.sitkNearestNeighbor if is_label else sitk.sitkLinear
    default = 0 if is_label else -1024
    return sitk.Resample(im_mov, lin_xfm["ref"], lin_xfm["transform"], interp, default, im_mov.GetPixelID())


def est_nl_transf(im_ref, im_mov):
    """
    Estimate a non-linear transform that aligns `im_mov` to `im_ref` with Demons.
    `im_mov` must already be linearly aligned to `im_ref` (output of apply_lin_transf).
    - computed on images down-sampled by NL_FACTOR, intensities clipped to [-200, 1200] HU
    - metric only inside the bone mask of the reference image (fixed-image mask)
    - dense displacement field, Gaussian smoothing of the total field (elastic regularisation)
    Returns {"transform": displacement-field transform, "ref": im_ref}.
    """
    ref_s = sitk.Clamp(downsample(im_ref, NL_FACTOR), lowerBound=-200, upperBound=1200)
    mov_s = sitk.Clamp(downsample(im_mov, NL_FACTOR), lowerBound=-200, upperBound=1200)
    mask_s = downsample(bone_mask(im_ref), NL_FACTOR, is_label=True)

    # initial transform: identity displacement field on the (down-sampled) reference grid
    to_field = sitk.TransformToDisplacementFieldFilter()
    to_field.SetReferenceImage(ref_s)
    field_tx = sitk.DisplacementFieldTransform(to_field.Execute(sitk.Transform()))
    field_tx.SetSmoothingGaussianOnUpdate(varianceForUpdateField=0.0, varianceForTotalField=NL_SMOOTH_TOTAL)

    reg = sitk.ImageRegistrationMethod()
    reg.SetInitialTransform(field_tx)
    reg.SetMetricAsDemons(DEMONS_THRESHOLD)
    reg.SetMetricFixedMask(mask_s)
    reg.SetInterpolator(sitk.sitkLinear)
    reg.SetShrinkFactorsPerLevel(NL_SHRINK)
    reg.SetSmoothingSigmasPerLevel(NL_SIGMA)
    reg.SetOptimizerAsGradientDescent(learningRate=2.0, numberOfIterations=NL_ITERATIONS,
                                      convergenceMinimumValue=1e-9, convergenceWindowSize=10)
    reg.SetOptimizerScalesFromPhysicalShift()
    transform = reg.Execute(ref_s, mov_s)
    return {"transform": transform, "ref": im_ref}


def apply_nl_transf(im_mov, nl_xfm, is_label=False):
    """
    Apply the non-linear transform `nl_xfm` to `im_mov` (already linearly aligned);
    returns the image on the reference grid. is_label=True: nearest neighbour.
    """
    interp = sitk.sitkNearestNeighbor if is_label else sitk.sitkLinear
    default = 0 if is_label else -1024
    return sitk.Resample(im_mov, nl_xfm["ref"], nl_xfm["transform"], interp, default, im_mov.GetPixelID())