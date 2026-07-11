# DICOM series are read through wsidicom (correct YBR_ICT color); non-DICOM
# formats transparently fall back to OpenSlide inside open_slide(). See
# wsidicom_slide.py for why (OpenSlide 4.0.1 mis-decodes YBR_ICT JPEG 2000).
from wsidicom_slide import open_slide
import cv2
import os
import sys
import traceback
import numpy as np
import torch
import argparse
from PIL import Image
import segmentation_models_pytorch as smp
from wsi_tis_detect_helper_fx import get_preprocessing, make_class_map


# DEVICE
# Auto-select the available accelerator instead of assuming CUDA, so the script
# also runs on Apple Silicon (MPS) and on CPU-only machines.
DEVICE = ('cuda' if torch.cuda.is_available()
          else 'mps' if torch.backends.mps.is_available()
          else 'cpu')
'''
'cuda' - NVIDIA GPU card
'mps'    - APPLE Silicon
'cpu'    - no accelerator
'''

# MODEL TISSUE DETECTION:
MODEL_TD_DIR = './models/td/'
MODEL_TD_NAME = 'Tissue_Detection_MPP10.pth'
MPP_MODEL_TD = 10
M_P_S_MODEL_TD = 512
ENCODER_MODEL_TD = 'timm-efficientnet-b0'
ENCODER_MODEL_TD_WEIGHTS = 'imagenet'

# OVERLAY PARAMETERS (TRANSPARENCY)
OVER_IMAGE = 0.7    # % original image
OVER_MASK = 0.3     # % segmentation mask

# COLORS for MASK
colors = [[50, 50, 250],    # BLUE: TISSUE
          [128, 128, 128]]  # GRAY: BACKGROUND

parser = argparse.ArgumentParser()
parser.add_argument('--slide_folder', dest='slide_folder', help='path to WSIs', type=str)
parser.add_argument('--output_dir', dest='output_dir', help='path to output folder', type=str)
args = parser.parse_args()

SLIDE_DIR = args.slide_folder
OUTPUT_DIR = args.output_dir

# Create output dirs
tis_det_dir_mask = os.path.join(OUTPUT_DIR, 'tis_det_mask/')
tis_det_dir_over = os.path.join(OUTPUT_DIR, 'tis_det_overlay/')
tis_det_dir_thumb = os.path.join(OUTPUT_DIR, 'tis_det_thumbnail/')
tis_det_dir_mask_col = os.path.join(OUTPUT_DIR, 'tis_det_mask_col/')

try:
    os.makedirs(tis_det_dir_mask)
    os.makedirs(tis_det_dir_over)
    os.makedirs(tis_det_dir_thumb)
    os.makedirs(tis_det_dir_mask_col)
except:
    print('The folders are already there ..')

# Get slide names.
# A slide is either a conventional single-file WSI (.svs/.tiff/...) or a directory
# holding a DICOM series (one or more .dcm files), as produced e.g. by the NCI
# Imaging Data Commons. The reader opens such a series from any one .dcm file.
def _iter_slides(slide_dir):
    for name in sorted(os.listdir(slide_dir)):
        path = os.path.join(slide_dir, name)
        if os.path.isfile(path) or (
                os.path.isdir(path) and
                any(f.lower().endswith('.dcm') for f in os.listdir(path))):
            yield name

slide_names = list(_iter_slides(SLIDE_DIR))

preprocessing_fn = smp.encoders.get_preprocessing_fn(ENCODER_MODEL_TD, ENCODER_MODEL_TD_WEIGHTS)

model = smp.UnetPlusPlus(
    encoder_name=ENCODER_MODEL_TD,
    encoder_weights=ENCODER_MODEL_TD_WEIGHTS,
    classes=2,
    activation=None,
)

model.load_state_dict(torch.load(os.path.join(MODEL_TD_DIR, MODEL_TD_NAME), map_location='cpu'))
model.to(DEVICE)
model.eval()

# Start analysis loop
failures = []
print(f"Found {len(slide_names)} slide(s) for tissue detection.")
for slide_name in slide_names:
    print("")
    print("Working with: ", slide_name)
    try:
        path_slide = os.path.join(SLIDE_DIR, slide_name)
        # For a DICOM series directory, hand the reader one of the .dcm files; it
        # reconstructs the full pyramid from the remaining files in that directory.
        if os.path.isdir(path_slide):
            dcm_files = sorted(f for f in os.listdir(path_slide) if f.lower().endswith('.dcm'))
            path_slide = os.path.join(path_slide, dcm_files[0])
        slide = open_slide(path_slide)

        w_l0, h_l0 = slide.level_dimensions[0]
        mpp = round(float(slide.properties["openslide.mpp-x"]), 4)
        reduction_factor = MPP_MODEL_TD / mpp

        image_or = slide.get_thumbnail((w_l0 // reduction_factor, h_l0 // reduction_factor))
        image_or.save(tis_det_dir_thumb + slide_name + ".jpg", quality = 80)

        '''
        As tissue detector was trained on jpeg compressed images - we have to reproduce this step.
        Otherwise it functions suboptimal.
        '''

        image = np.array(image_or)
        encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), 80]
        result, image = cv2.imencode('.jpg', image, encode_param)
        image = cv2.imdecode(image, 1)
        image = Image.fromarray(image)

        width, height = image.size

        wi_n = width // M_P_S_MODEL_TD
        he_n = height // M_P_S_MODEL_TD

        overhang_wi = width - wi_n * M_P_S_MODEL_TD
        overhang_he = height - he_n * M_P_S_MODEL_TD

        print('Overhang (< 1 patch) for width and height: ', overhang_wi, ',', overhang_he)

        p_s = M_P_S_MODEL_TD

        for h in range(he_n + 1):
            for w in range(wi_n + 1):
                if w != wi_n and h != he_n:
                    image_work = image.crop((w * p_s, h * p_s, (w + 1) * p_s, (h + 1) * p_s))
                elif w == wi_n and h != he_n:
                    image_work = image.crop((width - p_s, h * p_s, width, (h + 1) * p_s))
                elif w != wi_n and h == he_n:
                    image_work = image.crop((w * p_s, height - p_s, (w + 1) * p_s, height))
                else:
                    image_work = image.crop((width - p_s, height - p_s, width, height))

                image_pre = get_preprocessing(image_work, preprocessing_fn)
                x_tensor = torch.from_numpy(image_pre).to(DEVICE).unsqueeze(0)
                predictions = model.predict(x_tensor)
                predictions = (predictions.squeeze().cpu().numpy())

                mask = np.argmax(predictions, axis=0).astype('int8')

                class_mask = make_class_map(mask, colors)

                if w == 0:
                    temp_image = mask
                    temp_image_class_map = class_mask
                elif w == wi_n:
                    mask = mask[:, p_s - overhang_wi:p_s]
                    temp_image = np.concatenate((temp_image, mask), axis=1)
                    class_mask = class_mask[:, p_s - overhang_wi:p_s, :]
                    temp_image_class_map = np.concatenate((temp_image_class_map, class_mask), axis=1)
                else:
                    temp_image = np.concatenate((temp_image, mask), axis=1)
                    temp_image_class_map = np.concatenate((temp_image_class_map, class_mask), axis=1)
            if h == 0:
                end_image = temp_image
                end_image_class_map = temp_image_class_map
            elif h == he_n:
                temp_image = temp_image [p_s - overhang_he:p_s,]
                end_image = np.concatenate((end_image, temp_image), axis=0)
                temp_image_class_map = temp_image_class_map [p_s - overhang_he:p_s, :, :]
                end_image_class_map = np.concatenate((end_image_class_map, temp_image_class_map), axis=0)
            else:
                end_image = np.concatenate((end_image, temp_image), axis=0)
                end_image_class_map = np.concatenate((end_image_class_map, temp_image_class_map), axis=0)

        # When the MPP-10 thumbnail is smaller than one patch (M_P_S_MODEL_TD) in
        # either axis, wi_n/he_n are 0 and the reconstruction loop never trims the
        # final mask, leaving it padded to the full patch size. The model crop in
        # that case places the real content in the bottom-right of the patch, so
        # crop the masks back to the thumbnail size from the bottom-right. For
        # larger thumbnails end_image is already height x width, making this a
        # no-op. Without it, cv2.addWeighted below fails with a size mismatch.
        end_image = end_image[-height:, -width:]
        end_image_class_map = end_image_class_map[-height:, -width:, :]
        Image.fromarray(end_image).save(os.path.join(tis_det_dir_mask, slide_name + '_MASK.png'))
        Image.fromarray(end_image_class_map).save(os.path.join(tis_det_dir_mask_col, slide_name + '_MASK_COL.png'))
        overlay = cv2.addWeighted(np.array(image), OVER_IMAGE, end_image_class_map, OVER_MASK, 0)
        overlay = Image.fromarray(overlay)
        overlay.save(os.path.join(tis_det_dir_over, slide_name + '_OVERLAY.jpg'))
    except Exception as e:
        traceback.print_exc()
        print("Exception with", slide_name, "->", e)
        failures.append((slide_name, str(e)))

# Surface per-slide failures with a non-zero exit so callers see them
if failures:
    print(f"\n{len(failures)} of {len(slide_names)} slide(s) FAILED tissue detection:")
    for name, err in failures:
        print(f"  - {name}: {err}")
    sys.exit(1)
print(f"\nTissue detection completed for {len(slide_names)} slide(s).")





