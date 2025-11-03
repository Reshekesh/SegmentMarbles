#!/usr/bin/env python3
"""
Segment marbles in a binary image using Otsu Thresholding (No OpenCV).
Usage:
  python main.py --input myimage.jpg
If no input is given, it uses 'sample_input.jpg' in the main folder.
"""
import os
import shutil
import argparse
import numpy as np
from PIL import Image

def ensure_dirs():
    os.makedirs('inputs', exist_ok=True)
    os.makedirs('outputs', exist_ok=True)

def load_image_grayscale(path):
    img = Image.open(path)
    gray = img.convert('L')
    return np.array(gray)

def otsu_threshold(image_array):
    hist, _ = np.histogram(image_array.flatten(), bins=256, range=(0,256))
    total = image_array.size
    sumB = 0.0
    wB = 0.0
    maximum = 0.0
    sum1 = np.dot(np.arange(256), hist)
    thresh = 0
    for i in range(256):
        wB += hist[i]
        if wB == 0:
            continue
        wF = total - wB
        if wF == 0:
            break
        sumB += i * hist[i]
        mB = sumB / wB
        mF = (sum1 - sumB) / wF
        varBetween = wB * wF * (mB - mF) ** 2
        if varBetween > maximum:
            maximum = varBetween
            thresh = i
    return thresh

def save_mask(mask_array, out_path):
    img = Image.fromarray((mask_array.astype('uint8') * 255))
    img.save(out_path)

def main():
    parser = argparse.ArgumentParser(description='Otsu thresholding for marble segmentation')
    parser.add_argument('--input', '-i', default='sample_input.jpg', help='Input image filename')
    args = parser.parse_args()

    if not os.path.exists(args.input):
        print(f"Input file '{args.input}' not found. Put your image in the main folder or specify --input.")
        return

    ensure_dirs()

    base_name = os.path.basename(args.input)
    input_copy_path = os.path.join('inputs', base_name)
    shutil.copy2(args.input, input_copy_path)
    print(f"Copied input to {input_copy_path}")

    img_arr = load_image_grayscale(args.input)
    if img_arr.dtype != np.uint8:
        img_arr = (img_arr.astype(np.float32)).astype(np.uint8)

    t = otsu_threshold(img_arr)
    print(f"Otsu threshold determined: {t}")

    mask = img_arr > t  # flip to < t if marbles are darker
    out_name = os.path.splitext(base_name)[0] + '_mask.png'
    out_path = os.path.join('outputs', out_name)
    save_mask(mask, out_path)
    print(f"Saved mask to {out_path}")

if __name__ == '__main__':
    main()
