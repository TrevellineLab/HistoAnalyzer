# -*- coding: utf-8 -*-
import os, glob, argparse
import numpy as np
import pandas as pd
from skimage import io, color, filters, morphology, measure, segmentation, exposure
from scipy import ndimage as ndi
import cv2

def to_uint8(img):
    img = img.astype(np.float32)
    if img.max() <= 1.0: img *= 255.0
    return np.clip(img, 0, 255).astype(np.uint8)

def tissue_mask(rgb):
    gray = color.rgb2gray(rgb)  # 0..1; tissue darker than glass
    t = filters.threshold_otsu(gray)
    tmask = gray < t
    tmask = morphology.remove_small_objects(tmask, 1000)
    tmask = morphology.binary_closing(tmask, morphology.disk(3))
    tmask = morphology.remove_small_holes(tmask, 1000)
    return tmask

def pick_lumen(internal_bg, mode="largest"):
    # choose primary lumen among internal background components
    lab = measure.label(internal_bg)
    if lab.max() == 0:
        return np.zeros_like(internal_bg, dtype=bool)
    props = measure.regionprops(lab)
    if mode == "center":
        H, W = internal_bg.shape
        cy, cx = H/2.0, W/2.0
        idx = np.argmin([(p.centroid[0]-cy)**2 + (p.centroid[1]-cx)**2 for p in props])
    else:  # largest by area (default)
        idx = np.argmax([p.area for p in props])
    lumen_label = props[idx].label
    return lab == lumen_label

def microns_to_px(um, mpp):
    return int(round(um / mpp)) if mpp > 0 else 0

def local_density(mask, radius_px):
    if radius_px <= 1: return mask.astype(np.float32)
    size = 2*radius_px+1
    return ndi.uniform_filter(mask.astype(np.float32), size=size, mode='nearest')

def overlay_vis(rgb, mucosal_band, mucin_mask, lumen_mask, out_path,
                green_rgb=(0, 180, 0),   # deeper green (BGR for OpenCV)
                green_alpha=0.70,        # higher = stronger overlay
                draw_mucin_outline=True, # add a bright lime outline
                mucin_outline_bgr=(0, 255, 0),
                mucin_outline_px=2):
    """
    Create a QC overlay:
      - Magenta = lumen outline
      - Yellow  = mucosal band outline
      - Deep green fill = mucus mask (more opaque for visibility)
      - Optional bright green outline around mucus
    """
    ov = rgb.copy()

    # --- outlines for lumen and mucosal band ---
    cnts_lumen, _ = cv2.findContours(lumen_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(ov, cnts_lumen, -1, (255, 0, 255), 2)  # magenta (BGR)

    cnts_band, _ = cv2.findContours(mucosal_band.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(ov, cnts_band, -1, (0, 255, 255), 2)  # yellow (BGR)

    # --- deeper, stronger green fill for mucus ---
    color_mask = np.zeros_like(ov)
    color_mask[mucin_mask] = green_rgb
    # Blend: base*1.0 + green*alpha (bigger alpha => more obvious)
    ov = cv2.addWeighted(ov, 1.0, color_mask, green_alpha, 0)

    # Optional crisp outline around mucus to help edges stand out
    if draw_mucin_outline:
        cnts_mucin, _ = cv2.findContours(mucin_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(ov, cnts_mucin, -1, mucin_outline_bgr, mucin_outline_px)

    io.imsave(out_path, ov, check_contrast=False)

def quantify_image(path, mpp, band_inner_um, band_outer_um,
                   lowH_percentile, max_nuc_density,
                   vacuole_band_um, min_obj_um2, max_obj_um2,
                   lumen_pick_mode="largest", save_overlay_dir=None):
    img = io.imread(path)
    if img.ndim == 2: img = np.stack([img]*3, axis=-1)
    if img.shape[2] == 4: img = img[...,:3]
    rgb = to_uint8(img)

    # Tissue & internal background (holes)
    tmask = tissue_mask(rgb)
    internal_bg = segmentation.clear_border(~tmask)  # remove slide edges
    internal_bg = morphology.remove_small_objects(internal_bg, 1000)

    # Pick primary lumen
    lumen = pick_lumen(internal_bg, mode=lumen_pick_mode)

    # Distance from lumen boundary for all pixels (in pixels)
    dist_to_lumen = ndi.distance_transform_edt(~lumen)
    dist_to_lumen[~tmask] = 0  # ignore outside tissue

    # Mucosal band outward from lumen
    inner_px = microns_to_px(band_inner_um, mpp)
    outer_px = microns_to_px(band_outer_um, mpp)
    mucosal_band = tmask & (dist_to_lumen >= inner_px) & (dist_to_lumen <= outer_px)
    mucosal_band = morphology.binary_opening(mucosal_band, morphology.disk(2))

    # Hematoxylin (HED)
    hed = color.rgb2hed(rgb)      # H ~ nuclei OD
    H = hed[..., 0]
    Hn = exposure.rescale_intensity(H, in_range=(np.percentile(H,1), np.percentile(H,99)))

    # Nuclei & local density
    tH = filters.threshold_otsu(Hn)  # rough nuclei threshold
    nuclei = Hn > tH
    nuclei = morphology.remove_small_objects(nuclei, 16)
    dens = local_density(nuclei, radius_px=microns_to_px(20, mpp) or 15)

    # Mucin = low H & low nuclear density within mucosal band
    band_vals = Hn[mucosal_band]
    if band_vals.size == 0:
        mucin = np.zeros_like(mucosal_band, dtype=bool)
    else:
        h_thresh = np.percentile(band_vals, lowH_percentile)
        mucin = mucosal_band & (Hn <= h_thresh) & (dens <= max_nuc_density)
        mucin = morphology.remove_small_objects(mucin, 50)
        mucin = morphology.binary_opening(mucin, morphology.disk(1))

    # Area fraction
    band_area_px = int(mucosal_band.sum())
    mucin_area_px = int(mucin.sum())
    af_pct = 100.0 * mucin_area_px / band_area_px if band_area_px else 0.0

    # Perimeter (mm) of lumen (mucosal interface length)
    rp = measure.regionprops(measure.label(lumen))
    perim_px = rp[0].perimeter if rp else 0.0
    perim_mm = perim_px * mpp / 1000.0

    # Goblet-like vacuole counts near epithelium (narrow band)
    vac_count = ""
    vac_per_mm = ""
    if vacuole_band_um > 0:
        near_px = microns_to_px(vacuole_band_um, mpp)
        near = tmask & (dist_to_lumen >= 0) & (dist_to_lumen <= near_px)
        vac = near & (Hn <= (np.percentile(band_vals, lowH_percentile) if band_vals.size else tH)) & (dens <= max_nuc_density)
        vac = morphology.remove_small_objects(vac, 10)
        lab = measure.label(vac)
        # size filter in um^2
        if mpp > 0:
            min_px = max(1, int(round(min_obj_um2 / (mpp**2))))
            max_px = int(round(max_obj_um2 / (mpp**2)))
        else:
            min_px, max_px = 1, 10**9
        cnt = 0
        for r in measure.regionprops(lab):
            if min_px <= r.area <= max_px:
                cnt += 1
        vac_count = cnt
        vac_per_mm = (cnt / perim_mm) if perim_mm > 0 else ""

    # --- Thickness via skeleton (diameter) of mucin that touches the lumen ---
    # Keep only mucin components that touch the lumen
    lab_m = measure.label(mucin)
    touch = morphology.binary_dilation(lumen, morphology.disk(1))
    mucin_touch = np.zeros_like(mucin, dtype=bool)
    for r in measure.regionprops(lab_m):
        sl = r.slice
        comp = (lab_m[sl] == r.label)
        if np.any(comp & touch[sl]):
            mucin_touch[sl] |= comp

    # Distance inside mucin to its boundary
    dt_in = ndi.distance_transform_edt(mucin_touch)

    # Skeletonize mucin-touching layer
    skel = morphology.skeletonize(mucin_touch)

    # Local thickness (um) ˜ 2 * radius (px) * mpp
    thick_vals_um = (2.0 * dt_in[skel]) * mpp
    thick_vals_um = thick_vals_um[np.isfinite(thick_vals_um)]

    if thick_vals_um.size:
        thick_mean   = float(np.mean(thick_vals_um))
        thick_median = float(np.median(thick_vals_um))
        thick_p90    = float(np.percentile(thick_vals_um, 90))
        thick_max    = float(np.max(thick_vals_um))
    else:
        thick_mean = thick_median = thick_p90 = thick_max = 0.0

    # Save overlay for QC
    if save_overlay_dir:
        os.makedirs(save_overlay_dir, exist_ok=True)
        out_png = os.path.join(save_overlay_dir, os.path.basename(path).rsplit('.',1)[0] + "_overlay.png")
        overlay_vis(rgb, mucosal_band, mucin, lumen, out_png)

    return {
        "image": os.path.basename(path),
        "band_area_px": band_area_px,
        "mucin_area_px": mucin_area_px,
        "area_fraction_pct": af_pct,
        "mucosal_perimeter_mm": perim_mm,
        "goblet_like_count": vac_count,
        "goblet_like_per_mm": vac_per_mm,
        "thickness_mean_um": thick_mean,
        "thickness_median_um": thick_median,
        "thickness_p90_um": thick_p90,
        "thickness_max_um": thick_max
    }

def main():
    ap = argparse.ArgumentParser(description="H-only intestinal cross-section mucus quantification")
    ap.add_argument("--images_glob", required=True, help='like "TIFFS_birds/*.tif"')
    ap.add_argument("--mpp", type=float, required=True, help="microns per pixel (e.g., 0.25 at 40x)")
    ap.add_argument("--band_inner_um", type=float, default=0.0, help="start offset of mucosal band from lumen")
    ap.add_argument("--band_outer_um", type=float, default=120.0, help="band thickness from lumen (um)")
    ap.add_argument("--lowH_percentile", type=float, default=30.0, help="<= percentile of H in band -> low H")
    ap.add_argument("--max_nuc_density", type=float, default=0.15, help="local nuclear fraction threshold")
    ap.add_argument("--vacuole_band_um", type=float, default=40.0, help="width near epithelium for vacuoles (0=off)")
    ap.add_argument("--min_obj_um2", type=float, default=20.0)
    ap.add_argument("--max_obj_um2", type=float, default=400.0)
    ap.add_argument("--lumen_pick_mode", choices=["largest","center"], default="largest")
    ap.add_argument("--save_overlay_dir", default="", help="folder to write QC overlays (PNG)")
    ap.add_argument("--out_csv", required=True)
    args = ap.parse_args()

    rows = []
    for f in sorted(glob.glob(args.images_glob)):
        rows.append(
            quantify_image(
                f, args.mpp, args.band_inner_um, args.band_outer_um,
                args.lowH_percentile, args.max_nuc_density,
                args.vacuole_band_um, args.min_obj_um2, args.max_obj_um2,
                lumen_pick_mode=args.lumen_pick_mode,
                save_overlay_dir=(args.save_overlay_dir or None)
            )
        )
    pd.DataFrame(rows).to_csv(args.out_csv, index=False)
    print("Wrote", args.out_csv)

if __name__ == "__main__":
    main()
