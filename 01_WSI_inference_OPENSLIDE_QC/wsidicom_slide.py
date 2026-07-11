"""OpenSlide-compatible whole-slide reader backed by wsidicom.

Why this exists
---------------
OpenSlide 4.0.1 (as shipped in ``openslide-bin``) mis-decodes DICOM WSI frames
whose ``PhotometricInterpretation`` is ``YBR_ICT`` -- the lossy *irreversible*
color transform used by many NCI Imaging Data Commons (IDC) microscopy series.
Its JPEG-2000 path assumes OpenJPEG already inverted the multi-component
transform and packs the components straight to RGB; for ICT that inversion does
*not* happen, so stored luma+chroma are returned as if they were RGB. The visible
symptom is a salmon/red background and blue-grey tissue, which downstream turns
into "background wrongly labelled as pen marks" in the GrandQC artifact maps.
``wsidicom`` (like ``pydicom``) inverts the ICT correctly.

This shim exposes just the subset of the OpenSlide ``OpenSlide`` API that the
GrandQC inference scripts use, backed by ``wsidicom`` for DICOM input, so pixels
are decoded correctly while the rest of the pipeline is unchanged. Non-DICOM
inputs (``.svs``, ``.tiff``, ...) -- which OpenSlide reads fine and which are not
affected by the ICT bug -- transparently fall back to OpenSlide.

Behavioural differences bridged here (OpenSlide semantics are the contract):
- ``read_region(location, level, size)`` takes ``location`` in **level-0** pixels
  (wsidicom uses the target level's scaled grid) and returns an **RGBA** image
  whose out-of-bounds pixels are transparent (wsidicom raises on any region that
  extends past the matrix). Both are reproduced by rescaling the origin and by
  clipping the read to the matrix then pasting onto a transparent canvas.
- ``get_thumbnail((w, h))`` mirrors OpenSlide's aspect-preserving box fit.
- ``properties`` is a plain dict exposing the ``openslide.*`` keys the scripts
  read (``mpp-x``/``mpp-y``, ``vendor``, and ``objective-power`` when the DICOM
  carries it); any key that cannot be determined is simply absent, so callers
  hit their existing default.
"""
from __future__ import annotations

import os

from PIL import Image
from wsidicom import WsiDicom


def _is_dicom_slide(path):
    """True if `path` is a DICOM series (a directory holding >=1 .dcm file, or a
    path to a .dcm file itself). Everything else is left to OpenSlide."""
    if os.path.isdir(path):
        return any(f.lower().endswith(".dcm") for f in os.listdir(path))
    return path.lower().endswith(".dcm")


class WsiDicomSlide:
    """Minimal OpenSlide-compatible wrapper over a wsidicom ``WsiDicom``."""

    def __init__(self, path):
        # OpenSlide is opened from a single file; wsidicom opens the whole series
        # directory. Accept either the directory or one .dcm file inside it.
        folder = path if os.path.isdir(path) else os.path.dirname(path) or "."
        self._folder = folder
        self._wsi = WsiDicom.open(folder)

        levels = self._wsi.levels
        # (width, height) per level, level 0 = full resolution -- matches OpenSlide.
        self.level_dimensions = tuple((lv.size.width, lv.size.height) for lv in levels)
        self.level_count = len(self.level_dimensions)
        base_ps = float(levels.base_level.pixel_spacing.width)
        self.level_downsamples = tuple(
            float(lv.pixel_spacing.width) / base_ps for lv in levels
        )
        self.properties = self._build_properties()

    def _build_properties(self):
        props = {}
        mpp = self._wsi.mpp  # microns per pixel at level 0 (SizeMm, in um), or None
        if mpp is not None:
            props["openslide.mpp-x"] = str(mpp.width)
            props["openslide.mpp-y"] = str(mpp.height)
        equipment = getattr(self._wsi.metadata, "equipment", None)
        manufacturer = getattr(equipment, "manufacturer", None)
        if manufacturer:
            props["openslide.vendor"] = manufacturer
        objective_power = self._read_objective_power()
        if objective_power is not None:
            props["openslide.objective-power"] = str(objective_power)
        # Any openslide.* key that cannot be determined is left absent, so callers
        # that wrap the lookup in try/except (as GrandQC's slide_info does for
        # objective-power) fall back to their own default rather than seeing a
        # wrong value.
        return props

    def _read_objective_power(self):
        """Best-effort ObjectiveLensPower from the series' OpticalPathSequence.

        wsidicom does not always parse this into its metadata model, and OpenSlide
        exposes it as ``openslide.objective-power``; read it directly with pydicom
        (a wsidicom dependency) so the value is preserved when present. Returns an
        int, or None if it cannot be found."""
        try:
            import pydicom
            dcm = next(
                f for f in sorted(os.listdir(self._folder))
                if f.lower().endswith(".dcm")
            )
            ds = pydicom.dcmread(
                os.path.join(self._folder, dcm), stop_before_pixels=True
            )
            power = ds.OpticalPathSequence[0].ObjectiveLensPower
            return int(round(float(power)))
        except Exception:
            return None

    def read_region(self, location, level, size):
        """OpenSlide-compatible region read.

        `location` is the upper-left corner in **level-0** pixels; `size` is the
        region size in **level `level`** pixels. Returns an RGBA PIL image of
        exactly `size`, with any part outside the slide left transparent (as
        OpenSlide does), instead of raising like wsidicom's native read_region.
        """
        x0, y0 = int(location[0]), int(location[1])
        req_w, req_h = int(size[0]), int(size[1])

        downsample = self.level_downsamples[level]
        # level-0 origin -> this level's scaled pixel grid (wsidicom's frame)
        lx = int(round(x0 / downsample))
        ly = int(round(y0 / downsample))
        level_w, level_h = self.level_dimensions[level]

        # Intersect the requested window with the level's matrix.
        cx0, cy0 = max(0, lx), max(0, ly)
        cx1, cy1 = min(lx + req_w, level_w), min(ly + req_h, level_h)

        out = Image.new("RGBA", (req_w, req_h), (0, 0, 0, 0))
        if cx1 > cx0 and cy1 > cy0:
            region = self._wsi.read_region(
                (cx0, cy0), level, (cx1 - cx0, cy1 - cy0)
            ).convert("RGBA")
            out.paste(region, (cx0 - lx, cy0 - ly))
        return out

    def get_thumbnail(self, size):
        """Aspect-preserving thumbnail fitting within the `size` box, RGB."""
        w, h = int(size[0]), int(size[1])
        return self._wsi.read_thumbnail((w, h)).convert("RGB")

    def close(self):
        self._wsi.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def open_slide(path):
    """Open `path` as a slide. DICOM series are read with wsidicom (correct
    YBR_ICT color); other formats fall back to OpenSlide."""
    if _is_dicom_slide(path):
        return WsiDicomSlide(path)
    import openslide  # lazy: only needed for non-DICOM inputs
    return openslide.OpenSlide(path)


# OpenSlide exposes the class as ``OpenSlide``; keep that name available too so
# ``from wsidicom_slide import OpenSlide`` is a drop-in for DICOM callers.
OpenSlide = WsiDicomSlide
