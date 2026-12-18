from .pixel import *
from .volume import *
from .backbone import *
from .omni_gs_origin import OmniGaussianOriginal
from .omni_gs_cylinder_pixel_360loc import OmniGaussianOriginal360Loc

# Optional legacy variants (some depend on diff_surfel_rasterization / diff_gaussian_rasterization)
def _register_optional_models():
    for mod_name, cls_name in [
        ("omni_gs", "OmniGaussian"),
        ("omni_gs_pixel", "OmniGaussianPixel"),
        ("omni_gs_360Loc", "OmniGaussian360Loc"),
        ("omni_gs_cylinder", "OmniGaussianCylinder"),
        ("omni_gs_cylinder_volume", "OmniGaussianCylinderVolume"),
        ("omni_gs_cylinder_pixel", "OmniGaussianCylinderPixel"),
        ("omni_gs_cylinder_volume_pixel", "OmniGaussianCylinderVolumePixel"),
        ("omni_gs_cylinder_pixel_volume", "OmniGaussianCylinderPixelVolume"),
        ("omni_gs_cylinder_volume_360loc", "OmniGaussianCylinderVolume360Loc"),
        ("omni_gs_cylinder_pixel_360loc_pan", "OmniGaussianCylinderPixel360LocPan"),
        ("omni_gs_cylinder_volume_360loc_pan", "OmniGaussianCylinderVolume360LocPan"),
        ("omni_gs_cylinder_volume_360loc_pan2", "OmniGaussianCylinderVolume360LocPan2"),
    ]:
        try:
            mod = __import__(f"{__name__}.{mod_name}", fromlist=[cls_name])
            globals()[cls_name] = getattr(mod, cls_name)
        except ImportError:
            pass


_register_optional_models()
del _register_optional_models
