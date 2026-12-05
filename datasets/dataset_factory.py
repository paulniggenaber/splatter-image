# Only ShapeNet-SRN (cars, chairs) is used in this project; the loaders of the original repository
# for CO3D, NMR, Objaverse and GSO were removed (see the upstream Splatter Image repository).
# ======================================================================

def get_dataset(cfg, name):
    category = cfg.data.category
    if category in ("cars", "chairs"):
        from .srn import SRNDataset   # imported here: srn.py checks its data path at import time
        return SRNDataset(cfg, name)
    raise ValueError(f"Unknown dataset category: {category} (this project supports cars and chairs)")
# ======================================================================
