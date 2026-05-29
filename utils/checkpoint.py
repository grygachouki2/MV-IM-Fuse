import logging

import torch

_log = logging.getLogger(__name__)


def load_local_checkpoint(checkpoint_path, map_location='cpu'):
    """Load a project checkpoint across PyTorch versions.

    Attempts ``weights_only=True`` first for safety, falling back to
    ``weights_only=False`` only when the checkpoint contains types that
    cannot be restored in safe mode.
    """
    try:
        return torch.load(
            checkpoint_path,
            map_location=map_location,
            weights_only=True,
        )
    except TypeError:
        pass
    except Exception:
        _log.warning(
            "weights_only=True failed for %s; retrying with weights_only=False. "
            "Only load checkpoints you trust.",
            checkpoint_path,
        )
    try:
        return torch.load(
            checkpoint_path,
            map_location=map_location,
            weights_only=False,
        )
    except TypeError:
        return torch.load(checkpoint_path, map_location=map_location)