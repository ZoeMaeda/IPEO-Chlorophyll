
import numpy as np
import torch
from torch.utils.data import Dataset
from .preprocessing import artificial_masking


class ChlDataset(Dataset):
    """
    PyTorch Dataset for reconstructing daily chlorophyll-a images.

    Artificial masking is applied only to the central target day.
    The six surrounding days retain their original observations
    and natural validity masks.

    Args:
        data (dict):
            Preprocessed dataset containing:
            - "chl": standardised CHL, shape (time, lat, lon)
            - "sst": standardised SST, shape (time, lat, lon)
            - "mask": original CHL validity masks
            - "time": dates

        pairs (list[tuple[int, int]]):
            List of (target_index, donor_index) pairs.
            Target indices refer to data.
            Donor indices refer to all_masks.

        all_masks (np.ndarray):
            Original CHL masks from the complete dataset.
            Shape: (n_days, lat, lon).

        k (int):
            Number of days before and after the target day.
            Default: 3.

    Returns:
        dict:
            - "X": input tensor, shape (21, lat, lon)
            - "y": target tensor, shape (1, lat, lon)
            - "loss_mask": reconstruction mask,
              shape (1, lat, lon)
            - "target_index": index of the target day
    """

    def __init__(self, data, pairs, all_masks, k=3):

        self.data = data
        self.pairs = pairs
        self.all_masks = all_masks
        self.k = k

        self.window_size = 2 * k + 1

        if len(data["chl"]) != len(data["sst"]):
            raise ValueError("CHL and SST must have the same number of days.")

        if data["chl"].shape != data["mask"].shape:
            raise ValueError("CHL and mask must have the same shape.")

        if all_masks.ndim != 3:
            raise ValueError("all_masks must have shape (time, lat, lon).")

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):

        target_index, donor_index = self.pairs[idx]

        # Temporal window around the target day
        start = target_index - self.k
        end = target_index + self.k + 1

        chl_window = self.data["chl"][start:end].copy()
        sst_window = self.data["sst"][start:end].copy()
        mask_window = self.data["mask"][start:end].copy()

        # Check temporal window
        if len(chl_window) != self.window_size:
            raise ValueError("Invalid temporal window.")

        # Central target day
        central_position = self.k

        chl_target = chl_window[central_position].copy()
        original_mask = mask_window[central_position].copy()

        # Donor mask
        donor_mask = self.all_masks[donor_index].astype(bool)

        # Artificial masking on central day only
        masked_sample = artificial_masking(
            chl_target,
            original_mask,
            donor_mask
        )

        # Replace central CHL with artificially masked image
        chl_window[central_position] = masked_sample["chl_input"]

        # Replace only central mask with artificial input mask
        mask_window[central_position] = masked_sample["input_mask"]

        # Convert to float32
        chl_window = chl_window.astype(np.float32)
        sst_window = sst_window.astype(np.float32)
        mask_window = mask_window.astype(np.float32)

        # Concatenate channels: CHL (7), masks (7), SST (7)
        X = np.concatenate(
            [chl_window, mask_window, sst_window],
            axis=0
        )

        # Target and loss mask
        y = masked_sample["target"][None, :, :].astype(np.float32)
        loss_mask = masked_sample["loss_mask"][None, :, :].astype(np.float32)

        return {
            "X": torch.from_numpy(X),
            "y": torch.from_numpy(y),
            "loss_mask": torch.from_numpy(loss_mask),
            "target_index": target_index
        }
