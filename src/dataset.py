
import numpy as np
import torch
from torch.utils.data import Dataset

from .preprocessing import artificial_masking


class ChlDataset(Dataset):

    def __init__(self, data, pairs, all_masks, k=3):
        self.data = data
        self.pairs = pairs
        self.all_masks = all_masks
        self.k = k
        self.window_size = 2 * k + 1

        # Check that CHL and SST have the same number of days
        if len(data["chl"]) != len(data["sst"]):
            raise ValueError("CHL and SST must have the same number of days.")

        # Check that CHL and mask have the same dimensions
        if data["chl"].shape != data["mask"].shape:
            raise ValueError("CHL and mask must have the same shape.")

        # Check that donor masks have three dimensions
        if all_masks.ndim != 3:
            raise ValueError("all_masks must have shape (time, latitude, longitude).")

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):

        # Retrieve target and donor indices
        target_index, donor_index = self.pairs[idx]

        # Extract the temporal CHL window (J-k to J+k)
        start = target_index - self.k
        end = target_index + self.k + 1

        chl_window = self.data["chl"][start:end].copy()

        if len(chl_window) != self.window_size:
            raise ValueError("Invalid temporal window length.")

        # Central day of the temporal window
        central_position = self.k

        # Original CHL and mask for the target day
        chl_target = chl_window[central_position].copy()
        original_mask = self.data["mask"][target_index].copy()

        # Retrieve donor mask
        donor_mask = self.all_masks[donor_index].astype(bool)

        # Artificially mask the target CHL image
        masked_sample = artificial_masking(
            chl_target,
            original_mask,
            donor_mask
        )

        # Replace the central CHL image with its artificially masked version
        chl_window[central_position] = masked_sample["chl_input"]

        # Keep only the mask of the central target day
        input_mask = masked_sample["input_mask"][None, :, :]

        # Keep only the SST image of the central target day
        sst_target = self.data["sst"][target_index][None, :, :]

        # Convert inputs to float32
        chl_window = chl_window.astype(np.float32)
        input_mask = input_mask.astype(np.float32)
        sst_target = sst_target.astype(np.float32)

        # Concatenate the 9 input channels:
        # 7 CHL images + 1 central mask + 1 central SST image
        X = np.concatenate(
            [chl_window, input_mask, sst_target],
            axis=0
        )

        # Target CHL image
        y = masked_sample["target"][None, :, :].astype(np.float32)

        # Loss mask: pixels to reconstruct
        loss_mask = masked_sample["loss_mask"][None, :, :].astype(np.float32)

        return {
            "X": torch.from_numpy(X),
            "y": torch.from_numpy(y),
            "loss_mask": torch.from_numpy(loss_mask),
            "target_index": target_index
        }
