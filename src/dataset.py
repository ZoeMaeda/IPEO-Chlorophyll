
import numpy as np
import torch
from torch.utils.data import Dataset

from .preprocessing import artificial_masking


class ChlDataset(Dataset):

    def __init__(self, data, pairs, all_masks, k=3, input_setup="chl_sst"):

        self.data = data
        self.pairs = pairs
        self.all_masks = all_masks
        self.k = k
        self.window_size = 2 * k + 1
        self.input_setup = input_setup

        # Check the selected input configuration
        valid_setups = ["chl_sst", "chl", "sst"]

        if input_setup not in valid_setups:
            raise ValueError(f"input_setup must be one of {valid_setups}.")

        # Check that CHL and mask have the same dimensions
        if data["chl"].shape != data["mask"].shape:
            raise ValueError("CHL and mask must have the same shape.")

        # Check that CHL and SST have the same number of days
        if len(data["chl"]) != len(data["sst"]):
            raise ValueError("CHL and SST must have the same number of days.")

        # Check that donor masks have three dimensions
        if all_masks.ndim != 3:
            raise ValueError("all_masks must have shape (time, latitude, longitude).")

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):

        # Retrieve target and donor indices
        target_index, donor_index = self.pairs[idx]

        # Original CHL and mask for the target day
        chl_target = self.data["chl"][target_index].copy()
        original_mask = self.data["mask"][target_index].copy()

        # Retrieve donor mask
        donor_mask = self.all_masks[donor_index].astype(bool)

        # Artificially mask the target CHL image
        # This is used to define the target and evaluation pixels
        masked_sample = artificial_masking(chl_target,original_mask,donor_mask)

        # --------------------------------------------------
        # Build input depending on the selected configuration
        # --------------------------------------------------

        if self.input_setup in ["chl_sst", "chl"]:

            # Extract temporal CHL window (J-k to J+k)
            start = target_index - self.k
            end = target_index + self.k + 1

            chl_window = self.data["chl"][start:end].copy()

            if len(chl_window) != self.window_size:
                raise ValueError("Invalid temporal window length.")

            # Replace central CHL image with artificially masked version
            chl_window[self.k] = masked_sample["chl_input"]

            chl_window = chl_window.astype(np.float32)

            # Add the central input mask
            input_mask = masked_sample["input_mask"][None, :, :]
            input_mask = input_mask.astype(np.float32)

            # CHL-only input: 7 CHL images + 1 mask
            if self.input_setup == "chl":
                X = np.concatenate([chl_window, input_mask],axis=0)

            # CHL + SST input: 7 CHL images + 1 mask + 1 SST
            else:
                sst_target = self.data["sst"][target_index][None, :, :]
                sst_target = sst_target.astype(np.float32)

                X = np.concatenate([chl_window, input_mask, sst_target],axis=0)

        else:

            # SST-only input: central SST image
            sst_target = self.data["sst"][target_index][None, :, :]
            X = sst_target.astype(np.float32)

        # --------------------------------------------------
        # Target and evaluation mask (same for all setups)
        # --------------------------------------------------

        y = masked_sample["target"][None, :, :].astype(np.float32)

        loss_mask = masked_sample["loss_mask"][None, :, :].astype(np.float32)

        return {"X": torch.from_numpy(X),
            "y": torch.from_numpy(y),
            "loss_mask": torch.from_numpy(loss_mask),
            "target_index": target_index}

