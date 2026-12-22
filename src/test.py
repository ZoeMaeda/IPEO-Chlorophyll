
import torch


def compute_metrics(predictions, targets, loss_masks, chl_mean, chl_std):

    # Convert standardized values back to log10(CHL)
    predictions_log = predictions * chl_std + chl_mean
    targets_log = targets * chl_std + chl_mean

    # Compute errors in log10(CHL) space
    error = predictions_log - targets_log

    # Convert mask to the same dtype as the errors
    loss_masks = loss_masks.to(dtype=error.dtype)

    # Count evaluated pixels
    n_valid_pixels = loss_masks.sum()

    if n_valid_pixels == 0:
        raise ValueError("No valid pixels available for metric computation.")

    # Compute masked MSE
    mse = ((error ** 2) * loss_masks).sum() / n_valid_pixels

    # Compute RMSE
    rmse = torch.sqrt(mse)

    # Compute bias
    bias = (error * loss_masks).sum() / n_valid_pixels

    return {"mse": mse,
        "rmse": rmse,
        "bias": bias}
    
def evaluate_model(model, test_loader, device, chl_mean, chl_std):

    model.eval()

    all_predictions = []
    all_targets = []
    all_masks = []
    all_target_indices = []

    with torch.no_grad():

        for batch in test_loader:

            x = batch["X"].to(device)
            y = batch["y"].to(device)
            loss_mask = batch["loss_mask"].to(device)

            # Model prediction
            y_hat = model(x)

            all_predictions.append(y_hat.cpu())
            all_targets.append(y.cpu())
            all_masks.append(loss_mask.cpu())

            # Store the original temporal index
            all_target_indices.append(batch["target_index"].cpu())

    predictions = torch.cat(all_predictions, dim=0)
    targets = torch.cat(all_targets, dim=0)
    masks = torch.cat(all_masks, dim=0)
    target_indices = torch.cat(all_target_indices, dim=0)

    # Compute global metrics in log10(CHL) space
    metrics = compute_metrics(predictions=predictions,
        targets=targets,
        loss_masks=masks,
        chl_mean=chl_mean,
        chl_std=chl_std)

    results = {"predictions": predictions,
        "targets": targets,
        "masks": masks,
        "target_indices": target_indices,
        "mse": metrics["mse"],
        "rmse": metrics["rmse"],
        "bias": metrics["bias"]}

    return results