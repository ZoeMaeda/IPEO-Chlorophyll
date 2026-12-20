
import torch


def compute_metrics(predictions, targets, loss_masks):
    
    # Compute squared errors
    squared_error = (predictions - targets) ** 2

    # Convert mask to the same dtype as the errors
    loss_masks = loss_masks.to(dtype=squared_error.dtype)

    # Count evaluated pixels
    n_valid_pixels = loss_masks.sum()

    if n_valid_pixels == 0:
        raise ValueError("No valid pixels available for MSE computation.")

    # Compute masked MSE
    mse = (squared_error * loss_masks).sum() / n_valid_pixels

    return mse


def evaluate_model(model, test_loader, device):
   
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

    # Compute global MSE
    test_mse = compute_metrics(predictions=predictions,targets=targets,loss_masks=masks)

    results = {"predictions": predictions,
        "targets": targets,
        "masks": masks,
        "target_indices": target_indices,
        "mse": test_mse}

    return results
