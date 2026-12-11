import torch
import torch.nn.functional as F


def training_step(batch, model, optimizer, device="cuda"):

    model.train()

    # Reset gradients
    optimizer.zero_grad()

    # Retrieve inputs, target and loss mask
    x = batch["X"].to(device)
    y = batch["y"].to(device)
    loss_mask = batch["loss_mask"].to(device)

    # Move model to device
    model = model.to(device)

    # Forward pass
    y_hat = model(x)

    # Calculate squared error for each pixel
    squared_error = (y_hat - y) ** 2

    # Keep only artificially masked pixels
    masked_error = squared_error * loss_mask

    # Calculate mean loss over masked pixels only
    number_of_masked_pixels = loss_mask.sum()

    if number_of_masked_pixels == 0:
        raise ValueError("No artificially masked pixels in this batch.")

    loss = masked_error.sum() / number_of_masked_pixels

    # Backpropagation
    loss.backward()

    # Update model parameters
    optimizer.step()

    return loss.item()
