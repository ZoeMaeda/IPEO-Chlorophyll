
import torch


def training_step(batch, model, optimizer, device="cuda"):

    model.train()
    optimizer.zero_grad()

    x = batch["X"].to(device)
    y = batch["y"].to(device)
    loss_mask = batch["loss_mask"].to(device)

    y_hat = model(x)

    # Squared error
    squared_error = (y_hat - y) ** 2

    # Calculate loss only on artificially masked pixels
    masked_error = squared_error * loss_mask

    number_of_masked_pixels = loss_mask.sum()

    if number_of_masked_pixels == 0:
        raise ValueError("No artificially masked pixels in this batch")

    loss = masked_error.sum() / number_of_masked_pixels

    # Backpropagation
    loss.backward()
    optimizer.step()

    return loss.item()


def train_one_epoch(model, train_loader, optimizer, device):

    model.train()

    total_loss = 0.0
    total_masked_pixels = 0

    for batch in train_loader:

        x = batch["X"].to(device)
        y = batch["y"].to(device)
        loss_mask = batch["loss_mask"].to(device)

        optimizer.zero_grad()

        y_hat = model(x)

        squared_error = (y_hat - y) ** 2
        masked_error = squared_error * loss_mask

        number_of_masked_pixels = loss_mask.sum()

        if number_of_masked_pixels == 0:
            continue

        loss = masked_error.sum() / number_of_masked_pixels

        loss.backward()
        optimizer.step()

        # Accumulate error over all masked pixels
        total_loss += masked_error.detach().sum().item()
        total_masked_pixels += number_of_masked_pixels.item()

    if total_masked_pixels == 0:
        raise ValueError("No masked pixels found during training")

    epoch_loss = total_loss / total_masked_pixels

    return epoch_loss


def validate_one_epoch(model, val_loader, device):

    model.eval()

    total_squared_error = 0.0
    total_absolute_error = 0.0
    total_masked_pixels = 0

    with torch.no_grad():

        for batch in val_loader:

            x = batch["X"].to(device)
            y = batch["y"].to(device)
            loss_mask = batch["loss_mask"].to(device)

            # Prediction
            y_hat = model(x)

            # Errors
            squared_error = (y_hat - y) ** 2
            absolute_error = torch.abs(y_hat - y)

            # Apply artificial mask
            total_squared_error += (squared_error * loss_mask).sum().item()

            total_absolute_error += (absolute_error * loss_mask).sum().item()

            total_masked_pixels += loss_mask.sum().item()

    if total_masked_pixels == 0:
        raise ValueError("No masked pixels found during validation.")

    # Calculate metrics
    val_mse = total_squared_error / total_masked_pixels
    val_rmse = val_mse ** 0.5
    val_mae = total_absolute_error / total_masked_pixels

    return val_mse, val_rmse, val_mae



def train_model(model, train_loader, val_loader, optimizer, device, num_epochs):
   
    history = {"train_mse": [],"val_mse": []}

    for epoch in range(num_epochs):

        # Training
        train_mse = train_one_epoch(model, train_loader, optimizer, device)

        # Validation
        val_mse, _, _ = validate_one_epoch(model, val_loader, device)

        history["train_mse"].append(train_mse)
        history["val_mse"].append(val_mse)

        print(f"Epoch [{epoch+1}/{num_epochs}] "
            f"Train MSE: {train_mse:.4f} | "
            f"Validation MSE: {val_mse:.4f}")

    return history

