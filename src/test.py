import torch
from scipy.ndimage import distance_transform_edt
from scipy.ndimage import binary_dilation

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

def metrics_pp_doy(ds,prediction, dates):
    loss = 0
    total_pixel_masked = 0
    total_squ_err = 0
    total_abs_err = 0
    total_err = 0

    for date in dates: 
        prediction_mask = prediction.sel(strftime=date).notnull()
        date_mask = ds.CHL_mask.sel(time="2020-"+date)
        valid_pixels = date_mask.where(prediction_mask!=0).fillna(0)

        total_pixel_masked += float(valid_pixels.sum()) #pixels appearing in prediction and actual date

        diff = np.log10(prediction.sel(strftime=date))-np.log10(ds.CHL.sel(time="2020-"+date))
    
        #squared error 
        squ_err = (diff)**2
        masked_squ_err = squ_err * valid_pixels
        total_squ_err += float(masked_squ_err.sum())

        #abs error
        abs_error = abs(diff)
        masked_abs_err = abs_error * valid_pixels
        total_abs_err += float(masked_abs_err.sum())

        #error
        masked_err = diff * valid_pixels
        total_err += float(diff.sum())

    mse = total_squ_err/total_pixel_masked
    rmse = mse ** 0.5
    mae = total_abs_err/total_pixel_masked
    bias = total_err/total_pixel_masked

    return {"mse": mse,
        "rmse": rmse,
        "mae": mae,
        "bias":bias}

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

    def metrics_interp(ds, size_limit, method, dates=dates_2020, all_dates=all_dates):
    ocean_mask = ds.CHL.notnull().any(dim="time")
    
    loss = 0
    total_pixel_masked = 0
    total_squ_err = 0
    total_abs_err = 0
    total_err = 0
    n_skipped = 0

    
    all_time = ds.time.values

    num_of_pixel = ds.sizes['latitude']*ds.sizes['longitude']

    for date in dates_2020: 
        date_mask = ds.CHL_mask.sel(time="2020-"+date)
        found = False
        year = 2020
        while not found and year>2010:
            year -= 1
            if str(year)+"-"+date in all_dates:
                donor_mask = ds.CHL_mask.sel(time=str(year)+"-"+date)
                k=-2
                if float(date_mask.where(donor_mask==0).sum())/num_of_pixel>size_limit:
                    found = True
                else :
                    while not found and k<=2:
                        donor_mask = ds.CHL_mask.sel(time=all_dates[all_dates.index(str(year)+"-"+date)+k])
                        if float(date_mask.where(donor_mask==0).sum())/num_of_pixel>size_limit:
                            found = True
                        k +=1
            
        if found == True : 
            cloud = (donor_mask.squeeze(drop=True).values == 0)
            cloud_blobs = binary_dilation(cloud, iterations=5)       # grow clouds by 5 px
            donor_mask_blob = donor_mask.squeeze(drop=True).copy(data=~cloud_blobs)

            vis = (date_mask.squeeze(drop=True).values==1) & donor_mask_blob.values.astype(bool)
            rows = np.where(vis.any(axis=1))[0]
            cols = np.where(vis.any(axis=0))[0]
            if len(rows) < 3 or len(cols) < 3:
                n_skipped += 1
                continue

            artificially_masked_CHL = ds.CHL.sel(time="2020-"+date) * donor_mask_blob
            artificially_masked_pix = date_mask.where(donor_mask_blob==0)
            prediction = spatial_interpolation_one_day(artificially_masked_CHL, ocean_mask, method)
            
            diff = np.log10(prediction)-np.log10(ds.CHL.sel(time="2020-"+date))
            m = (artificially_masked_pix == 1) & np.isfinite(diff)

            total_pixel_masked += int(m.sum())
            total_squ_err += float((diff**2).where(m).sum())
            total_abs_err += float(abs(diff.where(m)).sum())
            total_err += float((diff.where(m)).sum())

    mse = total_squ_err/total_pixel_masked
    rmse = mse ** 0.5
    mae = total_abs_err/total_pixel_masked
    bias = total_err/total_pixel_masked

    return {"mse": mse,
        "rmse": rmse,
        "mae": mae,
        "bias":bias,
        "skipped days": n_skipped}