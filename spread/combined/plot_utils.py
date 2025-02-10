def display_predictions_single(labels,predicted_coeffs, err_type='rmse'):
    from matplotlib import pyplot as plt
    import numpy as np
    import matplotlib.gridspec as gridspec 
    from matplotlib.colorbar import Colorbar ; import matplotlib as mpl
    fig = plt.figure(1, figsize=(18,7))
    gs = gridspec.GridSpec(2,2, height_ratios=[1,0.2], width_ratios=[1,0.07])
    gs.update(left=0.05, right=0.95, bottom=0.08, top=0.93, wspace=0.08, hspace=0.09)

    true_coeffs, predicted_coeffs = labels.cpu().detach().numpy().copy() , predicted_coeffs.cpu().detach().numpy().copy()
    # true_coeffs, predicted_coeffs = true_coeffs.T, predicted_coeffs.T

    cmap = mpl.colormaps['inferno']
    ax1 = plt.subplot(gs[0,0])
    # print(true_coeffs.shape)
    # ----------------  SCATTER PLOT  ------------------------
    for i,index in enumerate(range(true_coeffs.shape[1])):
        ax1.scatter(true_coeffs.T[index],predicted_coeffs.T[index],
            # s=2,
            s=10,
            color=cmap(np.linspace(0, 1, true_coeffs.shape[1]))[index],
            alpha=0.5
            )
    plt1 = [0]

    ax1.plot([0, 1], [0, 1], transform=ax1.transAxes,linestyle='--',color='red')
    ax1.axhline(0,linestyle='--',color='k',linewidth=1) ; ax1.axvline(0,linestyle='--',color='k',linewidth=1)
    ax1.plot([0, 1], [0, 1], transform=ax1.transAxes,linestyle='--',color='red')
    ax1.grid(True)
    ax1.set_xlim([-1,1]) ; ax1.set_ylim([-1,1])
    ax1.set_xlabel(r' ') 
    ax1.set_ylabel(r'Predicted coefficients')
    ax1.tick_params(axis='both', which='both', length=0)

    if len(plt1) == 4: # If we have a 2D histogram
        mappable = plt1[3]
    else : 
        mappable = plt1 # If we have a scatter plot


    norm = mpl.colors.BoundaryNorm(range(true_coeffs.shape[1]+1), cmap.N)
    mappable = mpl.cm.ScalarMappable(norm=norm, cmap=cmap)
    labels = [2+i for i in range(true_coeffs.shape[1])] # Shifted from 0 to 2 because Piston is removed
    ticks = np.arange(0+0.5,true_coeffs.shape[1]+0.5,1)
    # ----------------  COLOR BAR  ---------------------------
    ax2 = plt.subplot(gs[0,1])
    cb = Colorbar(ax = ax2, mappable = mappable, orientation = 'vertical', ticklocation = 'right',label="Noll Index")
    cb.set_ticks(ticks=ticks,labels=labels)
    
    ax1h = plt.subplot(gs[1,0])
    ax1h.set_xlabel(r'True coefficients')

    # Set xticks according to the bin size
    bin_width = 0.1  # Same as the bin width defined in the histogram
    ax1.set_xticks(np.arange(-1, 1.1, bin_width))  # Set x-ticks based on bin size
    ax1.set_xticklabels(np.arange(-1, 1.1, bin_width).round(1))  # Set labels for ticks

    def plot_std_mean_hist(ax,bin_width=0.1):
        # ----------------  ERROR BAR PLOT  ---------------------
        num_bins = int(2/bin_width)+1
        true_vals = true_coeffs.T
        predicted_vals = predicted_coeffs.T
        bin_edges = np.linspace(-1, 1, num_bins+1)
        ax.set_xticks(bin_edges)
        true_bins = np.digitize(true_vals, bin_edges) # shape (n_samples,) with values between 1 and num_bins+1 to make x values match with intervals

        # Plotting bin separators
        for edge in bin_edges:
            ax.axvline(edge, color='gray', linestyle='--', linewidth=0.7)

        mean_diffs = np.array([np.mean(predicted_vals[true_bins==i] - true_vals[true_bins==i]) for i in range(1, num_bins+1)])
        std_diffs = np.array([np.std(predicted_vals[true_bins==i] - true_vals[true_bins==i]) for i in range(1, num_bins+1)])
        bin_centers = np.linspace(-1+bin_width/2, 1-bin_width/2, num_bins)

        x_rms = np.array([np.sqrt(np.mean((true_vals[true_bins==i])**2)) for i in range(1, num_bins+1)])
        x_rmse = np.array([np.sqrt(np.mean((predicted_vals[true_bins==i] - true_vals[true_bins==i])**2)) for i in range(1, num_bins+1)])
        x_sem = np.array([np.std(true_vals[true_bins==i])/np.sqrt(np.sum(true_bins==i)) for i in range(1, num_bins+1)])

        # Plot bar plot for mean errors
        ax.bar(bin_centers, mean_diffs, width=bin_width, alpha=0.5, color='orange', edgecolor='black', label='Mean Error')

        ax.errorbar(bin_centers, mean_diffs, 
                    yerr=std_diffs if err_type=='std' else (x_rms if err_type=='rms' else (x_rmse if err_type=='rmse' else x_sem)), 
                    fmt='o', 
                    ecolor='red', elinewidth=2, capsize=1, 
                    label='Mean & Std' if err_type=='std' else \
                        ('Mean & RMS' if err_type=='rms' else \
                        ('Mean & RMSE' if err_type=='rmse' else 'Mean & SEM')),
                    )                  
    
        ax.axhline(0, color='k', linestyle='--')
        ax.fill_between(bin_centers,mean_diffs-std_diffs, mean_diffs+std_diffs,alpha=0.3,
                        label=u"Mean \u00B1 STD",
                        )
        # ax1t.legend(loc='upper right')
        ax.set_ylabel(r'Prediction error')
        ax.set_xlim(-1,1)
        amplitude_hist = 0.25
        # ax.set_ylim(-amplitude_hist,amplitude_hist)
        yabs_max = abs(max(ax.get_ylim(), key=abs))
        ax.set_ylim(ymin=-yabs_max, ymax=yabs_max)  
        ax.grid(True)
        ax.set_xticklabels([])
        ax.legend(bbox_to_anchor=(1.01, 0.95))

    plot_std_mean_hist(ax1h,bin_width=bin_width)

    plt.subplots_adjust(wspace=0.2,hspace=0.4)
    # plt.savefig(savename+'.png',dpi=300, transparent=transparent)) if savename!= None else None

    plt.show()


def plot_timestep_estimation(timesteps_true,timesteps_pred):

    import matplotlib.pyplot as plt
    timesteps_true_c = timesteps_true.cpu().detach().numpy().copy()
    timesteps_pred_c = timesteps_pred.cpu().detach().numpy().copy()
    fig,axes = plt.subplots(1,2,figsize=(15,6))
    ax1 = axes[0] ; ax2 = axes[1]
    num_T = 1000
    ax1.plot(timesteps_true_c.detach().cpu().numpy(), timesteps_pred_c.detach().cpu().numpy(), "o",markersize=3)
    ax1.plot([0, num_T], [0, num_T], "--", color="gray", label="Ideal")
    ax1.set_xlabel("True Timestep") ; ax1.set_ylabel("Predicted Timestep")
    ax1.grid(True)
    ax1.set_title("Predicted vs. True Timesteps")

    ax2.plot(timesteps_true_c.detach().cpu().numpy(),timesteps_true_c.detach().cpu().numpy()-timesteps_pred_c.detach().cpu().numpy(), "o",markersize=3)
    ax2.axhline(0, color="gray", linestyle="--")
    ax2.set_xlabel("True Timestep") ; ax2.set_ylabel("Residual")
    ax2.grid(True)
    ax2.set_xlim(0, num_T/2) 
    ax2.set_title("Residuals")
    plt.suptitle(r'Timestep $t$ estimation',fontsize=26)
    plt.show()



def plot_error_vs_snr(array_true, array_denoised_true, array_denoised_pred, array_snrs, error_mode="rmse"):
    """
    Plot error vs SNR curves with logarithmic scales showing the mean error and the ±1 standard deviation region.
    Two error curves are computed:
    
      - True error: computed between array_true and array_denoised_true (used as the ground truth denoising),
      - Predicted error: computed between array_true and array_denoised_pred (used as the predicted denoising).
    
    The per-sample error is computed over all dimensions except the first. It works with any array shape,
    e.g., coefficients (torch.Size([1000, 27])) or images (torch.Size([1000, 1, 32, 32])).
    
    The error is computed according to the error_mode:
        - "rmse": Root Mean Squared Error,
        - "mae": Mean Absolute Error.
    
    The SNR values (array_snrs) are binned on a logarithmic scale and for each bin, the mean and standard 
    deviation of the errors are computed. This function then displays a plot including scatter data points, 
    the mean error curve, and a filled region corresponding to ±1 standard deviation.
    
    Parameters:
      - array_true: numpy array or torch.Tensor containing the true values.
      - array_denoised_true: numpy array or torch.Tensor with the denoised values at the true timestep.
      - array_denoised_pred: numpy array or torch.Tensor with the denoised values at the predicted timestep.
      - array_snrs: numpy array or torch.Tensor of SNR values (one per sample).
      - error_mode: string, "rmse" (default) or "mae", to select the method of error computation.
    
    Note:
      - The function assumes that array_true, array_denoised_true, and array_denoised_pred share the same first dimension.
    """
    import numpy as np
    import matplotlib.pyplot as plt
    import torch

    # Helper function: convert input to a NumPy array if it is a torch.Tensor.
    def to_numpy(arr):
        if isinstance(arr, torch.Tensor):
            return arr.cpu().numpy()
        return np.array(arr)

    # Convert inputs
    array_true = to_numpy(array_true)
    array_denoised_true = to_numpy(array_denoised_true)
    array_denoised_pred = to_numpy(array_denoised_pred)
    snrs = to_numpy(array_snrs)

    # Helper function: compute per-sample error over all dimensions except the first.
    def compute_error(true_arr, den_arr, mode):
        axes = tuple(range(1, true_arr.ndim))
        if mode == "rmse":
            error = np.sqrt(np.mean((true_arr - den_arr) ** 2, axis=axes))
        elif mode == "mae":
            error = np.mean(np.abs(true_arr - den_arr), axis=axes)
        elif mode == "mse":
            error = np.mean((true_arr - den_arr) ** 2, axis=axes)
        else:
            raise ValueError("Invalid error_mode. Choose 'rmse' or 'mae'.")
        return error

    # Compute errors for both denoised versions.
    error_true = compute_error(array_true, array_denoised_true, error_mode)
    error_pred = compute_error(array_true, array_denoised_pred, error_mode)

    # Create logarithmic bins for SNR values.
    # The following uses 20 bins by default; adjust per your use-case.
    log_bins = np.logspace(np.log10(snrs.min()), np.log10(snrs.max()), num=20)
    # Compute bin centers as the average between adjacent bin edges.
    bin_centers = (log_bins[:-1] + log_bins[1:]) / 2
    # Include the extreme edges of the data
    bin_centers = np.concatenate(([snrs.min()], bin_centers, [snrs.max()]))

    # Function to compute per-bin mean and standard deviation.
    # "proportion" controls a special treatment for the lowest and highest bins.
    def calc_bin_stats(snrs, errors, bins, bin_centers, proportion=1.5):
        mean_err = []
        std_err = []
        # First bin: values between snrs.min() and proportion*snrs.min().
        mask_first = (snrs >= snrs.min()) & (snrs <= proportion * snrs.min())
        if mask_first.sum() > 0:
            mean_err.append(errors[mask_first].mean())
            std_err.append(errors[mask_first].std())
        else:
            mean_err.append(np.nan)
            std_err.append(np.nan)

        # Middle bins (logarithmic bins)
        for i in range(len(bins) - 1):
            bin_mask = (snrs >= bins[i]) & (snrs < bins[i + 1])
            if bin_mask.sum() > 0:
                mean_err.append(errors[bin_mask].mean())
                std_err.append(errors[bin_mask].std())
            else:
                mean_err.append(np.nan)
                std_err.append(np.nan)

        # Last bin: values between snrs.max()/proportion and snrs.max().
        mask_last = (snrs <= snrs.max()) & (snrs >= snrs.max() / proportion)
        if mask_last.sum() > 0:
            mean_err.append(errors[mask_last].mean())
            std_err.append(errors[mask_last].std())
        else:
            mean_err.append(np.nan)
            std_err.append(np.nan)
        return np.array(mean_err), np.array(std_err)

    # Compute binned statistics for true and predicted errors.
    mean_err_true, std_err_true = calc_bin_stats(snrs, error_true, log_bins, bin_centers)
    mean_err_pred, std_err_pred = calc_bin_stats(snrs, error_pred, log_bins, bin_centers)

    # Begin plotting.
    plt.figure(figsize=(10, 6))

    # Plot scatter points for raw error values.
    plt.scatter(snrs, error_true, label="True Denoise Data Points", color="red", alpha=0.7, s=5)
    plt.scatter(snrs, error_pred, label="Predicted Denoise Data Points", color="blue", alpha=0.7, s=5)

    # Set logarithmic scales.
    plt.xscale("log")
    plt.yscale("log")
    
    # Dictionary for looping over the two error curves.
    error_curves = {
        "True": {"mean": mean_err_true, "std": std_err_true, "color": "red"},
        "Predicted": {"mean": mean_err_pred, "std": std_err_pred, "color": "blue"}
    }
    
    # Plot the mean error curve and filled ±1 standard deviation regions.
    for key, data in error_curves.items():
        mean_err = data["mean"]
        std_err = data["std"]
        color = data["color"]
        
        # Plot the mean error curve.
        plt.plot(bin_centers, mean_err, color=color, linewidth=2, label=f"Mean {key} Error")
        # Plot the filled region for ±1 STD.
        plt.fill_between(bin_centers, mean_err - std_err, mean_err + std_err,
                         color=color, alpha=0.1, label=f"{key} ±1 STD")

    # Set grid, labels and title.
    plt.grid(which='both', linestyle='--', linewidth=0.5)
    plt.xlabel("SNR (log scale)")
    plt.ylabel("Error (log scale)")
    plt.legend()
    plt.title("Error vs SNR with True and Predicted Denoised Data")
    plt.show()