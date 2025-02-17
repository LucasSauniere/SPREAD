
from ..plot_utils import generate_groups
# from spread.plot_utils import generate_groups
import torch
from matplotlib import pyplot as plt
import numpy as np
import matplotlib as mpl

def display_predictions_single(labels,predicted_coeffs, err_type='rmse'):
    
    import matplotlib.gridspec as gridspec 
    from matplotlib.colorbar import Colorbar
    fig = plt.figure(1, figsize=(18,12))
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


def plot_timestep_estimation(timesteps_true, timesteps_pred):
    
    # Convert tensors to NumPy arrays
    timesteps_true_c = timesteps_true.cpu().detach().numpy().copy()
    timesteps_pred_c = timesteps_pred.cpu().detach().numpy().copy()
    
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    ax1 = axes[0]
    ax2 = axes[1]
    
    num_T = 1000 # Suppose we have 1000 timesteps
    
    # Use the already converted NumPy arrays directly.
    ax1.plot(timesteps_true_c, timesteps_pred_c, "o", markersize=3)
    ax1.plot([0, num_T], [0, num_T], "--", color="red", label="Ideal")
    ax1.set_xlabel(r"True Timestep $t$")
    ax1.set_ylabel(r"Predicted Timestep $\hat{t}$")
    ax1.grid(True)
    ax1.set_xlim(0, timesteps_true_c.max()+1) ; ax1.set_ylim(0, timesteps_true_c.max()+1)
    ax1.set_title("Predicted vs. True Timesteps")

    ax2.plot(timesteps_true_c, timesteps_true_c - timesteps_pred_c, "o", markersize=3)
    ax2.axhline(0, color="red", linestyle="--")
    ax2.set_xlabel(r"True Timestep $t$")
    ax2.set_ylabel(r"Residual ($t-\hat{t}$)")
    ax2.grid(True)
    ax2.set_xlim(0, timesteps_true_c.max()+1)
    ax2.set_title("Residuals")
    
    plt.suptitle(r'StepNet predictions', fontsize=26)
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


from scipy.stats import gaussian_kde

# params = {
#     "ytick.color": "w",
#     "xtick.color": "w",
#     "axes.labelcolor": "w",
#     "axes.edgecolor": "w",
#     "text.color": "w"  # This sets all text to white
# }
# plt.rcParams.update(params)

def display_predictions_radial(y_true,y_pred, wfe_budget,method="contour",transparent=False,save_plots=False):

    y_true_cpu = y_true.detach().cpu().numpy().copy() if isinstance(y_true, torch.Tensor) else y_true.copy()
    y_pred_cpu = y_pred.detach().cpu().numpy().copy() if isinstance(y_pred, torch.Tensor) else y_pred.copy()

    N_orders = y_true_cpu.shape[1]

    GROUPS = generate_groups(N_orders+1)
    fig,axes = plt.subplots(2,3,figsize=(20, 6))
    fig.set_facecolor('None')
    # fig.set_facecolor('white')
    plt.subplots_adjust(hspace=0.3)
    axes = axes.flatten()

    # Use the same radial orders as your original code: [0, 2, 4, 1, 3, 5]
    radial_orders = [0, 2, 4, 1, 3, 5]

    for index, radial_order in enumerate(radial_orders):
        ax = axes[index]
        subgroup = GROUPS[radial_order]

        y_true_subgroup = y_true_cpu[:,subgroup[0]-1:subgroup[-1]].flatten()
        y_pred_subgroup = y_pred_cpu[:,subgroup[0]-1:subgroup[-1]].flatten()

        if method == "scatter":
            ax.scatter(y_true_subgroup, y_pred_subgroup, alpha=0.6, color='b', edgecolor='none')

        elif method == "hist2d":
            h = ax.hist2d(y_true_subgroup, y_pred_subgroup, bins=30, cmap='Blues')
            plt.colorbar(h[3], ax=ax, label='Count in bin')

        elif method == "hexbin":
            h = ax.hexbin(y_true_subgroup, y_pred_subgroup, gridsize=30, cmap='Blues')
            plt.colorbar(h, ax=ax, label='Count in bin')

        elif method == "contour":
            # Compute a kernel density estimate and then plot contours.
            xy = np.vstack([y_true_subgroup, y_pred_subgroup])
            density = gaussian_kde(xy)(xy)
            # Sort the points by density so that the densest points are plotted on top.
            idx = density.argsort()
            true_sorted = y_true_subgroup[idx]
            pred_sorted = y_pred_subgroup[idx]
            # Create a contour plot using tricontourf resampling.
            cnt = ax.tricontourf(true_sorted, pred_sorted, density[idx], levels=14, cmap='Blues')
            plt.colorbar(cnt, ax=ax, label='Density')

        elif method == "density":
            # Color each point according to its local density.
            xy = np.vstack([y_true_subgroup, y_pred_subgroup])
            density = gaussian_kde(xy)(xy)
            # sc = ax.scatter(true_vals, pred_vals, c=density, cmap='viridis', s=50, edgecolor='')
            sc = ax.scatter(y_true_subgroup, y_pred_subgroup, c=density, 
                            # cmap='viridis', 
                            cmap="gray_r",
                            s=10, edgecolors='none')
            plt.colorbar(sc, ax=ax, label='Local density')

        # ims = ax.hexbin(y_true_cpu[:,subgroup[0]-1:subgroup[-1]], y_pred_cpu[:,subgroup[0]-1:subgroup[-1]], gridsize=30, cmap='Blues')
        # plt.colorbar(ims,ax=ax,label='Count in bin' if (index+1)%3==0 else None)
        # ax.plot([-1, 1], [-1, 1], 'r--', label='y=x')
        max_amp = wfe_budget[subgroup[0]:subgroup[-1]][0]/100
        ax.plot([-max_amp, max_amp], [-max_amp, max_amp], 'r--', label='y=x')
        ax.axhline(0, color='black',linewidth=0.5)
        if index>2: 
            ax.set_xlabel('True Coefficients')
        if index%3==0: 
            ylabel = r"Predictions for ""\n"
            ylabel += r" odd radial orders" if index==0 else r" even radial orders"
            ax.set_ylabel(ylabel)
        ax.set_title(r'$n=%s$' %(radial_order+1))
        ax.legend()
        max_value = wfe_budget[subgroup[0]:subgroup[-1]][0]/100
        ax.set_xlim(-max_value,max_value)
        ax.set_ylim(-max_value,max_value)
    plt.suptitle('Hexbin Plot of True vs. Predicted Coefficients for each radial order')
    if save_plots:
        plt.savefig(self.PLOTS_PATH+'PredRadial_'+self.save_name, dpi=300, transparent=transparent)
    plt.show()




def display_predictions_blandaltman(y_true,y_pred,transparent=False,save_plots=False):

    y_true_cpu = y_true.detach().cpu().numpy().copy() if isinstance(y_true, torch.Tensor) else y_true.copy()
    y_pred_cpu = y_pred.detach().cpu().numpy().copy() if isinstance(y_pred, torch.Tensor) else y_pred.copy()

    cmap = mpl.colormaps['inferno']
    colors = cmap(np.linspace(0, 1, 20))

    plt.figure(figsize=(15, 8))
    for index in range(20):
        mean_values = (y_true_cpu[:,index] + y_pred_cpu[:,index]) / 2
        diff_values = y_true_cpu[:,index] - y_pred_cpu[:,index]
        plt.scatter(mean_values, diff_values,color=colors[index])

    # Add the mean difference line
    mean_diff = np.mean(diff_values)
    plt.axhline(mean_diff, color='r', linestyle='--',label='Mean Difference')
    # plt.annotate('Mean Difference = '+"{:.2e}".format(mean_diff), xy=(0.5, mean_diff), xytext=(0.4, 
    #                                                                                             # mean_diff-0.05
    #                                                                                             0.3
    #                                                                                             ),
    #             bbox=dict(boxstyle='round,pad=0.5', fc='yellow', alpha=1),  
    #             )
    # Add the 95% limits of agreement
    upper_limit = mean_diff + 1.96 * np.std(diff_values)
    lower_limit = mean_diff - 1.96 * np.std(diff_values)
    plt.axhline(upper_limit, color='g', linestyle='--',label='Upper Limit of Agreement')
    plt.axhline(lower_limit, color='g', linestyle='--',label='Lower Limit of Agreement')
    plt.axhline(0, color='black', linestyle='--')
    plt.xlabel('Mean of True and Predicted Coefficients')
    plt.ylabel('Difference (True - Predicted)')
    plt.title('Bland-Altman Plot')
    plt.legend()
    plt.grid()
    plt.show()




def plot_images(true_time,true_images,noisy_images,pred_images_true,pred_images_pred=None):
    X_true = true_images ; X_noisy = noisy_images 
    
    X_pred1 = pred_images_true  
    X_diff1 = true_images-pred_images_true

    all_psfs = [X_true,X_noisy,X_pred1,X_diff1]
    all_labels = ['Clean','Noisy',r'Denoised $t$',r'Residual $t$']

    if pred_images_pred != None : 
        X_pred2 = pred_images_pred
        X_diff2 = true_images-pred_images_pred

        all_psfs += [X_pred2,X_diff2]
        all_labels += [r'Denoised $\hat{t}$',r'Residual $\hat{t}$']

        # all_psfs.append(X_diff2)
        # all_psfs.append(X_pred2)
    
    fig, axes = plt.subplots(len(all_psfs),8,figsize=(25, 12))
    plt.subplots_adjust(wspace=0.1,hspace=0.4)
    
    for row,label,data in zip(range(len(all_psfs)),all_labels,all_psfs):
        for i in range(8):
            index_image = int(i*true_time.shape[0]/10)
            ax = axes[row,i]
            norm_cbar_row = 7
            im = ax.imshow(data[index_image].squeeze().cpu().numpy(),cmap='gist_stern',vmin = 0 if row!=norm_cbar_row else None, vmax = 1 if row!=norm_cbar_row else None)
            # ax.axis('off')
            ax.set_ylabel(label if i==0 else '')
            ax.set_xticks([]) ; ax.set_yticks([])
            ax.set_title(f't = {true_time[index_image].item()}' if row==0 else '')
            fig.colorbar(im,ax=axes[row,i])
    # plt.savefig('results.png',dpi=300,transparent=True)