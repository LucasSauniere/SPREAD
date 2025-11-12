import numpy as np 
from matplotlib import pyplot as plt ; import matplotlib as mpl


import torch
from torchvision.utils import make_grid

from tqdm.auto import tqdm

from .utils import Optical_aberration_names_short
from scipy.stats import spearmanr

def plot_images(images, num_images=6):  
    fig, axes = plt.subplots(1, num_images,figsize=(20, 3),facecolor='None')
    for i, ax in enumerate(axes.flat):
        ims = ax.imshow(images[i, :, :, :], 
                # interpolation='spline16',
                cmap='gist_stern'
                )
        # cb = plt.colorbar(ims, ax=ax, fraction=0.046, pad=0.04)
        # ax.set_xlabel(xlabel)
        ax.set_xticks([])
        ax.set_yticks([])
    plt.show()

      
def plot_timestep_estimation(dict_data):
    timesteps_true, timesteps_pred = dict_data['metadata']['timesteps_true']['array'],dict_data['metadata']['timesteps_pred']['array']
    # Convert tensors to NumPy arrays
    try : 
        timesteps_true_c = timesteps_true.cpu().detach().numpy().copy()
        timesteps_pred_c = timesteps_pred.cpu().detach().numpy().copy()
    except :
        timesteps_true_c = timesteps_true.copy()
        timesteps_pred_c = timesteps_pred.copy()
    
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

# def plot_several_images(data_dict, true_time, n_cols=6):
#     """
#     Plots several images from multiple arrays.

#     Parameters:
#       data_dict : dict
#           A dictionary where keys are labels (e.g., 'Clean', 'Noisy', etc.)
#           and values are arrays (or lists/tensors) containing images.
#           Each array should be indexable; each element is assumed to be an image.
#       true_time : array-like
#           An array containing time (or other) information for each image.
#           The i-th image in each array will use the i-th element of true_time.
#       n_cols : int, optional (default=6)
#           Number of columns/subplots per row.
    
#     The function adjusts the number of rows based on the length of data_dict and
#     sets an appropriate figsize. For each row:
#       - The ylabel is set to the corresponding dictionary key.
#       - For the first row, each subplot title shows the corresponding true_time value.
#       - A colorbar is added to each subplot.
      
#     Note: If the image arrays are torch tensors, the code will automatically call
#     .cpu().numpy() on each image.
#     """
#     import matplotlib.pyplot as plt
#     import numpy as np

#     n_rows = len(data_dict)
#     # Adjust figsize: for instance, fixed width and a height that scales with n_rows.
#     fig, axes = plt.subplots(n_rows, n_cols, figsize=(25, 4 * n_rows))
#     plt.subplots_adjust(wspace=0.2, hspace=0.2)

#     # Ensure axes is always a 2D array of Axes objects
#     if n_rows == 1:
#         # If only one row, make axes 2D.
#         axes = np.array([axes])

#     # Loop over the dictionary items.
#     for row, (label, data) in enumerate(data_dict.items()):
#         for i in range(n_cols):
#             # Compute an index for the image.
#             # You can adjust this logic; here it uniformly samples indices.
#             index_image = int(i * len(true_time) / n_cols)
#             # Get the corresponding axis.
#             ax = axes[row, i]
#             # For the first row only, set vmin and vmax; change as needed.
#             vmin, vmax = (0, 1) if row == 0  else (None, None)
#             # Convert image to numpy array if it is a torch tensor.
#             img = data[index_image]
#             if hasattr(img, 'cpu'):
#                 img = img.squeeze().cpu().numpy()
#             else:
#                 img = img.squeeze()
#             # Plot the image.
#             im = ax.imshow(img, cmap='gist_stern', vmin=vmin, vmax=vmax)
#             # Set y-label only for the first column.
#             ax.set_ylabel(label.capitalize() if i == 0 else '', fontsize=24)
#             ax.set_xticks([]) ; ax.set_yticks([])
#             # For the first row, include the true_time information in the title.
#             if row == 0:
#                 # If true_time elements are tensors, convert them.
#                 t_val = true_time[index_image].item() if hasattr(true_time[index_image], 'item') else true_time[index_image]
#                 ax.set_title(f't = {t_val}')
#             # Add a colorbar.
#             fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, orientation='horizontal')
#     plt.show()


def plot_several_images(dict_data, target_snrs = [1e4, 1e3, 1e2, 50, 20, 1e1, 5, 1e0]):
    import matplotlib.pyplot as plt
    import numpy as np

    n_rows = 6 ; n_cols = len(target_snrs)
    true_time = dict_data['metadata']['timesteps_true']['array']
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(25, 4 * n_rows))
    plt.subplots_adjust(wspace=0.2, hspace=0.2)

    if n_rows == 1:
        axes = np.array([axes])

    # Define the images and labels as per your new structure
    images = [
        dict_data['psfs']['array_true']['array'],
        dict_data['psfs']['array_noisy']['array'],
        dict_data['psfs']['array_denoised_true']['array'],
        dict_data['psfs']['array_true']['array'] - dict_data['psfs']['array_denoised_true']['array'],
        dict_data['psfs']['array_denoised_pred']['array'],
        dict_data['psfs']['array_true']['array'] - dict_data['psfs']['array_denoised_pred']['array']
    ]

    labels = [
        dict_data['psfs']['array_true']['notation'],
        dict_data['psfs']['array_noisy']['notation'],
        dict_data['psfs']['array_denoised_true']['notation'],
        f"{dict_data['psfs']['array_true']['notation']} - {dict_data['psfs']['array_denoised_true']['notation']}",
        dict_data['psfs']['array_denoised_pred']['notation'],
        f"{dict_data['psfs']['array_true']['notation']} - {dict_data['psfs']['array_denoised_pred']['notation']}"
    ]

    # Build indexes images for each SNR level, where the index of the image is the closest to the target SNR
    indexes = [np.argmin(np.abs(dict_data['metadata']['snrs']['array'] - snr)) for snr in target_snrs]

    for row, (label, data) in enumerate(zip(labels, images)):
        for i in range(len(target_snrs)):
            # index_image = int(i * len(true_time) / n_cols)
            index_image = indexes[i]
            ax = axes[row, i]
            vmin, vmax = (0, 1) if row == 0 else (None, None)
            img = data[index_image]
            if hasattr(img, 'cpu'):
                img = img.squeeze().cpu().numpy()
            else:
                img = img.squeeze()
            im = ax.imshow(img, cmap='gist_stern', vmin=vmin, vmax=vmax)
            ax.set_ylabel(label.capitalize() if i == 0 else '', fontsize=24)
            ax.set_xticks([]); ax.set_yticks([])
            if row == 0:
                # t_val = true_time[index_image].item() if hasattr(true_time[index_image], 'item') else true_time[index_image]
                # ax.set_title(f't = {t_val}')
                SNR_val = dict_data['metadata']['snrs']['array'][index_image]
                # ax.set_title('SNR = {:.2e}'.format(SNR_val), fontsize=24)
                ax.set_title(f'SNR = {round(SNR_val)}', fontsize=24)
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, orientation='horizontal')
    plt.show()

# # TO TEST
# def generate_groups(N_orders):
#     """
#     Generates groups of orders for plotting purposes. 
#     The function returns a list of lists, where each inner list contains the indices
#     of the orders that belong to the same radial order. 
#     """
#     return [list(range(N_orders)[sum(range(i)):sum(range(i+1))]) \
#                     for i in range(1, N_orders) if sum(range(i))<N_orders][1:]

# Utils for groups separation in plots but also for statistics about radial orders
generate_groups = lambda N_orders: [list(range(N_orders)[sum(range(i)):sum(range(i+1))]) \
                    for i in range(1, N_orders) if sum(range(i))<N_orders][1:]

def normalize_im(images):
    shape = images.shape
    images = images.view(shape[0], -1)
    images -= images.min(1, keepdim=True)[0]
    images /= images.max(1, keepdim=True)[0]
    return images.view(shape)

def show_images(batches, titles=None):
    # Ensure batches is a list
    if not isinstance(batches, list):
        batches = [batches]

    num_batches = len(batches)
    fig, axs = plt.subplots(num_batches, 1, figsize=(20, num_batches * 2))
    plt.subplots_adjust(hspace=0.5, wspace=0.5)

    if titles is None:
        titles = [""] * num_batches

    for i, batch in enumerate(batches):
        # Move the tensor to CPU and convert to NumPy array before plotting
        try:
            batch_size = batch.shape[0]
        except:
            batch_size = 1
        batch = batch.cpu()

        cropped_batch = batch[:batch_size//4]

        im = make_grid(normalize_im(cropped_batch), nrow=int(batch_size//4))

        im = torch.permute(im, (1, 2, 0))[:,:,0]
        if num_batches == 1:
            axs.imshow(im, cmap='jet')
            axs.set_title(titles[i])
            axs.axis('off')
        else:
            axs[i].imshow(im, cmap='jet')
            axs[i].set_title(titles[i])
            axs[i].axis('off')
    
    plt.tight_layout()
    plt.show()


def plot_error_vs_snr(dict_data, data_type="psfs", error_mode="rmse",index_max=None):
    import numpy as np
    import matplotlib.pyplot as plt
    import torch

    from .utils import to_numpy, compute_persample_error

    import copy

    dict_data_copy = copy.deepcopy(dict_data)
    dict_data_copy  = dict_data_copy[data_type]

    # Convert inputs.
    for key in dict_data_copy.keys():
        if 'array' in dict_data_copy[key]:
            dict_data_copy[key]['array'] = to_numpy(dict_data_copy[key]['array'])
        else:
            raise KeyError(f"The key 'array' was not found in {key}. Make sure your dictionary is properly structured.")

    if data_type.lower() == "coefs" and index_max is not None:
        dict_data_copy["array_true"]['array'] = dict_data_copy["array_true"]['array'][:,:index_max]
        dict_data_copy["array_denoised_true"]['array'] = dict_data_copy["array_denoised_true"]['array'][:,:index_max]
        dict_data_copy["array_denoised_pred"]['array'] = dict_data_copy["array_denoised_pred"]['array'][:,:index_max]
        dict_data_copy["array_clean_pred"]['array'] = dict_data_copy["array_clean_pred"]['array'][:,:index_max]

    snrs = dict_data["metadata"]["snrs"]['array']
    array_true = dict_data_copy["array_true"]['array']
    array_denoised_true = dict_data_copy["array_denoised_true"]['array']
    array_denoised_pred = dict_data_copy["array_denoised_pred"]['array']

    # Compute errors.
    error_true = compute_persample_error(array_true, array_denoised_true, error_mode)
    error_pred = compute_persample_error(array_true, array_denoised_pred, error_mode)

    # Create logarithmic bins for SNR values.
    log_bins = np.logspace(np.log10(snrs.min()), np.log10(snrs.max()), num=20)
    bin_centers = (log_bins[:-1] + log_bins[1:]) / 2
    bin_centers = np.concatenate(([snrs.min()], bin_centers, [snrs.max()]))

    # Function to compute per-bin mean and standard deviation.
    def calc_bin_stats(snrs, errors, bins, bin_centers, proportion=1.5):
        mean_err = []
        std_err = []
        # First bin.
        mask_first = (snrs >= snrs.min()) & (snrs <= proportion * snrs.min())
        if mask_first.sum() > 0:
            mean_err.append(errors[mask_first].mean())
            std_err.append(errors[mask_first].std())
        else:
            mean_err.append(np.nan)
            std_err.append(np.nan)
        # Middle bins.
        for i in range(len(bins) - 1):
            bin_mask = (snrs >= bins[i]) & (snrs < bins[i+1])
            if bin_mask.sum() > 0:
                mean_err.append(errors[bin_mask].mean())
                std_err.append(errors[bin_mask].std())
            else:
                mean_err.append(np.nan)
                std_err.append(np.nan)
        # Last bin.
        mask_last = (snrs <= snrs.max()) & (snrs >= snrs.max() / proportion)
        if mask_last.sum() > 0:
            mean_err.append(errors[mask_last].mean())
            std_err.append(errors[mask_last].std())
        else:
            mean_err.append(np.nan)
            std_err.append(np.nan)
        return np.array(mean_err), np.array(std_err)

    # Compute binned statistics.
    mean_err_true, std_err_true = calc_bin_stats(snrs, error_true, log_bins, bin_centers)
    mean_err_pred, std_err_pred = calc_bin_stats(snrs, error_pred, log_bins, bin_centers)

    scatter_label_true = dict_data_copy['array_true']['notation'] +' , '+ dict_data_copy['array_denoised_true']['notation']
    scatter_label_pred = dict_data_copy['array_true']['notation'] +' , '+ dict_data_copy['array_denoised_pred']['notation']
    title_str = "Error vs SNR for "+ data_type.capitalize()

    # Begin plotting.
    plt.figure(figsize=(20, 7))
    plt.scatter(snrs, error_true, label=error_mode.upper()+"("+scatter_label_true+")", color="red", alpha=0.7, s=5)
    plt.scatter(snrs, error_pred, label=error_mode.upper()+"("+scatter_label_pred+")", color="blue", alpha=0.7, s=5)
    plt.xscale("log")
    plt.yscale("log")

    # Prepare dictionary for plotting the error curves.
    error_curves = {
        "True": {"mean": mean_err_true, "std": std_err_true, "color": "red"},
        "Predicted": {"mean": mean_err_pred, "std": std_err_pred, "color": "blue"}
    }
    
    # Plot mean error curves and the ±1 STD shaded regions.
    for key, data in error_curves.items():
        mean_err = data["mean"]
        std_err = data["std"]
        color = data["color"]
        label_plot = (r"$\mu$({}$^{{(\hat{{t}})}})$".format(error_mode.upper())
              if key == "Predicted" else r"$\mu$({}$^{{(t)}})$".format(error_mode.upper()))
        plt.plot(bin_centers, mean_err, color=color, linewidth=2, label=label_plot)
        plt.fill_between(bin_centers, mean_err - std_err, mean_err + std_err, color=color, alpha=0.1,
                        #  label= key + r"\pm 1 \sigma"
                         label = label_plot+r" $\pm 1 \sigma$"
                         )
        # plt.plot(bin_centers, mean_err - std_err, color=color, linestyle="--", linewidth=1,label=label_plot+r" $\pm 1 \sigma$")
        # plt.plot(bin_centers, mean_err + std_err, color=color, linestyle="--", linewidth=1)

    if data_type == 'coefs':
        # Might add the predictions of the model on clean images.
        array_pred = dict_data_copy["array_clean_pred"]['array']
        best_value_possible = np.mean(compute_persample_error(array_true, array_pred, error_mode))
        plt.axhline(best_value_possible, color="green", linestyle="--",label=error_mode.upper()+"("+r"$\alpha \;, \hat{\alpha}$"+")")
    
        # plt.ylim(best_value_possible/10,None)
        plt.ylim(best_value_possible/np.log(5),None)

    plt.grid(which='both', linestyle='--', linewidth=0.5)
    plt.xlabel("SNR (log scale)")
    plt.ylabel("Error (log scale)")
    plt.legend(loc='upper right')
    plt.title(title_str)
    plt.show()


def display_predictions_single(labels,predicted_coeffs, err_type='rmse',savename=None):
    
    import matplotlib.gridspec as gridspec 
    from matplotlib.colorbar import Colorbar
    fig = plt.figure(1, figsize=(18,12))
    gs = gridspec.GridSpec(2,2, height_ratios=[1,0.2], width_ratios=[1,0.07])
    gs.update(left=0.05, right=0.95, bottom=0.08, top=0.93, wspace=0.08, hspace=0.09)

    true_coeffs, predicted_coeffs = labels.cpu().detach().numpy().copy() , predicted_coeffs.cpu().detach().numpy().copy()
    # true_coeffs, predicted_coeffs = true_coeffs.T, predicted_coeffs.T

    cmap = mpl.colormaps['inferno'] if true_coeffs.shape[1]>=8 else mpl.colormaps['plasma']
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
    if savename != None:
        plt.savefig(savename,dpi=300, transparent=True)

    plt.show()


from scipy.stats import gaussian_kde

def display_predictions_radial(y_true,y_pred, wfe_budget,method="contour",transparent=False,save_plots=False,radial_order=None):

    y_true_cpu = y_true.detach().cpu().numpy().copy() if isinstance(y_true, torch.Tensor) else y_true.copy()
    y_pred_cpu = y_pred.detach().cpu().numpy().copy() if isinstance(y_pred, torch.Tensor) else y_pred.copy()

    N_orders = y_true_cpu.shape[1]

    generate_groups = lambda N_orders: [list(range(N_orders)[sum(range(i)):sum(range(i+1))]) \
                    for i in range(1, N_orders) if sum(range(i))<N_orders][1:]
    GROUPS = generate_groups(N_orders+1)

    if radial_order is not None:
        if radial_order not in range(1,len(GROUPS)+1):
            raise ValueError("radial_order must be in : ", range(1,len(GROUPS)+1))
        
        else : 
            subgroup = GROUPS[radial_order-1]

            fig,ax = plt.subplots(1,1,figsize=(10, 2))

            y_true_subgroup = y_true_cpu[:,subgroup[0]-1:subgroup[-1]].flatten()
            y_pred_subgroup = y_pred_cpu[:,subgroup[0]-1:subgroup[-1]].flatten()

            h = ax.hist2d(y_true_subgroup, y_pred_subgroup, bins=30, cmap='Blues')
            plt.colorbar(h[3], ax=ax, label='Count in bin')

            max_amp = wfe_budget[subgroup[0]:subgroup[-1]][0]/100
            ax.plot([-max_amp, max_amp], [-max_amp, max_amp], 'r--', label='y=x')
            ax.axhline(0, color='black',linewidth=0.5)
   
            ax.set_xlabel('True Coefficients')
            ax.set_ylabel('Predicted Coefficients')

            ax.set_title(r'$n=%s$' %(radial_order))
            ax.legend()
            max_value = wfe_budget[subgroup[0]:subgroup[-1]][0]/100
            ax.set_xlim(-max_value,max_value)
            ax.set_ylim(-max_value,max_value)

            plt.show()
            return 

    num_radial_orders = len(GROUPS)
    # print(num_radial_orders)
    fig,axes = plt.subplots(2,3,figsize=(20, 6)) if num_radial_orders==6 else plt.subplots(1,num_radial_orders,figsize=(20, 4))
    fig.set_facecolor('None')
    # fig.set_facecolor('white')
    plt.subplots_adjust(hspace=0.3)
    axes = axes.flatten()

    # # Use the same radial orders as your original code: [0, 2, 4, 1, 3, 5], was used for row of odd and row of even
    # radial_orders = [0, 2, 4, 1, 3, 5]
    # for index, radial_order in enumerate(radial_orders):
    for index, radial_order in enumerate(range(num_radial_orders)):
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
            cnt = ax.tricontourf(true_sorted, pred_sorted, density[idx], levels=14, cmap='binary')
            # plt.colorbar(cnt, ax=ax, 
            #             label='Density'
            #             )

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
            ylabel = ""
            # ylabel = r"Predictions for ""\n"
            # ylabel += r" odd radial orders" if index==0 else r" even radial orders"

            ax.set_ylabel(ylabel)
        ax.set_title(r'$n=%s$' %(radial_order+1))
        ax.legend()
        max_value = wfe_budget[subgroup[0]:subgroup[-1]][0]/100
        ax.set_xlim(-max_value,max_value)
        ax.set_ylim(-max_value,max_value)
    # plt.suptitle('Hexbin Plot of True vs. Predicted Coefficients for each radial order')
    # if save_plots:
    #     plt.savefig(self.PLOTS_PATH+'PredRadial_'+self.save_name, dpi=300, transparent=transparent)
    plt.show()



def display_predictions_blandaltman(y_true, y_pred, transparent=False, save_plots=False):
    y_true_cpu = y_true.detach().cpu().numpy().copy() if isinstance(y_true, torch.Tensor) else y_true.copy()
    y_pred_cpu = y_pred.detach().cpu().numpy().copy() if isinstance(y_pred, torch.Tensor) else y_pred.copy()

    cmap = mpl.colormaps['inferno']
    colors = cmap(np.linspace(0, 1, y_true_cpu.shape[1]))

    from matplotlib.colorbar import Colorbar

    fig, ax = plt.subplots(figsize=(15, 8))
    for index in range(y_true_cpu.shape[1]):
        mean_values = (y_true_cpu[:,index] + y_pred_cpu[:,index]) / 2
        diff_values = y_true_cpu[:,index] - y_pred_cpu[:,index]
        plt.scatter(mean_values, diff_values, color=colors[index])

    cb = plt.colorbar(plt.cm.ScalarMappable(cmap=cmap), ax=ax, label='Order')
    values_cbar = np.linspace(0, 1, y_true_cpu.shape[1])
    labels_cbar = [str(e) for e in list(np.arange(2, 2 + y_true_cpu.shape[1], 1))]
    cb.set_ticks(values_cbar)
    cb.set_ticklabels(labels_cbar)

    # Add the mean difference line
    mean_diff = np.mean(diff_values)
    plt.axhline(mean_diff, color='r', linestyle='--', label='Mean Difference')
    
    # Add the 95% limits of agreement
    upper_limit = mean_diff + 1.96 * np.std(diff_values)
    lower_limit = mean_diff - 1.96 * np.std(diff_values)
    plt.axhline(upper_limit, color='g', linestyle='--', label='Upper Limit of Agreement')
    plt.axhline(lower_limit, color='g', linestyle='--', label='Lower Limit of Agreement')
    plt.axhline(0, color='black', linestyle='--')
    
    plt.xlabel('Mean of True and Predicted Coefficients')
    plt.ylabel('Difference (True - Predicted)')
    plt.title('Bland-Altman Plot')
    plt.legend()
    plt.grid()
    plt.show()

def plot_hist(half_gaussian):
    """
    Plots a histogram of the given tensor. 
    Used for visualizing the half-Gaussian distribution of residuals timesteps.
    """
    from matplotlib import pyplot as plt
    plt.figure(figsize=(8, 3))
    plt.hist(half_gaussian.numpy(), bins=range(int(half_gaussian.min().item())-1, int(half_gaussian.max().item())+2))
    plt.title("Half-Gaussian Distribution (0 to T)")
    plt.xlabel("Timestep")
    plt.ylabel("Frequency")
    plt.grid(True)
    plt.show()

# class Predictions:
#     def __init__(self, model, device, dataloader, noise_level, PLOTS_PATH=None, FILENAME_PSFS=None):
#         self.model = model ; self.device = device
#         self.dataloader = dataloader ; self.noise_level = noise_level
#         self.images, self.labels, self.predicted_coeffs = self.predict()
#         self.images, self.labels, self.predicted_coeffs = self.images.cpu(), self.labels.cpu(), self.predicted_coeffs.cpu()
#         self.N_orders = self.labels.shape[1]

#         self.PLOTS_PATH = PLOTS_PATH
#         self.FILENAME_PSFS = FILENAME_PSFS

#         self.save_plots = (self.PLOTS_PATH!=None) and (self.FILENAME_PSFS!=None)
#         if self.save_plots : 
#             self.save_name = self.FILENAME_PSFS.replace('.hdf5','.png')

#     def predict(self):
#         self.model.eval()
#         with torch.no_grad():
#             # Save all predictions in tensors
#             all_images = [] ; all_labels = [] ; all_predicted_coeffs = []
#             for images, labels in tqdm(self.dataloader, desc="Evaluating model"):
#                 images = images.to(self.device) ; labels = labels.to(self.device)

#                 predicted_coeffs = self.model(images)

#                 all_images.append(images) ; all_labels.append(labels) ; all_predicted_coeffs.append(predicted_coeffs)
#             # Concatenate all tensors
#             all_images = torch.cat(all_images, dim=0) ; all_labels = torch.cat(all_labels, dim=0) 
#             all_predicted_coeffs = torch.cat(all_predicted_coeffs, dim=0)
#         return all_images, all_labels, all_predicted_coeffs

#     def plot_example_reconstruction(self, num_images=5):
#         fig, axes = plt.subplots(4, num_images, figsize=(15, 8))
#         for i in range(num_images):
#             for j,data in enumerate([self.images, self.noisy_images, self.denoised_images, self.images-self.denoised_images]):
#                 # data[i] = data[i]
#                 ims = axes[j, i].imshow(data[i].squeeze(), cmap='jet')
#                 fig.colorbar(ims, ax=axes[j, i])
#                 if i==0 : 
#                     axes[j, i].set_ylabel(["Original", "Noisy", "Reconstructed", "Difference Clean/Recons"][j])
#                 # Remove ticks, tick labels, and spines
#                 axes[j, i].set_xticks([]) ; axes[j, i].set_yticks([])  # Remove x and y-axis ticks
#                 axes[j, i].tick_params(labelbottom=False, labelleft=False)
#                 for key, spine in axes[j, i].spines.items():
#                     spine.set_visible(False)
#         plt.tight_layout()
#         if self.save_plots:
#             plt.savefig(self.PLOTS_PATH+'ExRec_'+str(self.noise_level)+"_"+self.save_name, dpi=300, transparent=transparent)
#         plt.show()

#     def plot_estimation(self):
#         # Visualize the predictions vs ground truth
#         plt.figure(figsize=(15, 6))
#         from matplotlib import colormaps
#         cmap = colormaps['magma'](np.linspace(0, 1, self.N_orders))
#         for index in range(self.N_orders):
#             plt.scatter(self.labels[:,index], self.predicted_coeffs[:,index], s=3, alpha=0.5, label=f"Zernike {index}",color=cmap[index])
#         # plt.scatter(all_labels.flatten(), all_preds.flatten(), alpha=0.5)
#         plt.xlabel('True Coefficients')
#         plt.ylabel('Predicted Coefficients')
#         plt.title('Predicted vs. True Zernike Coefficients')
#         if self.save_plots:
#             plt.savefig(self.PLOTS_PATH+'Est_'+str(self.noise_level)+"_"+self.save_name, dpi=300, transparent=transparent) 
#         plt.show()

#     def plot_correlation_matrix(self, correlation_type='pearson', transparent=False):
#         """
#         Plots the correlation matrix between predicted and true coefficients.
#         Options: Pearson, Spearman, and Concordance correlation coefficients.
        
#         Parameters:
#         - correlation_type: str, default 'pearson'
#             Type of correlation to compute ('pearson', 'spearman', 'concordance').
#         - transparent: bool, default False
#             If True, saves the plot with a transparent background.
#         """
        
#         # Compute the correlation matrix based on the specified correlation_type
#         if correlation_type == 'pearson':
#             corr_matrix = np.corrcoef(self.labels.T,self.predicted_coeffs.T)[:self.predicted_coeffs.shape[1], self.predicted_coeffs.shape[1]:]

#         elif correlation_type == 'spearman':
#             corr_matrix = np.zeros((self.labels.shape[1], self.predicted_coeffs.shape[1]))
#             for i in range(self.labels.shape[1]):
#                 for j in range(self.predicted_coeffs.shape[1]):
#                     corr_matrix[i, j], _ = spearmanr(self.labels[:, i], self.predicted_coeffs[:, j])
        
#         elif correlation_type == 'concordance':
#             corr_matrix = np.zeros((self.predicted_coeffs.shape[1], self.labels.shape[1]))
#             for i in range(self.predicted_coeffs.shape[1]):
#                 for j in range(self.labels.shape[1]):
#                     corr_matrix[i, j] = concordance_correlation_coefficient(self.predicted_coeffs[:, i], self.labels[:, j])
#         else:
#             raise ValueError(f"Invalid correlation_type '{correlation_type}'. Choose 'pearson', 'spearman', or 'concordance'.")
        
#         # Plot the correlation matrix using Matplotlib
#         fig, ax = plt.subplots(figsize=(10, 8))
#         mid_val = 0 ; elev_min = np.min(corr_matrix) ; elev_max = 1
#         negative_ticks = np.arange(-1, 0.25, 0.25)
#         closest_below = lambda myNumber : min((x for x in negative_ticks if x <= myNumber), key=lambda x: abs(x - myNumber), default=None)
#         elev_min = closest_below(elev_min)
#         norm = matplotlib.colors.TwoSlopeNorm(vmin=elev_min, vcenter=mid_val, vmax=elev_max)
        
#         cax = ax.matshow(corr_matrix, cmap='coolwarm', norm=norm)

#         # Add color bar
#         cbar = fig.colorbar(cax)

#         ticks = np.arange(elev_min, elev_max+0.25, 0.25)
#         cbar.set_ticks(ticks)
#         tick_labels = [f"{tick:.2f}" for tick in ticks]
#         cbar.set_ticklabels(tick_labels)
#         cbar.set_label(f'{correlation_type.capitalize()} Correlation')

#         index_labels = np.arange(2, self.N_orders+2)
#         names_labels = Optical_aberration_names_short[1:self.N_orders + 1]

#         ticks_labels_names = ['top', 'left']
#         ticks_labels_indexes = ['bottom', 'right']

#         ax.set_xticks(np.arange(self.predicted_coeffs.shape[1]))  # Positions
#         ax.set_yticks(np.arange(self.predicted_coeffs.shape[1]))  # Positions

#         ax.set_xticklabels(names_labels if 'bottom' in ticks_labels_names else index_labels, fontsize=8)
#         ax.xaxis.set_ticks_position('bottom')  # Ensure bottom ticks are present
#         ax.set_yticklabels(names_labels if 'left' in ticks_labels_names else index_labels, fontsize=8)
#         ax.yaxis.set_ticks_position('left')  # Ensure bottom ticks are present

#         ax_top = ax.secondary_xaxis('top')
#         ax_top.set_xticks(range(self.N_orders))
#         ax_top.set_xticklabels(names_labels if 'top' in ticks_labels_names \
#             else index_labels, fontsize=8, rotation=60 if 'top' in ticks_labels_names else 0,
#             ha="left" if 'top' in ticks_labels_names else None)

#         ax_right = ax.secondary_yaxis('right')
#         ax_right.set_yticks(range(self.N_orders))
#         ax_right.set_yticklabels(names_labels if 'right' in ticks_labels_names else index_labels, fontsize=8)

#         ax.set_xlabel('True Coefficients', fontsize=12)
#         ax.set_ylabel('Predicted Coefficients', fontsize=12)
#         ax.set_title(f'{correlation_type.capitalize()} Correlation Matrix of Predicted and True Coefficients', pad=20, fontsize=14)

#         # Annotate each cell with the numeric value
#         for i in range(corr_matrix.shape[0]):
#             for j in range(corr_matrix.shape[1]):
#                 ax.text(j, i, f"{corr_matrix[i, j]:.2f}", ha='center', va='center', color='black', fontsize=6)

#         offset = -1.5
#         for group in generate_groups(self.N_orders+1):
#             start, end = group[0], group[-1]
#             start, end = start +offset , end +offset 
#             # Draw horizontal and vertical lines to separate groups
#             ax.axhline(y=start, color='black', linewidth=1)  # Horizontal line
#             ax.axvline(x=start, color='black', linewidth=1)  # Vertical line

#         # # Draw lines for defocus, 1st spherical aberration, and 2nd
#         # for index_n in [4,11,22]:
#         #     start, end = index_n +offset , index_n +offset +1
#         #     # Draw horizontal and vertical lines to separate groups
#         #     ax.axhline(y=start, color='red', linewidth=1,linestyle="--")  # Horizontal line
#         #     ax.axvline(x=start, color='red', linewidth=1,linestyle="--")  # Vertical line
        
#         # Save the plot if required
#         if self.save_plots:
#             # plt.savefig(self.PLOTS_PATH+'EstCorr_'+str(self.noise_level)+"_"+self.save_name, dpi=300, transparent=transparent)
#             plt.savefig(self.PLOTS_PATH+'PearsonCorr_'+self.save_name, dpi=300, transparent=transparent)

            
#         plt.show()

#     def display_predictions_single(self,noll_index=None,excluded_orders = [], amplitude_hist = 0.25,err_type='rmse',savename=None,transparent=False):
#         '''
#         Plots the true vs. predicted coefficients for a given model
#         Shape of x and y should be (n_samples, n_orders) or (n_samples,)
#         For all orders, the colormap will be chosen depending on the Noll Index
#         For a single order, the colormap will be chosen depending on the points density

#         Inputs :
#         - noll_index : Noll index of the order to plot (if None, plot all orders)
#         - excluded_orders : list of orders to exclude from the plot
#         - amplitude_hist : amplitude of the horizontal histogram
#         - err_type : 'std' or 'rms' or 'rmse' or 'sem', value calculated for the error bars of the horizontal histogram (default = 'std' standard deviation, 'sem' = standard error of the mean, 'rms' = root mean square error, 'rmse' = root mean square error)
#         '''

#         # ----------------  FIGURE  ------------------------
#         fig = plt.figure(1, figsize=(18,7))
#         import matplotlib.gridspec as gridspec 
#         from matplotlib.colorbar import Colorbar ; import matplotlib as mpl
#         gs = gridspec.GridSpec(2,2, height_ratios=[1,0.2], width_ratios=[1,0.07])
#         gs.update(left=0.05, right=0.95, bottom=0.08, top=0.93, wspace=0.08, hspace=0.09)

#         true_coeffs, predicted_coeffs = self.labels.cpu().detach().numpy().copy() , self.predicted_coeffs.cpu().detach().numpy().copy()
#         true_coeffs, predicted_coeffs = true_coeffs.T, predicted_coeffs.T

#         cmap = mpl.colormaps['inferno']
#         ax1 = plt.subplot(gs[0,0])
#         # ----------------  SCATTER PLOT  ------------------------
#         for i,index in enumerate([index for index in range(self.N_orders)]):
#             ax1.scatter(true_coeffs[index],predicted_coeffs[index],
#                 s=2,
#                 color=cmap(np.linspace(0, 1, self.N_orders))[index],
#                 alpha=0.2
#                 )
#         plt1 = [0]

#         ax1.plot([0, 1], [0, 1], transform=ax1.transAxes,linestyle='--',color='red')
#         ax1.axhline(0,linestyle='--',color='k',linewidth=1) ; ax1.axvline(0,linestyle='--',color='k',linewidth=1)
#         ax1.plot([0, 1], [0, 1], transform=ax1.transAxes,linestyle='--',color='red')
#         ax1.grid(True)
#         ax1.set_xlim([-1,1]) ; ax1.set_ylim([-1,1])
#         ax1.set_xlabel(r' ') 
#         ax1.set_ylabel(r'Predicted coefficients')
#         ax1.tick_params(axis='both', which='both', length=0)

#         if len(plt1) == 4: # If we have a 2D histogram
#             mappable = plt1[3]
#         else : 
#             mappable = plt1 # If we have a scatter plot


#         norm = mpl.colors.BoundaryNorm(range(self.N_orders+1), cmap.N)
#         mappable = mpl.cm.ScalarMappable(norm=norm, cmap=cmap)
#         labels = [2+i for i in range(self.N_orders)] # Shifted from 0 to 2 because Piston is removed
#         ticks = np.arange(0+0.5,self.N_orders+0.5,1)
#         # ----------------  COLOR BAR  ---------------------------
#         ax2 = plt.subplot(gs[0,1])
#         cb = Colorbar(ax = ax2, mappable = mappable, orientation = 'vertical', ticklocation = 'right',label="Noll Index")
#         cb.set_ticks(ticks=ticks,labels=labels)
        
#         ax1h = plt.subplot(gs[1,0])
#         ax1h.set_xlabel(r'True coefficients')

#         # Set xticks according to the bin size
#         bin_width = 0.1  # Same as the bin width defined in the histogram
#         ax1.set_xticks(np.arange(-1, 1.1, bin_width))  # Set x-ticks based on bin size
#         ax1.set_xticklabels(np.arange(-1, 1.1, bin_width).round(1))  # Set labels for ticks

#         def plot_std_mean_hist(ax,bin_width=0.1):
#             # ----------------  ERROR BAR PLOT  ---------------------
#             num_bins = int(2/bin_width)+1
#             true_vals = true_coeffs
#             predicted_vals = predicted_coeffs
#             bin_edges = np.linspace(-1, 1, num_bins+1)
#             ax.set_xticks(bin_edges)
#             true_bins = np.digitize(true_vals, bin_edges) # shape (n_samples,) with values between 1 and num_bins+1 to make x values match with intervals

#             # Plotting bin separators
#             for edge in bin_edges:
#                 ax.axvline(edge, color='gray', linestyle='--', linewidth=0.7)

#             mean_diffs = np.array([np.mean(predicted_vals[true_bins==i] - true_vals[true_bins==i]) for i in range(1, num_bins+1)])
#             std_diffs = np.array([np.std(predicted_vals[true_bins==i] - true_vals[true_bins==i]) for i in range(1, num_bins+1)])
#             bin_centers = np.linspace(-1+bin_width/2, 1-bin_width/2, num_bins)

#             x_rms = np.array([np.sqrt(np.mean((true_vals[true_bins==i])**2)) for i in range(1, num_bins+1)])
#             x_rmse = np.array([np.sqrt(np.mean((predicted_vals[true_bins==i] - true_vals[true_bins==i])**2)) for i in range(1, num_bins+1)])
#             x_sem = np.array([np.std(true_vals[true_bins==i])/np.sqrt(np.sum(true_bins==i)) for i in range(1, num_bins+1)])

#             # Plot bar plot for mean errors
#             ax.bar(bin_centers, mean_diffs, width=bin_width, alpha=0.5, color='orange', edgecolor='black', label='Mean Error')

#             ax.errorbar(bin_centers, mean_diffs, 
#                         yerr=std_diffs if err_type=='std' else (x_rms if err_type=='rms' else (x_rmse if err_type=='rmse' else x_sem)), 
#                         fmt='o', 
#                         ecolor='red', elinewidth=2, capsize=1, 
#                         label='Mean & Std' if err_type=='std' else \
#                             ('Mean & RMS' if err_type=='rms' else \
#                             ('Mean & RMSE' if err_type=='rmse' else 'Mean & SEM')),
#                         )                  
        
#             ax.axhline(0, color='k', linestyle='--')
#             ax.fill_between(bin_centers,mean_diffs-std_diffs, mean_diffs+std_diffs,alpha=0.3,
#                             label=u"Mean \u00B1 STD",
#                             )
#             # ax1t.legend(loc='upper right')
#             ax.set_ylabel(r'Prediction error')
#             ax.set_xlim(-1,1)
#             # ax.set_ylim(-amplitude_hist,amplitude_hist)
#             yabs_max = abs(max(ax.get_ylim(), key=abs))
#             ax.set_ylim(ymin=-yabs_max, ymax=yabs_max)  
#             ax.grid(True)
#             ax.set_xticklabels([])
#             ax.legend(bbox_to_anchor=(1.01, 0.95))

#         plot_std_mean_hist(ax1h,bin_width=bin_width)

#         # title = 'Comparison of true and predicted coefficients'
#         # ax1.set_title(title+f' (N = {noll_index}, {Optical_aberration_names_short[noll_index-1]})' if not multi_order else title+' (all orders)',
#         #             #   fontsize=14
#         #               )
#         plt.subplots_adjust(wspace=0.2,hspace=0.4)
#         # plt.savefig(savename+'.png',dpi=300) if savename!= None else None
#         if self.save_plots:
#                 plt.savefig(self.PLOTS_PATH+'PredAll_'+self.save_name, dpi=300, transparent=transparent)
#         plt.show()

#     def display_predictions_radial(self, wfe_budget,transparent=False):
#         # fraction = 100
#         # true_coeffs_fraction = self.labels[:fraction]
#         # predicted_coeffs_fraction = self.predicted_coeffs[:fraction]
#         true_coeffs_fraction = self.labels[:]
#         predicted_coeffs_fraction = self.predicted_coeffs[:]

#         GROUPS = generate_groups(self.N_orders+1)
#         fig,axes = plt.subplots(2,3,figsize=(20, 6))
#         plt.subplots_adjust(hspace=0.3)
#         axes = axes.flatten()
#         for index,radial_order in enumerate([0,2,4,1,3,5]):
#         # for index,subgroup in enumerate(GROUPS):
#             ax = axes[index]
#             subgroup = GROUPS[radial_order]
#             ims = ax.hexbin(true_coeffs_fraction[:,subgroup[0]-1:subgroup[-1]], predicted_coeffs_fraction[:,subgroup[0]-1:subgroup[-1]], gridsize=30, cmap='Blues')
#             plt.colorbar(ims,ax=ax,label='Count in bin' if (index+1)%3==0 else None)
#             # ax.plot([-1, 1], [-1, 1], 'r--', label='y=x')
#             max_amp = wfe_budget[subgroup[0]:subgroup[-1]][0]/100
#             ax.plot([-max_amp, max_amp], [-max_amp, max_amp], 'r--', label='y=x')
#             ax.axhline(0, color='black',linewidth=0.5)
#             if index>2: 
#                 ax.set_xlabel('True Coefficients')
#             if index%3==0: 
#                 ylabel = r"Predictions for ""\n"
#                 ylabel += r" odd radial orders" if index==0 else r" even radial orders"
#                 ax.set_ylabel(ylabel)
#             ax.set_title(r'$n=%s$' %(radial_order+1))
#             ax.legend()
#             max_value = wfe_budget[subgroup[0]:subgroup[-1]][0]/100
#             ax.set_xlim(-max_value,max_value)
#             ax.set_ylim(-max_value,max_value)
#         plt.suptitle('Hexbin Plot of True vs. Predicted Coefficients for each radial order')
#         if self.save_plots:
#             plt.savefig(self.PLOTS_PATH+'PredRadial_'+self.save_name, dpi=300, transparent=transparent)
#         plt.show()
        
#     def plot_all(self):
#         # Run all methods to plot the results
#         list_methods = [method for method in dir(self) if callable(getattr(self, method)) and method.startswith('plot_')]
#         for method in list_methods:
#             getattr(self, method)()