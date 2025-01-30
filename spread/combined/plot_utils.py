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