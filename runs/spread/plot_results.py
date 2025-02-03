import os
import glob
import json
import numpy as np
import matplotlib.pyplot as plt

# Define the configurations (order matters for plotting)
configurations = [
    (False, False),
    (True, False),
    (True, True),
]
# Construct configuration keys as strings: "False_False", "True_False", "True_True"
config_keys = [f"{cfg[0]}_{cfg[1]}" for cfg in configurations]
colors = ['yellow', 'orange', 'red']  # one color per configuration

# Read all JSON files in the results folder
result_files = glob.glob(os.path.join("results", "result_*.json"))

# Create a nested structure:
# results[wavelength][config_key][optics_version] = final_val_loss
results = {}
for file in sorted(result_files):
    with open(file, 'r') as f:
        r = json.load(f)
    wl = r['wavelength']
    ov = r['optics_version']
    config_key = f"{r['use_absolution']}_{r['full_absolution_even']}"
    if wl not in results:
        # Initialize for all configuration keys
        results[wl] = {key: {} for key in config_keys}
    results[wl][config_key][ov] = r['final_val_loss']

# Define the optics_versions and sort them by index (e.g., "1_0", "1_1", ..., "1_7")
optics_versions = [f"1_{i}" for i in range(8)]
def optics_sort_key(ov_str):
    return int(ov_str.split('_')[1])
optics_versions = sorted(optics_versions, key=optics_sort_key)

# Prepare angles for the polar plots: one angle per optics_version
num_optics = len(optics_versions)
angles = np.linspace(0, 2 * np.pi, num_optics, endpoint=False).tolist()
angles += angles[:1]  # Close the circle

# Create a figure with one row (5 columns) for the five wavelengths
wavelengths = sorted(results.keys(), key=lambda x: int(x))
fig, axes = plt.subplots(1, 5, subplot_kw={'projection': 'polar'}, figsize=(20, 4))

for ax, wl in zip(axes, wavelengths):
    # Plot a curve for each configuration
    for cfg_key, color in zip(config_keys, colors):
        metric_list = []
        for ov in optics_versions:
            metric = results[wl][cfg_key].get(ov, np.nan)  # Use np.nan if a point is missing
            metric_list.append(metric)
        metric_array = np.array(metric_list)
        # Append the first metric to close the curve
        metric_array = np.concatenate([metric_array, metric_array[0:1]])
        ax.plot(angles, metric_array, label=cfg_key, color=color, linewidth=2, alpha=0.8)
        ax.fill(angles, metric_array, color=color, alpha=0.2)

    # Set angle ticks to represent optics_versions 
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(optics_versions)
    ax.set_title(f"Wavelength: {wl}")

# Add a common legend outside the subplots
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc='upper right', bbox_to_anchor=(1.08, 0.95))
plt.tight_layout()
plt.savefig("/renoir/sauniere/Desktop/Thesis/Modules/spread/data/plots/Polar_Plots_Classification.png", dpi=300,
            # bbox_inches='tight',
            # pad_inches=0.1
            )
plt.show()