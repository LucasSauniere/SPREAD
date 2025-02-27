
import os ; import sys

# Define configurations
configurations = [
    # (False, False),(True, False),(True, True)
    (True, False),(True, True)
]

try:
    # Loop over optics versions and configurations
    for optics_version in [f"1_{i}" for i in range(0, 8)]:
    # for optics_version in ["1_3"]:
        for use_absolution, full_absolution_even in configurations:
            for wl in ["200","400","600","800","1000"]:
                print("\n=====================================================================================================")
                print(f"Running with optics_version={optics_version}, use_absolution={use_absolution}, full_absolution_even={full_absolution_even}, wavelength={wl}")
                result = os.system(f"python3 spread/1_Train_all.py {use_absolution} {full_absolution_even} {optics_version} {wl}")

                # Optional: Check if the subprocess terminated unsuccessfully
                if result != 0:
                    print(f"Error occurred during execution for optics_version={optics_version}, use_absolution={use_absolution}, full_absolution_even={full_absolution_even}, wavelength={wl}. Exiting.")
                    sys.exit(1)

except KeyboardInterrupt:
    print("\nExecution interrupted by user. Exiting...")
    sys.exit(0)