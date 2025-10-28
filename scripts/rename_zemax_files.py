#!/usr/bin/env python3
"""
Script to rename Zemax PSF files to match the rounded wavelength format used in train_all.py
"""

import os
import numpy as np
import shutil
from pathlib import Path

def get_rounded_wavelength_mapping():
    """
    Create mapping from original wavelengths to rounded wavelengths
    using the same logic as train_all.py
    """
    # Original sources array from train_all.py
    sources_array = np.array([
        1.5513, 1.6058, 1.6604, 1.7149, 1.7695, 1.824, 1.8786, 1.9332, 1.9877,
        1.1918, 1.2355, 1.2792, 1.3228, 1.3665, 1.4102, 1.4538, 1.4975, 1.5412,
        0.9653, 0.994, 1.0227, 1.0513, 1.08, 1.1087, 1.1373, 1.166, 1.1947
    ]) * 1e-6
    
    # Create mapping: original_wavelength_nm -> rounded_wavelength_nm
    wavelength_mapping = {}
    
    for source_microns in sources_array:
        # Convert to nanometers (original format)
        original_nm = int(source_microns * 1e9)
        
        # Apply the rounding logic from train_all.py
        rounded_nm = str(int(round(source_microns * 1e9)))
        
        wavelength_mapping[original_nm] = rounded_nm
    
    # Special case: if a file was created with the rounded value directly
    # (e.g., PSF_Y_W994nm.hdf5 from 0.994μm that rounds to 994)
    # we need to map it to itself
    for source_microns in sources_array:
        rounded_nm_int = int(round(source_microns * 1e9))
        rounded_nm_str = str(rounded_nm_int)
        if rounded_nm_int not in wavelength_mapping:
            wavelength_mapping[rounded_nm_int] = rounded_nm_str
        
    return wavelength_mapping

def check_permissions(zemax_dir):
    """
    Check if we have the necessary permissions to rename files in the directory
    """
    zemax_path = Path(zemax_dir)
    
    if not zemax_path.exists():
        return False, f"Directory {zemax_dir} does not exist"
    
    # Check directory write permission
    if not os.access(zemax_path, os.W_OK):
        return False, f"No write permission to directory {zemax_dir}"
    
    # Check if we can read the directory
    if not os.access(zemax_path, os.R_OK):
        return False, f"No read permission to directory {zemax_dir}"
    
    # Check permissions on existing PSF files
    psf_files = list(zemax_path.glob("PSF_*.hdf5"))
    
    for file_path in psf_files[:3]:  # Check first 3 files as a sample
        if not os.access(file_path, os.W_OK):
            return False, f"No write permission to file {file_path.name} (check all files in directory)"
    
    return True, "All permissions look good"

def rename_zemax_files(zemax_dir="/mnt/cppm_fs_dispers/data/zemax/", dry_run=True, copy_mode=False, output_dir=None):
    """
    Rename files in the zemax directory to use rounded wavelengths
    
    Parameters:
    -----------
    zemax_dir : str
        Path to the zemax directory
    dry_run : bool
        If True, only print what would be renamed without actually renaming
    copy_mode : bool
        If True, copy files to output_dir with new names instead of renaming in place
    output_dir : str
        Directory to copy renamed files to (required if copy_mode=True)
    """
    
    zemax_path = Path(zemax_dir)
    if not zemax_path.exists():
        print(f"Error: Directory {zemax_dir} does not exist")
        return
    
    # Handle copy mode
    if copy_mode:
        if output_dir is None:
            output_dir = zemax_dir + "_renamed"
            print(f"No output directory specified, using: {output_dir}")
        
        output_path = Path(output_dir)
        if not dry_run:
            output_path.mkdir(parents=True, exist_ok=True)
            print(f"✓ Created output directory: {output_dir}")
    
    # Check permissions if not in dry run mode and not using copy mode
    if not dry_run and not copy_mode:
        perm_ok, perm_msg = check_permissions(zemax_dir)
        if not perm_ok:
            print(f"Permission Error: {perm_msg}")
            print("Suggestions:")
            print(f"  1. Run with sudo: sudo python3 {os.path.basename(__file__)} --execute")
            print(f"  2. Change file ownership: sudo chown -R $USER:$USER {zemax_dir}")
            print(f"  3. Change file permissions: sudo chmod -R u+w {zemax_dir}")
            print(f"  4. Use copy mode: python3 {os.path.basename(__file__)} --execute --copy --output-dir /path/to/new/directory")
            return
        else:
            print(f"✓ {perm_msg}")
    
    # Get wavelength mapping
    wavelength_mapping = get_rounded_wavelength_mapping()
    
    # Create reverse mapping to check if files are already correctly named
    rounded_wavelengths = set(wavelength_mapping.values())
    
    print("Wavelength mapping (original -> rounded):")
    for orig, rounded in sorted(wavelength_mapping.items()):
        print(f"  {orig}nm -> {rounded}nm")
    print()
    
    # Find all PSF files in the directory
    psf_files = list(zemax_path.glob("PSF_*.hdf5"))
    
    if not psf_files:
        print("No PSF files found in the directory")
        return
    
    print(f"Found {len(psf_files)} PSF files to process:")
    
    renamed_count = 0
    error_count = 0
    already_correct_count = 0
    
    for file_path in psf_files:
        try:
            filename = file_path.name
            print(f"\nProcessing: {filename}")
            
            # Extract current wavelength from filename
            # Format: PSF_X_W1234nm.hdf5
            parts = filename.split('_')
            if len(parts) >= 3 and parts[2].startswith('W') and parts[2].endswith('nm.hdf5'):
                wavelength_part = parts[2]  # e.g., "W1234nm.hdf5"
                current_wl_str = wavelength_part[1:-7]  # Remove 'W' and 'nm.hdf5'
                current_wl = int(current_wl_str)
                
                # Check if the current wavelength is already in the correct rounded format
                if current_wl_str in rounded_wavelengths:
                    if copy_mode:
                        # Copy file with original name since it's already correct
                        new_file_path = output_path / filename
                        print(f"  Copy (already correct): {filename}")
                        if not dry_run:
                            if not new_file_path.exists():
                                try:
                                    shutil.copy2(file_path, new_file_path)
                                    print(f"  ✓ Copied successfully")
                                except Exception as e:
                                    print(f"  Error copying: {e}")
                                    error_count += 1
                            else:
                                print(f"  File already exists in output directory")
                        else:
                            print(f"  (dry run - would copy)")
                    else:
                        print(f"  Already correctly named (rounded format)")
                    already_correct_count += 1
                    continue
                
                # Check if we have a mapping for this wavelength
                if current_wl in wavelength_mapping:
                    rounded_wl = wavelength_mapping[current_wl]
                    
                    # Create new filename
                    new_filename = f"{parts[0]}_{parts[1]}_W{rounded_wl}nm.hdf5"
                    new_file_path = file_path.parent / new_filename
                    
                    if current_wl_str != rounded_wl:
                        if copy_mode:
                            new_file_path = output_path / new_filename
                            print(f"  Copy: {filename} -> {output_dir}/{new_filename}")
                        else:
                            new_file_path = file_path.parent / new_filename
                            print(f"  Rename: {filename} -> {new_filename}")
                        
                        if not dry_run:
                            if new_file_path.exists():
                                print(f"  Warning: Target file {new_filename} already exists, skipping")
                                error_count += 1
                                continue
                            
                            try:
                                if copy_mode:
                                    # Copy the file with new name
                                    shutil.copy2(file_path, new_file_path)
                                    print(f"  ✓ Copied successfully")
                                else:
                                    # Check write permissions before attempting rename
                                    if not os.access(file_path.parent, os.W_OK):
                                        print(f"  Error: No write permission to directory {file_path.parent}")
                                        error_count += 1
                                        continue
                                    
                                    if not os.access(file_path, os.W_OK):
                                        print(f"  Error: No write permission to file {file_path}")
                                        error_count += 1
                                        continue
                                    
                                    # Perform the rename
                                    file_path.rename(new_file_path)
                                    print(f"  ✓ Renamed successfully")
                                
                            except PermissionError as pe:
                                print(f"  Error: Permission denied - {pe}")
                                print(f"  Hint: Try using copy mode or check permissions")
                                error_count += 1
                                continue
                            except OSError as oe:
                                print(f"  Error: OS error during {'copy' if copy_mode else 'rename'} - {oe}")
                                error_count += 1
                                continue
                        else:
                            action = "would copy" if copy_mode else "would rename"
                            print(f"  (dry run - {action})")
                            
                        renamed_count += 1
                    else:
                        print(f"  No change needed (already rounded)")
                        already_correct_count += 1
                else:
                    print(f"  Warning: No mapping found for wavelength {current_wl}nm")
                    error_count += 1
            else:
                print(f"  Warning: Could not parse wavelength from filename: {filename}")
                error_count += 1
                
        except Exception as e:
            print(f"  Error processing {file_path.name}: {e}")
            error_count += 1
    
    action_word = "copied" if copy_mode else "renamed"
    print(f"\nSummary:")
    print(f"  Files processed: {len(psf_files)}")
    print(f"  Files already correctly named: {already_correct_count}")
    print(f"  Files {'would be ' if dry_run else ''}{action_word}: {renamed_count}")
    print(f"  Errors/Warnings: {error_count}")
    
    if copy_mode and not dry_run:
        print(f"  Output directory: {output_dir}")
    
    if dry_run and renamed_count > 0:
        action = "copy" if copy_mode else "rename"
        print(f"\nThis was a dry run. To actually {action} files, run with --execute")
    elif renamed_count == 0 and already_correct_count > 0 and not copy_mode:
        print(f"\nAll files are already correctly named - no action needed!")
    elif copy_mode and not dry_run:
        print(f"\nFiles have been copied to {output_dir} with corrected names!")

def verify_renamed_files(zemax_dir="/mnt/cppm_fs_dispers/data/zemax/"):
    """
    Verify that the renamed files match the expected wavelengths from train_all.py
    """
    zemax_path = Path(zemax_dir)
    wavelength_mapping = get_rounded_wavelength_mapping()
    expected_wavelengths = set(wavelength_mapping.values())
    
    print("Verification: Checking renamed files...")
    
    psf_files = list(zemax_path.glob("PSF_*.hdf5"))
    found_wavelengths = set()
    
    for file_path in psf_files:
        filename = file_path.name
        parts = filename.split('_')
        if len(parts) >= 3 and parts[2].startswith('W') and parts[2].endswith('nm.hdf5'):
            wavelength_part = parts[2]
            wl_str = wavelength_part[1:-7]  # Remove 'W' and 'nm.hdf5'
            found_wavelengths.add(wl_str)
    
    print(f"Expected wavelengths: {sorted(expected_wavelengths)}")
    print(f"Found wavelengths: {sorted(found_wavelengths)}")
    
    missing = expected_wavelengths - found_wavelengths
    extra = found_wavelengths - expected_wavelengths
    
    if missing:
        print(f"Missing wavelengths: {sorted(missing)}")
    if extra:
        print(f"Extra wavelengths: {sorted(extra)}")
    
    if not missing and not extra:
        print("✓ All expected wavelengths are present and no extra files found")

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Rename Zemax PSF files to use rounded wavelengths")
    parser.add_argument("--zemax-dir", default="/mnt/cppm_fs_dispers/data/zemax/", 
                       help="Path to zemax directory")
    parser.add_argument("--dry-run", action="store_true", default=True,
                       help="Only show what would be renamed (default)")
    parser.add_argument("--execute", action="store_true", 
                       help="Actually perform the renaming")
    parser.add_argument("--copy", action="store_true",
                       help="Copy files to new directory instead of renaming in place")
    parser.add_argument("--output-dir", 
                       help="Output directory for copied files (default: {zemax_dir}_renamed)")
    parser.add_argument("--verify", action="store_true",
                       help="Verify renamed files after operation")
    
    args = parser.parse_args()
    
    # Determine if this is a dry run
    dry_run = not args.execute
    
    if dry_run:
        print("=== DRY RUN MODE - No files will be actually renamed/copied ===")
    else:
        mode = "COPY" if args.copy else "RENAME"
        print(f"=== EXECUTE MODE - Files will be {mode.lower()}d ===")
    
    # Perform the renaming
    rename_zemax_files(args.zemax_dir, dry_run=dry_run, copy_mode=args.copy, output_dir=args.output_dir)
    
    # Verify if requested
    if args.verify:
        print("\n" + "="*60)
        verify_dir = args.output_dir if args.copy and args.output_dir else args.zemax_dir
        verify_renamed_files(verify_dir)
