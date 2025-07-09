import os
import argparse
import h5py
import numpy as np
from astropy.io import fits
from collections import defaultdict
from pathlib import Path


def bin_image(image, bin_size):
    if bin_size is None or bin_size <= 1:
        return image
    shape = (image.shape[0] // bin_size, bin_size,
             image.shape[1] // bin_size, bin_size)
    binned = image[:shape[0]*bin_size, :shape[2]*bin_size].reshape(shape).sum(axis=(1, 3))
    return binned


def crop_image(image, crop_size, center=None):
    if crop_size is None:
        return image
    h, w = image.shape
    if center is None:
        center = (h // 2, w // 2)
    y, x = center
    half = crop_size // 2
    return image[y - half:y + half, x - half:x + half]


def extract_band(filename):
    if '_Y_' in filename:
        return 'Y'
    elif '_J_' in filename:
        return 'J'
    elif '_H_' in filename:
        return 'H'
    else:
        return 'UNKNOWN'


def convert_fits_files(fits_files, output_dir, crop_size=None, crop_center=None, bin_size=None):
    grouped_by_wavelength = defaultdict(list)

    for fits_file in fits_files:
        with fits.open(fits_file) as hdul:
            band = extract_band(fits_file)
            for ext in hdul[1:]:
                hdr = ext.header
                img = ext.data.astype(np.float64)
                # Optional crop and bin
                img_cropped = crop_image(img, crop_size, crop_center)
                img_binned = bin_image(img_cropped, bin_size)

                wl = hdr.get('WAVELEN')
                key = (band, wl)

                grouped_by_wavelength[key].append({
                    'image_oversampled': img_cropped,
                    'image_binned': img_binned,
                    'metadata': {
                        'SCS_POS': hdr.get('SCS_POS', 'UNKNOWN'),
                        'ALGOR': hdr.get('ALGOR', 'UNKNOWN'),
                        'FIELD1': hdr.get('FIELD1', np.nan),
                        'FIELD2': hdr.get('FIELD2', np.nan),
                        'STREHL': hdr.get('STREHL', np.nan),
                        'CRVAL1': hdr.get('CRVAL1', np.nan),
                        'CRVAL2': hdr.get('CRVAL2', np.nan),
                        'CNTROID1': hdr.get('CNTROID1', np.nan),
                        'CNTROID2': hdr.get('CNTROID2', np.nan)
                    }
                })

    os.makedirs(output_dir, exist_ok=True)

    for (band, wavelength), entries in grouped_by_wavelength.items():
        fname = f"PSF_{band}_W{int(wavelength*1000)}nm.hdf5"
        fpath = Path(output_dir) / fname

        with h5py.File(fpath, 'w') as f:
            f.create_dataset('DATA/all_psfs', data=np.array([e['image_binned'] for e in entries]))
            f.create_dataset('DATA/all_psfs_oversamp', data=np.array([e['image_oversampled'] for e in entries]))

            meta = f.create_group('METADATA')
            meta.create_dataset('wavelength', data=wavelength)
            meta.create_dataset('n_psfs', data=len(entries))
            meta.create_dataset('size_psf', data=entries[0]['image_binned'].shape[0])
            meta.create_dataset('psf_positions', data=np.array([e['metadata']['SCS_POS'] for e in entries], dtype='S'))

            # Optional: add more metadata fields here as needed
        print(f"Written {fpath} with {len(entries)} PSFs")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--fits-files', nargs='+', required=True, help='List of FITS files to convert')
    parser.add_argument('--output-dir', required=True, help='Output directory for HDF5 files')
    parser.add_argument('--crop-size', type=int, default=None, help='Crop size in pixels (square)')
    parser.add_argument('--crop-center', type=int, nargs=2, default=None, help='Crop center (y x)')
    parser.add_argument('--bin-size', type=int, default=None, help='Bin size (e.g., 6)')
    args = parser.parse_args()

    convert_fits_files(
        fits_files=args.fits_files,
        output_dir=args.output_dir,
        crop_size=args.crop_size,
        crop_center=tuple(args.crop_center) if args.crop_center else None,
        bin_size=args.bin_size
    )
