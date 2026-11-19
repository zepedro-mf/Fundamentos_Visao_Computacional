"""
Global initialization of io package.
"""
__authors__ = "Carlos A. Silva"
__copyright__ = "Copyright 2013-2014, University of Minho"
__credits__ = ["Carlos A. Silva"]
__license__ = "Any use is forbidden"
__maintainer__ = "Carlos A. Silva"


# ===== --------------------------
import gzip
import io
import warnings
import numpy as np
import nibabel as nib

# Módulos opcionais (importados defensivamente para não bloquear ficheiros .nii/.nii.gz)
try:
    import joblib
except ImportError:
    joblib = None

try:
    import imageio
except ImportError:
    imageio = None

try:
    import cv2
except ImportError:
    cv2 = None

try:
    import scipy.io as sio
except ImportError:
    sio = None

try:
    from PIL import Image
except ImportError:
    Image = None

__all__ = [
    "load",
    "dump",
]


# ===== ------------------------------
def load(fname, as_npy=True, affine=False, header=False, channel=None,
         normalize=False):
    """
    Load image file. Analyse filename extension to load the image. Current
    supported types are {'gif', 'nii', 'nii.gz', 'npy', 'png', 'tif'}

    Parameters
    ----------
    fname: python string.
        full filename.
    as_npy: bool.
        Convert the object to a numpy array.
    channel: int
        Primary use in color images.
    normalize: Bool
        Normalize by the maximum value in the array.

    Returns
    -------
    image: numpy array.
    """
    split = fname.split('.')
    ext = split[-1]
    ext2 = '.'.join((split[-2], ext))
    if header:
        affine = True

    if ext == 'gif':
        with warnings.catch_warnings(), Image.open(fname) as image:
            warnings.simplefilter("ignore")
            rgb = np.asarray(image.convert("RGB"))
            if np.array_equal(rgb[..., 0], rgb[..., 1]) and np.array_equal(
                rgb[..., 1], rgb[..., 2]
            ):
                data = rgb[..., 0]
            else:
                data = rgb
    elif ext in {'png', 'ppm', 'jpg'}:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            data = imageio.imread(fname)
        if not isinstance(data, np.ndarray):
            data = np.asarray(data)
    elif ext in {'tif'}:
        with warnings.catch_warnings():
            data = cv2.imread(fname)
            data = cv2.cvtColor(data, cv2.COLOR_BGR2RGB) # type: ignore
            data = np.asarray(data)
        if not isinstance(data, np.ndarray):
            data = np.asarray(data)
    elif ext2 in {'ppm.gz', 'gif.gz', 'png.gz', 'tif.gz'}:
        gz_file = gzip.open(fname, 'rb')
        
        if ext2 == 'ppm.gz':
            file_content = gz_file.read()
            assert isinstance(file_content, bytes)  # Assure type checker this is bytes
            buffer = io.BytesIO(file_content)
            data = np.asarray(Image.open(buffer))
            if not isinstance(data, np.ndarray):
                data = np.asarray(data)
        else:
            data = imageio.imread(gz_file)
        gz_file.close()
    elif ext == 'nii' or ext2 == 'nii.gz':
        # Use typing.cast to help the type checker
        data = nib.load(fname) # type: ignore
        
        # Use runtime checking instead of type checking
        if hasattr(data, 'get_fdata') and callable(getattr(data, 'get_fdata')):
            if affine:
                affine_info = data.affine  # type: ignore
            if header:
                header_info = data.header  # type: ignore
                header_info.set_data_dtype(np.uint8)  # type: ignore
            if as_npy:
                # Use getattr to avoid attribute access errors
                get_data_func = getattr(data, 'get_fdata')
                array_data = get_data_func()
                data = np.asarray(array_data, dtype=np.float32, order='C')
        else:
            # Generic fallback for other image types
            if affine:
                affine_info = data.affine  # type: ignore
            if header:
                header_info = data.header  # type: ignore
            if as_npy:
                # Try to get data in the most compatible way
                try:
                    # Try get_fdata first (newer nibabel)
                    if hasattr(data, 'get_fdata'):
                        array_data = data.get_fdata()  # type: ignore
                    else:
                        # Fall back to get_data (older nibabel)
                        array_data = data.get_data()  # type: ignore
                    data = np.asarray(array_data, dtype=np.float32, order='C')
                except Exception as e:
                    raise TypeError(f"Could not extract data from NIfTI image: {e}")
    elif ext in {'npy', 'pkl'}:
        data = joblib.load(fname)
    elif ext in {'mat'}:
        data = sio.loadmat(fname)
    else:
        raise ValueError("Unsupported image file extension '{ext}'"
                         .format(ext=ext))
    
    if not isinstance(data, np.ndarray):
        data = np.asarray(data)

    if channel is not None:
        if len(data.shape) == 3 and channel < data.shape[2]:
            data = data[:, :, channel]
        else:
            raise ValueError("Channel should be only used for color images")

    if normalize:
        amax = data.max()
        amax = amax if amax > 0 else -amax
        data = data / amax

    if header:
        return data, affine_info, header_info

    if affine:
        return data, affine_info

    return data


# === ---------------------------------
def dump(obj, full_name, affine=None, header=None, compress=3):
    """
    Load image file. Analyse filename extension to load the image. Current
    supported types are {'gif', 'nii', 'nii.gz', 'npy', 'png', 'tif'}

    Parameters
    ----------
    fname: python string.
        full filename.
    convert_to_numpy: bool.
        Convert the object to a numpy array.
    channel: int
        Primary use in color images.

    Returns
    -------
    image: numpy array.
    """
    ext = full_name.split('.')[-1]

    assert isinstance(obj, np.ndarray), \
        "Object should be a numpy array, but got {type}".format(type=type(obj))

    if ext in {'gif', 'png', 'tif', 'ppm'}:
        imageio.imwrite(full_name, obj)
    elif ext in {'nii', 'gz'}:
        if affine is None:
            default_affine = np.eye(4)
            vol = nib.Nifti1Image(obj, default_affine)  # type: ignore
            nib.save(vol, full_name)                    # type: ignore
        elif header is None:
            nib.save(nib.Nifti1Image(obj, affine), full_name)  # type: ignore
        else:
            nib.save(nib.Nifti1Image(obj, affine, header), full_name)  # type: ignore
    elif ext in {'npy', 'pkl'}:
        joblib.dump(obj, full_name, compress=compress)
    else:
        raise ValueError("Unsupported image file extension '{ext}'"
                         .format(ext=ext))

