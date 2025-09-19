

import os
import sys
import cv2
import glob
import torch
import numpy as np
import random
import argparse
import math
from pathlib import Path
import hashlib
import time

try:
    from tqdm import tqdm
except ImportError:
    tqdm = None  # Fallback if tqdm not installed

# Add Real-ESRGAN to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'Real-ESRGAN'))

try:
    from basicsr.data.degradations import (
        random_add_gaussian_noise_pt, 
        random_add_poisson_noise_pt,
        circular_lowpass_kernel,
        random_mixed_kernels
    )
    from basicsr.utils import DiffJPEG
    from basicsr.utils.img_process_util import filter2D
    import torch.nn.functional as F
except ImportError as e:
    print(f"Error importing BasicSR modules: {e}")
    print("Please install BasicSR: pip install basicsr")
    sys.exit(1)


def set_seed(seed: int, deterministic: bool = True):
    """Seed Python, NumPy, and PyTorch for reproducible runs.

    Args:
        seed: Base integer seed.
        deterministic: If True, enforce deterministic Torch backends when possible.
    """
    if seed is None:
        return
    # Python hashing & RNGs
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    # NumPy
    np.random.seed(seed)
    # Torch CPU/GPU
    try:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
        # Backend determinism (may reduce performance)
        if deterministic:
            try:
                if deterministic:
                    torch.use_deterministic_algorithms(True)
            except Exception:
                pass
            try:
                torch.backends.cudnn.deterministic = True
                torch.backends.cudnn.benchmark = False
            except Exception:
                pass
    except Exception:
        # In case torch isn't fully available, ignore
        pass


# ---------------- Logging Utilities ---------------- #
LOG_FILE_HANDLE = None
QUIET = False

def log(msg: str, force: bool = False):
    """Unified logging to stdout and optional file.

    Args:
        msg: Message to log.
        force: If True, output even if QUIET.
    """
    global LOG_FILE_HANDLE, QUIET
    if (not QUIET) or force:
        print(msg, flush=True)
    if LOG_FILE_HANDLE is not None:
        LOG_FILE_HANDLE.write(msg + "\n")
        LOG_FILE_HANDLE.flush()


class RealESRGANDegradation:
    """Real-ESRGAN style image degradation."""
    
    def __init__(self, device='cuda' if torch.cuda.is_available() else 'cpu'):
        self.device = device
        
        # Degradation parameters (from train_realesrgan_x4plus.yml)
        self.scale = 4
        
        # First degradation
        self.resize_prob = [0.2, 0.7, 0.1]  # up, down, keep
        self.resize_range = [0.15, 1.5]
        self.gaussian_noise_prob = 0.5
        self.noise_range = [1, 30]
        self.poisson_scale_range = [0.05, 3]
        self.gray_noise_prob = 0.4
        self.jpeg_range = [30, 95]
        
        # Second degradation
        self.second_blur_prob = 0.8
        self.resize_prob2 = [0.3, 0.4, 0.3]  # up, down, keep
        self.resize_range2 = [0.3, 1.2]
        self.gaussian_noise_prob2 = 0.5
        self.noise_range2 = [1, 25]
        self.poisson_scale_range2 = [0.05, 2.5]
        self.gray_noise_prob2 = 0.4
        self.jpeg_range2 = [30, 95]
        
        # Blur kernel settings
        self.blur_kernel_size = 21
        self.kernel_list = ['iso', 'aniso', 'generalized_iso', 'generalized_aniso', 'plateau_iso', 'plateau_aniso']
        self.kernel_prob = [0.45, 0.25, 0.12, 0.03, 0.12, 0.03]
        self.sinc_prob = 0.1
        self.blur_sigma = [0.2, 3]
        self.betag_range = [0.5, 4]
        self.betap_range = [1, 2]
        
        self.blur_kernel_size2 = 21
        self.kernel_list2 = ['iso', 'aniso', 'generalized_iso', 'generalized_aniso', 'plateau_iso', 'plateau_aniso']
        self.kernel_prob2 = [0.45, 0.25, 0.12, 0.03, 0.12, 0.03]
        self.sinc_prob2 = 0.1
        self.blur_sigma2 = [0.2, 1.5]
        self.betag_range2 = [0.5, 4]
        self.betap_range2 = [1, 2]
        
        self.final_sinc_prob = 0.8
        self.kernel_range = [2 * v + 1 for v in range(3, 11)]  # kernel size ranges from 7 to 21
        
        # JPEG compression
        self.jpeger = DiffJPEG(differentiable=False).to(self.device)
        self.jpeg_passes = 1  # number of recompression passes per JPEG step
        
        # Pulse tensor for no-blur effect
        self.pulse_tensor = torch.zeros(21, 21).float().to(self.device)
        self.pulse_tensor[10, 10] = 1

    def _compress_with_jpeg(self, tensor, q_range):
        """Apply one or more JPEG recompression passes using DiffJPEG."""
        out = tensor
        for _ in range(max(1, self.jpeg_passes)):
            jpeg_p = out.new_zeros(out.size(0)).uniform_(*q_range)
            out = torch.clamp(out, 0, 1)
            out = self.jpeger(out, quality=jpeg_p)
        return out
    
    def generate_kernel(self, kernel_list, kernel_prob, blur_sigma, betag_range, betap_range, sinc_prob):
        """Generate a blur kernel."""
        kernel_size = random.choice(self.kernel_range)
        
        if np.random.uniform() < sinc_prob:
            # Sinc filter
            if kernel_size < 13:
                omega_c = np.random.uniform(np.pi / 3, np.pi)
            else:
                omega_c = np.random.uniform(np.pi / 5, np.pi)
            kernel = circular_lowpass_kernel(omega_c, kernel_size, pad_to=False)
        else:
            # Mixed kernels
            kernel = random_mixed_kernels(
                kernel_list,
                kernel_prob,
                kernel_size,
                blur_sigma,
                blur_sigma, [-math.pi, math.pi],
                betag_range,
                betap_range,
                noise_range=None)
        
        # Pad kernel to 21x21
        pad_size = (21 - kernel_size) // 2
        kernel = np.pad(kernel, ((pad_size, pad_size), (pad_size, pad_size)))
        
        return torch.FloatTensor(kernel).to(self.device)
    
    def generate_sinc_kernel(self):
        """Generate final sinc kernel."""
        if np.random.uniform() < self.final_sinc_prob:
            kernel_size = random.choice(self.kernel_range)
            omega_c = np.random.uniform(np.pi / 3, np.pi)
            sinc_kernel = circular_lowpass_kernel(omega_c, kernel_size, pad_to=21)
            return torch.FloatTensor(sinc_kernel).to(self.device)
        else:
            return self.pulse_tensor
    
    def apply_degradation(self, img_tensor):
        """Apply Real-ESRGAN degradation to image tensor."""
        # img_tensor: (1, C, H, W) in [0, 1]
        
        ori_h, ori_w = img_tensor.size()[2:4]
        
        # Generate kernels
        kernel1 = self.generate_kernel(
            self.kernel_list, self.kernel_prob, self.blur_sigma,
            self.betag_range, self.betap_range, self.sinc_prob
        )
        kernel2 = self.generate_kernel(
            self.kernel_list2, self.kernel_prob2, self.blur_sigma2,
            self.betag_range2, self.betap_range2, self.sinc_prob2
        )
        sinc_kernel = self.generate_sinc_kernel()
        
        # ----------------------- First degradation process ----------------------- #
        # Blur
        out = filter2D(img_tensor, kernel1)
        
        # Random resize
        updown_type = random.choices(['up', 'down', 'keep'], self.resize_prob)[0]
        if updown_type == 'up':
            scale = np.random.uniform(1, self.resize_range[1])
        elif updown_type == 'down':
            scale = np.random.uniform(self.resize_range[0], 1)
        else:
            scale = 1
        
        mode = random.choice(['area', 'bilinear', 'bicubic'])
        out = F.interpolate(out, scale_factor=scale, mode=mode)
        
        # Add noise
        gray_noise_prob = self.gray_noise_prob
        if np.random.uniform() < self.gaussian_noise_prob:
            out = random_add_gaussian_noise_pt(
                out, sigma_range=self.noise_range, clip=True, rounds=False, gray_prob=gray_noise_prob)
        else:
            out = random_add_poisson_noise_pt(
                out,
                scale_range=self.poisson_scale_range,
                gray_prob=gray_noise_prob,
                clip=True,
                rounds=False)
        
        # JPEG compression
        out = self._compress_with_jpeg(out, self.jpeg_range)
        
        # ----------------------- Second degradation process ----------------------- #
        # Blur
        if np.random.uniform() < self.second_blur_prob:
            out = filter2D(out, kernel2)
        
        # Random resize
        updown_type = random.choices(['up', 'down', 'keep'], self.resize_prob2)[0]
        if updown_type == 'up':
            scale = np.random.uniform(1, self.resize_range2[1])
        elif updown_type == 'down':
            scale = np.random.uniform(self.resize_range2[0], 1)
        else:
            scale = 1
        
        mode = random.choice(['area', 'bilinear', 'bicubic'])
        out = F.interpolate(
            out, size=(int(ori_h / self.scale * scale), int(ori_w / self.scale * scale)), mode=mode)
        
        # Add noise
        gray_noise_prob = self.gray_noise_prob2
        if np.random.uniform() < self.gaussian_noise_prob2:
            out = random_add_gaussian_noise_pt(
                out, sigma_range=self.noise_range2, clip=True, rounds=False, gray_prob=gray_noise_prob)
        else:
            out = random_add_poisson_noise_pt(
                out,
                scale_range=self.poisson_scale_range2,
                gray_prob=gray_noise_prob,
                clip=True,
                rounds=False)
        
        # JPEG compression + final sinc filter
        # Two possible orders
        if np.random.uniform() < 0.5:
            # Resize back + sinc filter first, then JPEG
            mode = random.choice(['area', 'bilinear', 'bicubic'])
            out = F.interpolate(out, size=(ori_h // self.scale, ori_w // self.scale), mode=mode)
            out = filter2D(out, sinc_kernel)
            # JPEG compression
            out = self._compress_with_jpeg(out, self.jpeg_range2)
        else:
            # JPEG compression first, then resize back + sinc filter
            out = self._compress_with_jpeg(out, self.jpeg_range2)
            # Resize back + sinc filter
            mode = random.choice(['area', 'bilinear', 'bicubic'])
            out = F.interpolate(out, size=(ori_h // self.scale, ori_w // self.scale), mode=mode)
            out = filter2D(out, sinc_kernel)
        
        # Clamp and round
        out = torch.clamp((out * 255.0).round(), 0, 255) / 255.
        
        return out
    
    def degrade_image(self, img_path, output_path):
        """Degrade a single image."""
        # Read image
        img = cv2.imread(img_path, cv2.IMREAD_COLOR)
        if img is None:
            print(f"Warning: Could not read image {img_path}")
            return False
        
        # Convert to RGB and normalize to [0, 1]
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = img.astype(np.float32) / 255.0
        
        # Convert to tensor (1, C, H, W)
        img_tensor = torch.from_numpy(np.transpose(img, (2, 0, 1))).float().unsqueeze(0).to(self.device)
        
        # Apply degradation
        with torch.no_grad():
            degraded_tensor = self.apply_degradation(img_tensor)
        
        # Convert back to numpy
        degraded_img = degraded_tensor.squeeze(0).cpu().numpy()
        degraded_img = np.transpose(degraded_img, (1, 2, 0))
        degraded_img = (degraded_img * 255.0).round().astype(np.uint8)
        
        # Convert back to BGR for cv2
        degraded_img = cv2.cvtColor(degraded_img, cv2.COLOR_RGB2BGR)
        
        # Save image
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        cv2.imwrite(output_path, degraded_img)
        
        return True


class RealisticCompressionDegradation:
    """Simplified, realistic compression-focused degradation.

    Emphasizes JPEG-like artifacts with 1-3 random recompression passes,
    optional chroma subsampling, light blur, and light noise. Ends with
    downscaling by `scale`.
    """

    def __init__(
        self,
        device='cuda' if torch.cuda.is_available() else 'cpu',
        scale: int = 4,
        passes_min: int = 1,
        passes_max: int = 3,
        pre_resize_prob: float = 0.7,
        pre_resize_range=(0.6, 1.0),
        subsample_prob: float = 0.8,
        blur_prob: float = 0.25,
        noise_prob: float = 0.25,
    ):
        self.device = device
        self.scale = int(scale)
        self.passes_min = int(max(1, passes_min))
        self.passes_max = int(max(self.passes_min, passes_max))
        self.pre_resize_prob = float(pre_resize_prob)
        self.pre_resize_range = (float(pre_resize_range[0]), float(pre_resize_range[1]))
        self.subsample_prob = float(subsample_prob)
        self.blur_prob = float(blur_prob)
        self.noise_prob = float(noise_prob)

        # JPEG engine
        self.jpeger = DiffJPEG(differentiable=False).to(self.device)

        # Platform-like quality ranges (approximate)
        # Chosen uniformly per pass
        self.quality_presets = [
            (20, 40),  # very strong compression
            (30, 55),  # social media low
            (40, 65),  # social media medium
            (50, 75),  # general web medium
            (65, 85),  # higher quality
        ]

    @staticmethod
    def _rgb_to_ycbcr(t: torch.Tensor) -> torch.Tensor:
        # t: (N,3,H,W) in [0,1]
        r = t[:, 0:1]
        g = t[:, 1:2]
        b = t[:, 2:3]
        y  = 0.299 * r + 0.587 * g + 0.114 * b
        cb = -0.168736 * r - 0.331264 * g + 0.5 * b + 0.5
        cr = 0.5 * r - 0.418688 * g - 0.081312 * b + 0.5
        return torch.cat([y, cb, cr], dim=1)

    @staticmethod
    def _ycbcr_to_rgb(t: torch.Tensor) -> torch.Tensor:
        # t: (N,3,H,W)
        y, cb, cr = t[:, 0:1], t[:, 1:2] - 0.5, t[:, 2:3] - 0.5
        r = y + 1.402 * cr
        g = y - 0.344136 * cb - 0.714136 * cr
        b = y + 1.772 * cb
        return torch.cat([r, g, b], dim=1)

    def _chroma_subsample_420(self, img: torch.Tensor) -> torch.Tensor:
        # Approximate 4:2:0 by downsampling Cb/Cr by 2x then upsampling
        ycbcr = self._rgb_to_ycbcr(img)
        y = ycbcr[:, 0:1]
        cb = ycbcr[:, 1:2]
        cr = ycbcr[:, 2:3]
        h, w = y.shape[-2:]
        cb_ds = F.interpolate(cb, size=(h // 2, w // 2), mode='area')
        cr_ds = F.interpolate(cr, size=(h // 2, w // 2), mode='area')
        cb_up = F.interpolate(cb_ds, size=(h, w), mode='bilinear', align_corners=False)
        cr_up = F.interpolate(cr_ds, size=(h, w), mode='bilinear', align_corners=False)
        ycbcr_sub = torch.cat([y, cb_up, cr_up], dim=1)
        rgb = self._ycbcr_to_rgb(ycbcr_sub)
        return torch.clamp(rgb, 0.0, 1.0)

    def _maybe_pre_resize(self, x: torch.Tensor) -> torch.Tensor:
        if np.random.uniform() < self.pre_resize_prob:
            s = np.random.uniform(self.pre_resize_range[0], self.pre_resize_range[1])
            mode = random.choice(['area', 'bilinear', 'bicubic'])
            h, w = x.shape[-2:]
            new_h = max(1, int(h * s))
            new_w = max(1, int(w * s))
            y = F.interpolate(x, size=(new_h, new_w), mode=mode)
            # back to original
            y = F.interpolate(y, size=(h, w), mode=mode)
            return y
        return x

    def _maybe_blur(self, x: torch.Tensor) -> torch.Tensor:
        if np.random.uniform() < self.blur_prob:
            # simple gaussian kernel 7x7 with sigma in [0.2, 1.0]
            ksize = 7
            sigma = np.random.uniform(0.2, 1.0)
            ax = np.arange(ksize) - (ksize - 1) / 2
            xx, yy = np.meshgrid(ax, ax)
            kernel = np.exp(-(xx**2 + yy**2) / (2 * sigma * sigma))
            kernel = kernel / kernel.sum()
            kernel = torch.from_numpy(kernel).float().to(self.device)
            return filter2D(x, kernel)
        return x

    def _maybe_noise(self, x: torch.Tensor) -> torch.Tensor:
        if np.random.uniform() < self.noise_prob:
            if np.random.uniform() < 0.5:
                return random_add_gaussian_noise_pt(x, sigma_range=[0.25, 2.0], clip=True, rounds=False, gray_prob=0.2)
            else:
                return random_add_poisson_noise_pt(x, scale_range=[0.02, 0.5], gray_prob=0.2, clip=True, rounds=False)
        return x

    def _recompress_multi(self, x: torch.Tensor) -> torch.Tensor:
        # choose number of passes
        n = random.randint(self.passes_min, self.passes_max)
        y = x
        for _ in range(n):
            qmin, qmax = random.choice(self.quality_presets)
            q = y.new_zeros(y.size(0)).uniform_(qmin, qmax)
            y = torch.clamp(y, 0, 1)
            y = self.jpeger(y, quality=q)
            # Optional chroma subsampling to mimic 4:2:0
            if np.random.uniform() < self.subsample_prob:
                y = self._chroma_subsample_420(y)
        return y

    def apply(self, img_tensor: torch.Tensor) -> torch.Tensor:
        # img_tensor: (1,3,H,W) in [0,1]
        h, w = img_tensor.shape[-2:]
        out = img_tensor
        # pre-resize bounce
        out = self._maybe_pre_resize(out)
        # light blur/noise occasionally
        out = self._maybe_blur(out)
        out = self._maybe_noise(out)
        # multiple recompressions
        out = self._recompress_multi(out)
        # final downscale to LR
        mode = random.choice(['area', 'bilinear', 'bicubic'])
        out = F.interpolate(out, size=(h // self.scale, w // self.scale), mode=mode)
        out = torch.clamp((out * 255.0).round(), 0, 255) / 255.0
        return out

    def degrade_image(self, img_path, output_path):
        img = cv2.imread(img_path, cv2.IMREAD_COLOR)
        if img is None:
            print(f"Warning: Could not read image {img_path}")
            return False
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = img.astype(np.float32) / 255.0
        img_tensor = torch.from_numpy(np.transpose(img, (2, 0, 1))).float().unsqueeze(0).to(self.device)
        with torch.no_grad():
            out_tensor = self.apply(img_tensor)
        out_img = out_tensor.squeeze(0).cpu().numpy()
        out_img = np.transpose(out_img, (1, 2, 0))
        out_img = (out_img * 255.0).round().astype(np.uint8)
        out_img = cv2.cvtColor(out_img, cv2.COLOR_RGB2BGR)
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        cv2.imwrite(output_path, out_img)
        return True


def main():
    parser = argparse.ArgumentParser(description='Apply Real-ESRGAN-style degradations to images')
    parser.add_argument('--input', '-i', type=str, required=True,
                        help='Input folder containing high-resolution images')
    parser.add_argument('--output', '-o', type=str, required=True,
                        help='Output folder for degraded low-resolution images')
    parser.add_argument('--scale', type=int, default=4,
                        help='Downscaling factor (default: 4)')
    parser.add_argument('--ext', type=str, default='jpg',
                        help='Output image extension (default: jpg)')
    parser.add_argument('--device', type=str, default='auto',
                        help='Device to use: auto, cpu, cuda (default: auto)')
    parser.add_argument('--seed', type=int, default=None,
                        help='Random seed for reproducibility')
    parser.add_argument('--per-image-seed', action='store_true',
                        help='Derive a stable seed per image using base --seed and filename (order-independent).')
    parser.add_argument('--mild', action='store_true',
                        help='Use milder degradation (reduced noise, less resizing, higher JPEG quality).')
    parser.add_argument('--compression-focused', action='store_true',
                        help='Emphasize compression artifacts (lower JPEG quality, multiple re-encodes, less blur/noise influence).')
    parser.add_argument('--mode', choices=['compression', 'realesrgan'], default='compression',
                        help='Degradation mode: compression (realistic JPEG-focused) or originalesrgan recipe.')
    parser.add_argument('--relax-deterministic', action='store_true',
                        help='Disable torch deterministic algorithm enforcement (still seeds RNGs). Avoids CuBLAS determinism errors on GPU.')
    # Logging / verbosity
    parser.add_argument('--quiet', action='store_true', help='Suppress per-image logs (only final summary).')
    parser.add_argument('--log-file', type=str, default=None, help='Optional path to append a detailed log file.')
    parser.add_argument('--progress', action='store_true', help='Display a tqdm progress bar (needs tqdm installed).')
    parser.add_argument('--time-per-image', action='store_true', help='Measure and log processing time per image.')
    # Memory safety / large image control
    parser.add_argument('--safe-memory', action='store_true',
                        help='Enable conservative settings to reduce RAM usage (disables upscales, narrows ranges).')
    parser.add_argument('--max-edge', type=int, default=None,
                        help='If set, downscale any image so its longest edge <= this value BEFORE degradation.')
    parser.add_argument('--max-pixels', type=int, default=None,
                        help='If set, downscale any image so H*W <= this number BEFORE degradation.')
    parser.add_argument('--downscale-method', type=str, default='area', choices=['area','linear','cubic','lanczos'],
                        help='Interpolation used when downscaling large images (pre-degradation).')
    parser.add_argument('--passes-min', type=int, default=1,
                        help='Min JPEG recompression passes per image (compression mode).')
    parser.add_argument('--passes-max', type=int, default=3,
                        help='Max JPEG recompression passes per image (compression mode).')
    parser.add_argument('--pre-resize-prob', type=float, default=0.7,
                        help='Probability to pre-resize before compression (compression mode).')
    parser.add_argument('--pre-resize-min', type=float, default=0.6,
                        help='Min pre-resize scale (compression mode).')
    parser.add_argument('--pre-resize-max', type=float, default=1.0,
                        help='Max pre-resize scale (compression mode).')
    parser.add_argument('--subsample-prob', type=float, default=0.8,
                        help='Probability to simulate 4:2:0 chroma subsampling per pass (compression mode).')
    parser.add_argument('--blur-prob', type=float, default=0.25,
                        help='Probability to apply a small Gaussian blur (compression mode).')
    parser.add_argument('--noise-prob', type=float, default=0.25,
                        help='Probability to add light noise (compression mode).')
    parser.add_argument('--jpeg-min', type=int, default=None,
                        help='Override minimum JPEG quality (1-100). Lower means stronger compression.')
    parser.add_argument('--jpeg-max', type=int, default=None,
                        help='Override maximum JPEG quality (1-100).')
    parser.add_argument('--jpeg-passes', type=int, default=None,
                        help='Number of JPEG recompression passes per JPEG step (>=1).')
    
    args = parser.parse_args()
    
    # Set device
    if args.device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    else:
        device = args.device
    
    # Setup logging
    global LOG_FILE_HANDLE, QUIET
    QUIET = args.quiet
    if args.log_file:
        log_dir = os.path.dirname(args.log_file)
        if log_dir and not os.path.isdir(log_dir):
            os.makedirs(log_dir, exist_ok=True)
        LOG_FILE_HANDLE = open(args.log_file, 'a', encoding='utf-8')
        log(f"Logging to file: {args.log_file}")

    log(f"Using device: {device}")
    
    # Set random seed early
    if args.seed is not None:
        deterministic_flag = not args.relax_deterministic
        set_seed(args.seed, deterministic=deterministic_flag)
        log(f"Random seed set to: {args.seed}")
        if deterministic_flag and torch.cuda.is_available() and 'CUBLAS_WORKSPACE_CONFIG' not in os.environ:
            log("Warning: Deterministic mode on CUDA may require setting env var CUBLAS_WORKSPACE_CONFIG=:4096:8 (or :16:8) before running. If you see CuBLAS errors, rerun with that env var or add --relax-deterministic.", force=True)
    
    # Initialize degradation based on mode
    if args.mode == 'compression':
        degrader = RealisticCompressionDegradation(
            device=device,
            scale=args.scale,
            passes_min=max(1, args.passes_min),
            passes_max=max(1, args.passes_max),
            pre_resize_prob=max(0.0, min(1.0, args.pre_resize_prob)),
            pre_resize_range=(max(0.1, args.pre_resize_min), max(0.1, args.pre_resize_max)),
            subsample_prob=max(0.0, min(1.0, args.subsample_prob)),
            blur_prob=max(0.0, min(1.0, args.blur_prob)),
            noise_prob=max(0.0, min(1.0, args.noise_prob)),
        )
    else:
        degrader = RealESRGANDegradation(device=device)
        degrader.scale = args.scale

    # Apply milder degradation profile if requested
    if args.mode == 'realesrgan' and args.mild:
        # First degradation stage: reduce resize magnitude and noise, increase keep prob, higher JPEG quality
        degrader.resize_prob = [0.1, 0.2, 0.7]     # up, down, keep
        degrader.resize_range = [0.7, 1.2]
        degrader.gaussian_noise_prob = 0.5
        degrader.noise_range = [0.5, 5]
        degrader.poisson_scale_range = [0.02, 0.5]
        degrader.gray_noise_prob = 0.2
        degrader.jpeg_range = [70, 95]

        # Second degradation stage: similarly milder
        degrader.second_blur_prob = 0.5
        degrader.resize_prob2 = [0.15, 0.25, 0.6]
        degrader.resize_range2 = [0.8, 1.1]
        degrader.gaussian_noise_prob2 = 0.5
        degrader.noise_range2 = [0.5, 3]
        degrader.poisson_scale_range2 = [0.02, 0.4]
        degrader.gray_noise_prob2 = 0.2
        degrader.jpeg_range2 = [70, 95]
        # Reduce final sinc chance to avoid extra blur
        degrader.final_sinc_prob = 0.6
        log("Applied mild degradation profile: reduced noise/scaling and higher JPEG quality.")

    # Compression-focused profile
    if args.mode == 'realesrgan' and args.compression_focused:
        # Make blur/noise less dominant and increase JPEG impact
        degrader.second_blur_prob = min(degrader.second_blur_prob, 0.5)
        degrader.gray_noise_prob = min(degrader.gray_noise_prob, 0.3)
        degrader.gray_noise_prob2 = min(degrader.gray_noise_prob2, 0.3)
        # Stronger compression (lower quality) by default
        degrader.jpeg_range = [20, 60]
        degrader.jpeg_range2 = [20, 60]
        degrader.jpeg_passes = 2
        log("Applied compression-focused profile: lower JPEG quality and multiple recompressions.")

    # Safe-memory adjustments (applies after mild/compression-focused tweaks)
    if args.mode == 'realesrgan' and args.safe_memory:
        # Remove upscaling to limit peak tensor size
        degrader.resize_prob = [0.0, 0.3, 0.7]  # up, down, keep
        degrader.resize_range = [0.5, 1.0]
        degrader.resize_prob2 = [0.0, 0.35, 0.65]
        degrader.resize_range2 = [0.6, 1.0]
        # Narrow noise further
        degrader.noise_range = [0.5, 3]
        degrader.noise_range2 = [0.5, 2]
        # Keep JPEG relatively high to avoid extra processing time
        degrader.jpeg_range = [65, 95] if degrader.jpeg_range[0] < 65 else degrader.jpeg_range
        degrader.jpeg_range2 = degrader.jpeg_range
        # Reduce second blur probability to lower ops
        degrader.second_blur_prob = min(degrader.second_blur_prob, 0.4)
        log("Applied safe-memory profile: disabled upscales, narrowed resize/noise, limited blur.")
        # Provide default max-edge if user didn't specify one
        if args.max_edge is None:
            args.max_edge = 2500
            log("--safe-memory: Setting default --max-edge 2500")

    # Apply JPEG CLI overrides if provided
    if args.jpeg_min is not None or args.jpeg_max is not None:
        jmin = args.jpeg_min if args.jpeg_min is not None else degrader.jpeg_range[0]
        jmax = args.jpeg_max if args.jpeg_max is not None else degrader.jpeg_range[1]
        degrader.jpeg_range = [max(1, min(jmin, jmax)), min(100, max(jmin, jmax))]
        # mirror to second stage unless explicitly overridden via future flags
        degrader.jpeg_range2 = degrader.jpeg_range[:]
        log(f"JPEG quality range set to: {degrader.jpeg_range}")
    if args.jpeg_passes is not None and args.jpeg_passes >= 1:
        degrader.jpeg_passes = int(args.jpeg_passes)
        log(f"JPEG recompression passes set to: {degrader.jpeg_passes}")
    
    # Get input images
    input_dir = Path(args.input)
    if not input_dir.exists():
        log(f"Error: Input directory {input_dir} does not exist", force=True)
        return
    
    # Support common image extensions
    extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp', '*.tiff', '*.tif', '*.webp']
    image_paths = []
    for ext in extensions:
        image_paths.extend(glob.glob(str(input_dir / ext)))
        image_paths.extend(glob.glob(str(input_dir / ext.upper())))
    
    if not image_paths:
        log(f"No images found in {input_dir}")
        return
    
    image_paths.sort()
    log(f"Found {len(image_paths)} images")
    
    # Create output directory
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Process images
    success_count = 0
    # Pre-map downscale interpolation
    interp_map = {
        'area': cv2.INTER_AREA,
        'linear': cv2.INTER_LINEAR,
        'cubic': cv2.INTER_CUBIC,
        'lanczos': cv2.INTER_LANCZOS4
    }
    pre_interp = interp_map.get(args.downscale_method, cv2.INTER_AREA)

    iterator = enumerate(image_paths)
    if args.progress and tqdm is not None:
        iterator = enumerate(tqdm(image_paths, total=len(image_paths), desc='Degrading', unit='img'))

    for i, img_path in iterator:
        img_name = Path(img_path).stem
        output_path = output_dir / f"{img_name}.{args.ext}"
        
        if not args.quiet:
            log(f"Processing [{i+1}/{len(image_paths)}]: {img_name}")
        start_t = time.time() if args.time_per_image else None
        
        try:
            # Optional per-image deterministic seeding (order-independent)
            if args.seed is not None and args.per_image_seed:
                # Stable 32-bit seed from base seed and filename
                h = int(hashlib.md5(img_name.encode('utf-8')).hexdigest(), 16)
                img_seed = (args.seed + (h & 0xFFFFFFFF)) % (2**32)
                set_seed(img_seed, deterministic=True)
            # Custom degrade with optional pre-resize to control memory
            if degrade_with_preresize(degrader, img_path, str(output_path),
                                      max_edge=args.max_edge, max_pixels=args.max_pixels,
                                      interp=pre_interp):
                success_count += 1
            else:
                log(f"Failed to process {img_path}")
        except Exception as e:
            log(f"Error processing {img_path}: {e}")
        finally:
            if start_t is not None:
                dt = time.time() - start_t
                if not args.quiet:
                    log(f"  Time: {dt:.3f}s")
    
    log(f"\nCompleted! Successfully processed {success_count}/{len(image_paths)} images", force=True)
    log(f"Degraded images saved to: {output_dir}")
    if LOG_FILE_HANDLE is not None:
        LOG_FILE_HANDLE.close()


if __name__ == '__main__':
    # Helper needs to be defined before main executes when script is run
    def degrade_with_preresize(degrader, img_path, output_path, max_edge=None, max_pixels=None, interp=cv2.INTER_AREA):
        """Load image, optionally downscale large inputs, then call appropriate degrader.

        Args:
            degrader: Instance of RealESRGANDegradation or RealisticCompressionDegradation.
            img_path: Path to input file.
            output_path: Destination path.
            max_edge: Longest edge cap (pre-degradation). If None, no cap.
            max_pixels: Max total pixels cap (H*W). If None, no cap.
            interp: OpenCV interpolation flag for resizing.
        """
        img = cv2.imread(img_path, cv2.IMREAD_COLOR)
        if img is None:
            log(f"Warning: Could not read image {img_path}")
            return False
        h, w = img.shape[:2]
        scale_factor = 1.0
        reasons = []
        if max_edge is not None and max(h, w) > max_edge:
            scale_factor = min(scale_factor, max_edge / max(h, w))
            reasons.append(f"edge>{max_edge}")
        if max_pixels is not None and (h * w) > max_pixels:
            scale_factor = min(scale_factor, math.sqrt(max_pixels / (h * w)))
            reasons.append(f"pixels>{max_pixels}")
        if scale_factor < 1.0:
            new_w = max(1, int(w * scale_factor))
            new_h = max(1, int(h * scale_factor))
            img = cv2.resize(img, (new_w, new_h), interpolation=interp)
            log(f"  Pre-resized {w}x{h} -> {new_w}x{new_h} ({'/'.join(reasons)})")

        # Convert to RGB float tensor
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        tensor = torch.from_numpy(np.transpose(img_rgb, (2,0,1))).float().unsqueeze(0)
        tensor = tensor.to(degrader.device)
        with torch.no_grad():
            if isinstance(degrader, RealESRGANDegradation):
                out = degrader.apply_degradation(tensor)
            else:  # RealisticCompressionDegradation
                out = degrader.apply(tensor)
        out_img = out.squeeze(0).cpu().numpy()
        out_img = np.transpose(out_img, (1,2,0))
        out_img = (out_img * 255.0).round().astype(np.uint8)
        out_bgr = cv2.cvtColor(out_img, cv2.COLOR_RGB2BGR)
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        cv2.imwrite(output_path, out_bgr)
        return True
    main()
