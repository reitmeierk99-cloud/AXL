"""An explicit, tiny CUDA hardware check. Not an AXL execution backend."""
import math
import platform

from .ir import Fault


def doctor(device_index=None):
    from .runtime import load_torch
    report = dict(backend="torch-cuda", device=None, python=platform.python_version(),
                  scope="hardware-preflight", axl_training_supported=False,
                  passed=False, fallback=None, probes={}, requested_device_index=device_index)
    def blocked(status, error, remedy):
        return dict(report,status=status,error=error,remedy=remedy)

    if device_index is not None and (type(device_index) is not int or device_index < 0):
        return blocked("invalid_device_index","Expected a nonnegative process-visible CUDA ordinal.",
                       "Select the intended GPU explicitly using a valid device index.")
    try:
        torch = load_torch()
    except (Fault, ImportError, OSError, RuntimeError) as exc:
        return blocked("backend_unavailable",str(exc),
                       "Use a separate environment with a compatible CUDA-enabled PyTorch build.")
    report["torch"] = str(torch.__version__)
    report["cuda_build"] = torch.version.cuda
    if torch.version.cuda is None:
        return blocked("cpu_only_build","Installed PyTorch was not built for NVIDIA CUDA.",
                       "Use a separate environment with a compatible CUDA-enabled PyTorch build.")
    try:
        count = torch.cuda.device_count()
        report["visible_device_count"] = count
        if count == 0:
            return blocked("no_visible_device","No CUDA device is visible to this process.",
                           "Check the NVIDIA driver and CUDA_VISIBLE_DEVICES in this process.")
        if device_index is None and count != 1:
            return blocked("selection_required","Multiple CUDA devices are visible; no device was selected.",
                           "Pass --device-index or mask one GPU by UUID in a fresh child process.")
        index = 0 if device_index is None else device_index
        if index >= count:
            return blocked("device_not_visible","The requested CUDA ordinal is not visible.",
                           "Check visible device count and remapping; choose a process-visible ordinal.")
        if not torch.cuda.is_available():
            return blocked("initialization_failed","The CUDA runtime reports unavailable despite visible devices.",
                           "Check the driver, installed CUDA-enabled PyTorch build and selected device.")
        torch.cuda.init()
        device = torch.device("cuda", index)
        props = torch.cuda.get_device_properties(device)
        report.update(device=str(device),device_name=props.name,
                      compute_capability=[props.major,props.minor],
                      device_memory_bytes=props.total_memory,
                      compiled_architectures=list(torch.cuda.get_arch_list()))
    except (RuntimeError, ValueError, OSError, AssertionError) as exc:
        return blocked("initialization_failed",str(exc),
                       "Check the driver, installed CUDA-enabled PyTorch build and selected device.")

    # Hardware smoke only: allocate two scalars on the explicitly selected
    # device; verify forward, autograd, and one arithmetic update. No model
    # files, optimizer checkpoint, CPU substitution or default-device mutation.
    try:
        w = torch.tensor([[0.]], dtype=torch.float32, device=device, requires_grad=True)
        x = torch.tensor([[2.]], dtype=torch.float32, device=device)
        loss = ((x @ w - 1) ** 2).mean()
        grad, = torch.autograd.grad(loss, [w])
        with torch.no_grad():
            w.add_(grad, alpha=-0.25)
        torch.cuda.synchronize(device)
        placed = all(t.device == device and t.dtype == torch.float32 for t in (w,x,loss,grad))
        gradient, updated, initial_loss = grad.item(), w.item(), loss.item()
        finite = all(math.isfinite(v) for v in (gradient,updated,initial_loss))
        # Keep CLI JSON finite even if a failed device produces NaN/Inf.
        good = placed and finite and (gradient,updated,initial_loss)==(-4.,1.,1.)
        report["probes"]["f32"] = dict(device=str(w.device), all_tensors_on_device=placed,
            gradient=gradient if finite else None,updated_weight=updated if finite else None,
            loss=initial_loss if finite else None,passed=good)
        if not good:
            return blocked("compute_failed","Synchronized FP32 smoke did not produce the expected result.",
                           "Do not run AXL GPU training; investigate device placement and numeric results.")
        report["peak_allocated_bytes"] = torch.cuda.max_memory_allocated(device)
    except (RuntimeError, ValueError, OSError, AssertionError) as exc:
        return blocked("compute_failed",str(exc),
                       "Check device architecture support and available memory. No CPU fallback was attempted.")
    return dict(report,status="hardware_ready",passed=True)
