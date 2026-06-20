import torch


def load_lpips_model(net='alex', device='cpu'):
    try:
        import lpips
    except ImportError as exc:
        raise ImportError(
            'LPIPS package is not available in the current environment. '
            'Install it in the runtime environment to enable LPIPS evaluation.'
        ) from exc

    model = lpips.LPIPS(net=net)
    model = model.to(device)
    model.eval()
    return model


def image_uint_to_lpips_tensor(img_uint):
    if img_uint.ndim == 2:
        img_uint = img_uint[:, :, None]

    if img_uint.shape[2] == 1:
        # LPIPS models are defined on 3-channel inputs. For grayscale denoising,
        # replicate the single channel three times to keep the evaluation path minimal.
        img_uint = img_uint.repeat(3, axis=2)
    elif img_uint.shape[2] != 3:
        raise ValueError(f'Unsupported image channel count for LPIPS: {img_uint.shape[2]}')

    tensor = torch.from_numpy(img_uint).permute(2, 0, 1).float() / 255.0
    tensor = tensor.unsqueeze(0) * 2.0 - 1.0
    return tensor


def calculate_lpips(model, img_a_uint, img_b_uint, device):
    with torch.no_grad():
        tensor_a = image_uint_to_lpips_tensor(img_a_uint).to(device)
        tensor_b = image_uint_to_lpips_tensor(img_b_uint).to(device)
        value = model(tensor_a, tensor_b)
    return float(value.item())
