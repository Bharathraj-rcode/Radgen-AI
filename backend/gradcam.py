"""
RadGen AI - Grad-CAM Explainability
Fixed version: runs its OWN forward+backward pass independently.
Does not depend on the classifier's computation graph at all.
"""
import torch
import numpy as np
import base64
import io
from PIL import Image
from torchvision import transforms

TRANSFORM = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])


def generate_gradcam_b64(model, image_b64: str, class_idx: int) -> str:
    """
    Runs a completely independent forward+backward pass for Grad-CAM.
    Does NOT reuse the classifier's tensor or output.
    """
    try:
        print(f"[GRADCAM] Starting for class_idx={class_idx}")

        # ── 1. Decode image ────────────────────────────────────────
        img_bytes = base64.b64decode(image_b64)
        orig_pil  = Image.open(io.BytesIO(img_bytes)).convert("RGB")
        orig_arr  = np.array(orig_pil.resize((224, 224)))

        # ── 2. Fresh tensor with grad ──────────────────────────────
        tensor = TRANSFORM(orig_pil).unsqueeze(0)   # (1,3,224,224)
        # DO NOT call detach or no_grad on this tensor

        # ── 3. Storage for hooks ───────────────────────────────────
        fwd_out = [None]
        bwd_out = [None]

        # ── 4. Hook the last denseblock ────────────────────────────
        target = model.densenet.features.denseblock4

        h1 = target.register_forward_hook(
            lambda m, i, o: fwd_out.__setitem__(0, o)
        )
        h2 = target.register_full_backward_hook(
            lambda m, gi, go: bwd_out.__setitem__(0, go[0])
        )

        # ── 5. Forward pass (with grad) ────────────────────────────
        model.eval()
        output = model(tensor)          # (1, 14)
        print(f"[GRADCAM] Forward done, output shape: {output.shape}")

        # ── 6. Backward on target class ───────────────────────────
        model.zero_grad()
        score = output[0, class_idx]
        score.backward()
        print(f"[GRADCAM] Backward done, score={score.item():.4f}")

        # ── 7. Remove hooks ────────────────────────────────────────
        h1.remove()
        h2.remove()

        # ── 8. Check hooks fired ───────────────────────────────────
        if fwd_out[0] is None:
            print("[GRADCAM] ERROR: forward hook did not fire")
            return None
        if bwd_out[0] is None:
            print("[GRADCAM] ERROR: backward hook did not fire")
            return None

        print(f"[GRADCAM] Activations shape: {fwd_out[0].shape}")
        print(f"[GRADCAM] Gradients shape:   {bwd_out[0].shape}")

        # ── 9. Compute weighted activation map ────────────────────
        acts  = fwd_out[0].detach()[0]      # (C, H, W)
        grads = bwd_out[0].detach()[0]      # (C, H, W)

        weights = grads.mean(dim=[1, 2])    # (C,) — global average pool
        cam = (weights[:, None, None] * acts).sum(dim=0)   # (H, W)
        cam = torch.relu(cam).numpy()

        if cam.max() == 0:
            print("[GRADCAM] WARNING: CAM is all zeros")
            return None

        cam = cam / cam.max()   # normalise to 0-1
        print(f"[GRADCAM] CAM range: min={cam.min():.3f} max={cam.max():.3f}")

        # ── 10. Resize to 224x224 ─────────────────────────────────
        cam_pil = Image.fromarray((cam * 255).astype(np.uint8))
        cam_pil = cam_pil.resize((224, 224), Image.BICUBIC)
        cam_np  = np.array(cam_pil) / 255.0

        # ── 11. JET colormap ──────────────────────────────────────
        colored = _jet(cam_np)              # (224,224,3) float 0-1

        # ── 12. Blend ─────────────────────────────────────────────
        blend = 0.5 * (orig_arr / 255.0) + 0.5 * colored
        blend = np.clip(blend * 255, 0, 255).astype(np.uint8)

        # ── 13. Encode ────────────────────────────────────────────
        out_img = Image.fromarray(blend)
        buf = io.BytesIO()
        out_img.save(buf, format="JPEG", quality=92)
        b64_result = base64.b64encode(buf.getvalue()).decode("utf-8")
        print(f"[GRADCAM] SUCCESS — output size: {len(b64_result)} chars")
        return b64_result

    except Exception as e:
        import traceback
        print(f"[GRADCAM] EXCEPTION: {e}")
        traceback.print_exc()
        return None


def _jet(x):
    """Pure numpy JET colormap. x: float 2D 0-1 → (H,W,3) float 0-1"""
    r = np.clip(1.5 - np.abs(4 * x - 3), 0, 1)
    g = np.clip(1.5 - np.abs(4 * x - 2), 0, 1)
    b = np.clip(1.5 - np.abs(4 * x - 1), 0, 1)
    return np.stack([r, g, b], axis=-1)