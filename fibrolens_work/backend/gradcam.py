"""Grad-CAM explainable AI module using TensorFlow GradientTape and OpenCV.

Inspects the loaded Hybrid U-Net + Swin-inspired model to select a convolutional layer
from the U-Net branch, computes gradients of the final classification score with respect
to those spatial feature maps, and generates both a colormap heatmap and an overlay.

Never modifies original model weights or architecture, and never fabricates a heatmap
when a suitable convolutional layer cannot be accessed.
"""

from __future__ import annotations

import base64
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
from PIL import Image


@dataclass
class GradCamResult:
    available: bool
    layer_name: str | None = None
    heatmap_data_url: str | None = None
    overlay_data_url: str | None = None
    error: str | None = None


def list_candidate_conv_layers(model: Any) -> list[dict[str, Any]]:
    """Recursively list 4D convolutional layers suitable for Grad-CAM inspection."""
    candidates: list[dict[str, Any]] = []
    conv_types = {"Conv2D", "SeparableConv2D", "DepthwiseConv2D"}

    def visit(layer: Any, prefix: str = "", in_attention_branch: bool = False) -> None:
        cls_name = layer.__class__.__name__
        full_name = f"{prefix}/{layer.name}" if prefix else layer.name
        is_attn = in_attention_branch or any(
            token in cls_name.lower() or token in layer.name.lower()
            for token in ("swin", "windowattention", "attention", "patchembed", "patchmerging")
        )

        if cls_name in conv_types:
            out_shape = getattr(layer, "output_shape", None)
            if isinstance(out_shape, tuple) and len(out_shape) == 4:
                h, w = out_shape[1], out_shape[2]
                if (h is None or h >= 4) and (w is None or w >= 4):
                    candidates.append(
                        {
                            "layer": layer,
                            "name": layer.name,
                            "path": full_name,
                            "type": cls_name,
                            "output_shape": [int(d) if d is not None else None for d in out_shape],
                            "in_attention_branch": is_attn,
                            "nested": bool(prefix),
                        }
                    )

        if hasattr(layer, "layers"):
            for sub in layer.layers:
                visit(sub, full_name, is_attn)

    visit(model)
    return candidates


def select_unet_conv_layer(model: Any, configured_name: str = "auto") -> tuple[Any | None, str | None, str | None]:
    """Select the target U-Net convolutional layer without mutating the model."""
    candidates = list_candidate_conv_layers(model)
    if not candidates:
        return (
            None,
            None,
            "No 4D convolutional (Conv2D) layers with spatial resolution >= 4x4 were found in the Hybrid model.",
        )

    if configured_name and configured_name.lower() != "auto":
        for item in candidates:
            if item["name"] == configured_name or item["path"] == configured_name:
                return item["layer"], item["name"], None
        return (
            None,
            None,
            f"Configured GRADCAM_LAYER_NAME '{configured_name}' was not found among candidate Conv2D layers.",
        )

    # Prefer top-level (directly reachable in Functional graph) U-Net non-attention Conv2D layers.
    top_unet = [c for c in candidates if not c["nested"] and not c["in_attention_branch"]]
    if top_unet:
        chosen = top_unet[-1]
        return chosen["layer"], chosen["name"], None

    any_unet = [c for c in candidates if not c["in_attention_branch"]]
    if any_unet:
        chosen = any_unet[-1]
        return chosen["layer"], chosen["name"], None

    chosen = candidates[-1]
    return chosen["layer"], chosen["name"], None


def _encode_rgb_png_data_url(rgb_array: np.ndarray) -> str:
    bgr = cv2.cvtColor(rgb_array, cv2.COLOR_RGB2BGR)
    ok, encoded = cv2.imencode(".png", bgr)
    if not ok:
        raise RuntimeError("OpenCV failed to encode PNG output.")
    b64 = base64.b64encode(encoded.tobytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def generate_gradcam(
    *,
    model: Any,
    preprocessed_tensor: np.ndarray,
    original_image: Image.Image,
    configured_layer_name: str = "auto",
    positive_class_index: int = 1,
    alpha: float = 0.42,
) -> GradCamResult:
    """Compute real GradientTape Grad-CAM heatmap and overlay for the Hybrid model."""
    try:
        import tensorflow as tf
    except Exception as exc:  # pragma: no cover
        return GradCamResult(available=False, error=f"TensorFlow unavailable for Grad-CAM: {exc}")

    target_layer, layer_name, select_err = select_unet_conv_layer(model, configured_layer_name)
    if target_layer is None:
        return GradCamResult(available=False, error=select_err)

    try:
        grad_model = tf.keras.Model(
            inputs=model.inputs,
            outputs=[target_layer.output, model.output],
        )
    except Exception as exc:
        return GradCamResult(
            available=False,
            layer_name=layer_name,
            error=(
                f"Selected convolutional layer '{layer_name}' belongs to a nested submodel or "
                f"graph path that cannot be connected directly to model.inputs ({exc}). "
                "Inspect layers with `python inspect_models.py` and set GRADCAM_LAYER_NAME in .env."
            ),
        )

    try:
        input_tensor = tf.cast(preprocessed_tensor, tf.float32)
        with tf.GradientTape() as tape:
            tape.watch(input_tensor)
            conv_outputs, predictions = grad_model(input_tensor, training=False)
            if isinstance(predictions, (list, tuple)):
                predictions = predictions[0]
            pred_shape = predictions.shape
            if len(pred_shape) >= 2 and pred_shape[-1] is not None and pred_shape[-1] > 1:
                idx = min(max(positive_class_index, 0), int(pred_shape[-1]) - 1)
                target_score = predictions[:, idx]
            else:
                target_score = tf.reshape(predictions, [-1])

        grads = tape.gradient(target_score, conv_outputs)
        if grads is None:
            return GradCamResult(
                available=False,
                layer_name=layer_name,
                error=(
                    f"GradientTape returned None gradients for layer '{layer_name}'. "
                    "The classification score may be disconnected from this convolutional branch."
                ),
            )

        pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
        conv_map = conv_outputs[0]
        heatmap = tf.reduce_sum(conv_map * pooled_grads, axis=-1)
        heatmap = tf.maximum(heatmap, 0.0)
        max_val = tf.reduce_max(heatmap)
        if float(max_val) > 1e-8:
            heatmap = heatmap / max_val
        heatmap_np = heatmap.numpy().astype(np.float32)

        orig_rgb = np.asarray(original_image.convert("RGB"), dtype=np.uint8)
        orig_h, orig_w = orig_rgb.shape[:2]
        # Cap display size for responsive UI and fast rendering while preserving aspect ratio
        max_dim = 640
        if max(orig_h, orig_w) > max_dim:
            scale = max_dim / float(max(orig_h, orig_w))
            disp_w = max(1, int(round(orig_w * scale)))
            disp_h = max(1, int(round(orig_h * scale)))
            orig_rgb = cv2.resize(orig_rgb, (disp_w, disp_h), interpolation=cv2.INTER_AREA)
        else:
            disp_h, disp_w = orig_h, orig_w

        resized_cam = cv2.resize(heatmap_np, (disp_w, disp_h), interpolation=cv2.INTER_CUBIC)
        resized_cam = np.clip(resized_cam, 0.0, 1.0)
        cam_uint8 = np.uint8(255 * resized_cam)

        heatmap_bgr = cv2.applyColorMap(cam_uint8, cv2.COLORMAP_JET)
        heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)

        clamped_alpha = min(max(alpha, 0.1), 0.85)
        overlay_rgb = cv2.addWeighted(
            orig_rgb, 1.0 - clamped_alpha, heatmap_rgb, clamped_alpha, 0
        )

        return GradCamResult(
            available=True,
            layer_name=layer_name,
            heatmap_data_url=_encode_rgb_png_data_url(heatmap_rgb),
            overlay_data_url=_encode_rgb_png_data_url(overlay_rgb),
        )
    except Exception as exc:
        return GradCamResult(
            available=False,
            layer_name=layer_name,
            error=f"Grad-CAM computation encountered an error on layer '{layer_name}': {exc}",
        )
