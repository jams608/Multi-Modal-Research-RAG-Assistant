from __future__ import annotations

from src.config.settings import settings

_model = None
_processor = None
_device = None
_torch = None


def _load_model():
    global _model, _processor, _device, _torch
    if _model is not None:
        return
    import torch
    from transformers import CLIPModel, CLIPProcessor

    _torch = torch
    _device = "cuda" if torch.cuda.is_available() else "cpu"
    model_name = settings.clip_model_name
    _model = CLIPModel.from_pretrained(model_name).to(_device)
    _processor = CLIPProcessor.from_pretrained(model_name)


def embed_images(image_paths: list[str]) -> list[list[float]]:
    _load_model()
    from PIL import Image

    images = [Image.open(p).convert("RGB") for p in image_paths]
    inputs = _processor(images=images, return_tensors="pt", padding=True).to(_device)

    with _torch.no_grad():
        outputs = _model.get_image_features(**inputs)
    features = _extract_tensor(outputs)
    features = features / features.norm(dim=-1, keepdim=True)
    return features.cpu().tolist()


def embed_query(text: str) -> list[float]:
    _load_model()
    inputs = _processor(text=[text], return_tensors="pt", padding=True).to(_device)

    with _torch.no_grad():
        outputs = _model.get_text_features(**inputs)
    features = _extract_tensor(outputs)
    features = features / features.norm(dim=-1, keepdim=True)
    return features.cpu()[0].tolist()


def _extract_tensor(outputs) -> "_torch.Tensor":
    if isinstance(outputs, _torch.Tensor):
        return outputs
    if hasattr(outputs, "image_embeds"):
        return outputs.image_embeds
    if hasattr(outputs, "text_embeds"):
        return outputs.text_embeds
    if hasattr(outputs, "pooler_output") and outputs.pooler_output is not None:
        return outputs.pooler_output
    if hasattr(outputs, "last_hidden_state"):
        return outputs.last_hidden_state[:, 0, :]
    raise TypeError(f"Unexpected CLIP output type: {type(outputs)}")
