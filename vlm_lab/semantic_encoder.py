"""The local SigLIP 2 checkpoint, loaded only for the optional video verifier."""
from .get_siglip import MODEL, available


class Encoder:
    def __init__(self):
        import torch
        from transformers import AutoModel, AutoProcessor
        from .studio_io import InvalidMedia
        if not available():
            raise InvalidMedia("请先运行 python -m vlm_lab.get_siglip 下载本地匹配模型。")
        self.processor = AutoProcessor.from_pretrained(MODEL,local_files_only=True,use_fast=False)
        self.model = AutoModel.from_pretrained(
            MODEL,local_files_only=True,dtype=torch.float16,use_safetensors=True).eval().to("cuda")

    def texts(self, queries):
        import torch
        with torch.inference_mode():
            ids = self.processor.tokenizer(queries, max_length=64, truncation=True,
                                           padding="max_length", return_tensors="pt").input_ids
            t = self.model.get_text_features(input_ids=ids.cuda())
            return torch.nn.functional.normalize(t.float()).cpu().numpy()

    def images(self, frames):
        import torch
        with torch.inference_mode():
            pixels = self.processor.image_processor(images=frames,return_tensors="pt").pixel_values
            v = self.model.get_image_features(pixel_values=pixels.to("cuda",torch.float16))
            return torch.nn.functional.normalize(v.float()).cpu().numpy()
