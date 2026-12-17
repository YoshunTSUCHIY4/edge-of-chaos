"""描画モデル (SD-Turbo img2img) と視覚エンコーダ (SigLIP)。"""
import math

import torch
import torch.nn.functional as F


def continuous_timesteps(s, steps, n_train=1000):
    """strength s から連続的に決まる timesteps。

    パイプライン標準は int(steps*s) に切り捨てるので、steps=4 では s=0.25 と 0.4 が
    同じ結果になる。s が 1/steps の倍数なら標準 (trailing) の timesteps と一致する。
    """
    n = max(1, math.ceil(steps * s - 1e-9))
    return [max(0, round(n_train * s * (1 - i / n)) - 1) for i in range(n)]


class Painter:
    def __init__(self, c, device, dtype):
        from diffusers import AutoPipelineForImage2Image
        kw = {"torch_dtype": dtype}
        if c.get("painter_revision"):
            kw["revision"] = c["painter_revision"]
        if c.get("painter_variant"):
            kw["variant"] = c["painter_variant"]
        self.pipe = AutoPipelineForImage2Image.from_pretrained(c["painter"], **kw).to(device)
        self.pipe.set_progress_bar_config(disable=True)
        self.device, self.dtype = device, dtype

    @torch.no_grad()
    def encode_text(self, text):
        """[1, L, D]"""
        return self.pipe.encode_prompt(text, self.device, 1, False)[0].float()

    @torch.no_grad()
    def paint(self, image, embeds, s, steps, mode, seed):
        """image: [1,3,H,W], 0..1。同じ形の float32 CPU テンソルを返す。"""
        if mode == "continuous":
            sched = {"strength": 1.0, "timesteps": continuous_timesteps(
                s, steps, self.pipe.scheduler.config.num_train_timesteps)}
        elif mode == "pipeline":
            if int(steps * s) < 1:
                raise ValueError("steps * strength >= 1 が必要です")
            sched = {"strength": s, "num_inference_steps": steps}
        else:
            raise ValueError(f"未知の strength_mode: {mode}")
        out = self.pipe(
            prompt_embeds=embeds.to(self.device, self.dtype), image=image,
            guidance_scale=0.0, output_type="pt",
            generator=torch.Generator("cpu").manual_seed(seed), **sched).images
        return out.float().cpu()


def _tensor(out):
    """transformers 5 系では get_*_features が出力オブジェクトを返す。"""
    return out if isinstance(out, torch.Tensor) else out.pooler_output


class Vision:
    def __init__(self, c, device, dtype):
        from transformers import AutoModel, AutoTokenizer
        kw = {"revision": c["vision_revision"]} if c.get("vision_revision") else {}
        self.model = AutoModel.from_pretrained(c["vision"], dtype=dtype, **kw).to(device).eval()
        self.tokenizer = AutoTokenizer.from_pretrained(c["vision"], **kw)
        self.size = self.model.config.vision_config.image_size
        self.device, self.dtype = device, dtype

    @torch.no_grad()
    def embed_image(self, image):
        """image: [1,3,H,W], 0..1 -> 正規化済み埋め込み [D] (float32, CPU)"""
        x = F.interpolate(image.float(), size=(self.size, self.size), mode="bicubic",
                          antialias=True, align_corners=False).clamp(0, 1)
        x = (x * 2 - 1).to(self.device, self.dtype)
        e = _tensor(self.model.get_image_features(pixel_values=x)).float()
        return F.normalize(e, dim=-1)[0].cpu()

    @torch.no_grad()
    def embed_texts(self, texts):
        length = self.model.config.text_config.max_position_embeddings
        ids = self.tokenizer(texts, padding="max_length", max_length=length,
                             truncation=True, return_tensors="pt").input_ids.to(self.device)
        e = _tensor(self.model.get_text_features(input_ids=ids)).float()
        return F.normalize(e, dim=-1).cpu()

    def logit_params(self):
        return self.model.logit_scale.exp().item(), self.model.logit_bias.item()


def load_models(cfg):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    name = cfg["models"].get("dtype", "auto")
    dtype = (torch.float16 if device == "cuda" else torch.float32) if name == "auto" \
        else getattr(torch, name)
    return Painter(cfg["models"], device, dtype), Vision(cfg["models"], device, dtype)
