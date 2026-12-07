import os
from typing import Dict, Optional, Union

import torch
from fastapi import FastAPI, HTTPException
from PIL import Image
from pydantic import BaseModel
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration


MODEL_NAME = os.getenv("QWEN_MODEL_NAME", "Qwen/Qwen3-VL-32B-Instruct")
DEVICE_MAP = os.getenv("QWEN_DEVICE_MAP", "auto")
MAX_MEMORY_PER_GPU = os.getenv("QWEN_MAX_MEMORY_PER_GPU")

app = FastAPI(title="Qwen3-VL-32B Service")

model = None
processor = None


class GenerateRequest(BaseModel):
    image_path: str
    prompt: str
    max_new_tokens: int = 512
    temperature: float = 0.2
    top_p: float = 0.9
    do_sample: bool = False


class GenerateResponse(BaseModel):
    response: str


def _resolve_max_memory() -> Optional[Dict[Union[int, str], str]]:
    if not MAX_MEMORY_PER_GPU or not torch.cuda.is_available():
        return None
    return {idx: MAX_MEMORY_PER_GPU for idx in range(torch.cuda.device_count())}


def load_model():
    global model, processor

    if model is not None and processor is not None:
        return

    processor = AutoProcessor.from_pretrained(MODEL_NAME, trust_remote_code=True)

    load_kwargs = {
        "torch_dtype": torch.bfloat16,
        "device_map": DEVICE_MAP,
        "low_cpu_mem_usage": True,
        "trust_remote_code": True,
    }
    max_memory = _resolve_max_memory()
    if max_memory is not None:
        load_kwargs["max_memory"] = max_memory

    # Multi-GPU sharding via device_map="auto" accommodates the ~65 GB BF16 weights of Qwen3-VL-32B.
    model = Qwen3VLForConditionalGeneration.from_pretrained(MODEL_NAME, **load_kwargs)
    model.eval()


@app.on_event("startup")
def startup_event():
    load_model()


def build_messages(image_path: str, prompt: str):
    return [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image_path},
                {"type": "text", "text": prompt},
            ],
        }
    ]


def run_inference(
    image_path: str,
    prompt: str,
    max_new_tokens: int = 512,
    temperature: float = 0.2,
    top_p: float = 0.9,
    do_sample: bool = False,
) -> str:
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image not found: {image_path}")

    messages = build_messages(image_path, prompt)

    text = processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )

    image = Image.open(image_path).convert("RGB")

    inputs = processor(
        text=[text],
        images=[image],
        padding=True,
        return_tensors="pt",
    )

    input_device = next(model.parameters()).device
    inputs = {k: v.to(input_device) if hasattr(v, "to") else v for k, v in inputs.items()}

    with torch.no_grad():
        generated_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=do_sample,
            temperature=temperature if do_sample else None,
            top_p=top_p if do_sample else None,
        )

    # Retain only newly generated tokens beyond the prompt prefix
    generated_ids_trimmed = [
        out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs["input_ids"], generated_ids)
    ]

    output_text = processor.batch_decode(
        generated_ids_trimmed,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )[0]

    return output_text.strip()


@app.get("/health")
def health():
    return {"status": "ok", "model": MODEL_NAME, "device_map": DEVICE_MAP}


@app.post("/generate", response_model=GenerateResponse)
def generate(req: GenerateRequest):
    try:
        output = run_inference(
            image_path=req.image_path,
            prompt=req.prompt,
            max_new_tokens=req.max_new_tokens,
            temperature=req.temperature,
            top_p=req.top_p,
            do_sample=req.do_sample,
        )
        return GenerateResponse(response=output)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
