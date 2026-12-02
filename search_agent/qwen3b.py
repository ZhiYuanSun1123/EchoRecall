"""Qwen2.5-Omni-3B self-screened ARIA memory and MMAR evaluation."""
import json
import mmar_eval as run
import torch
from transformers import Qwen2_5OmniProcessor, Qwen2_5OmniThinkerForConditionalGeneration
from common import SEED, SYSTEM

MODEL = "/mnt/a10/sunzy25/model/Qwen2.5-Omni-3B"
run.out = run.base / "results" / "qwen3b-own-aria-correct-v1"


class Engine:
    def __init__(self):
        self.torch = torch
        self.device = "cuda:0"
        self.dtype = torch.bfloat16
        torch.manual_seed(SEED)
        self.processor = Qwen2_5OmniProcessor.from_pretrained(MODEL, local_files_only=True)
        self.model, info = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
            MODEL, local_files_only=True, torch_dtype=self.dtype, attn_implementation="sdpa",
            device_map={"": self.device}, output_loading_info=True)
        if any(info.get(key) for key in ("missing_keys", "mismatched_keys", "error_msgs")):
            raise RuntimeError(str(info))
        self.model.eval()

    def call(self, prompt, cap, audio):
        messages = [dict(role="system", content=[dict(type="text", text=SYSTEM)]),
                    dict(role="user", content=[dict(type="audio", audio="source-waveform"),
                                               dict(type="text", text=prompt)])]
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(text=text, audio=[audio], return_tensors="pt",
                                audio_kwargs=dict(sampling_rate=16000,truncation=False,padding="longest")).to(self.device)
        assert inputs.feature_attention_mask.sum().item() >= len(audio)//self.processor.feature_extractor.hop_length-2
        for key, value in inputs.items():
            if value.is_floating_point():
                inputs[key] = value.to(self.dtype)
        with torch.inference_mode():
            ids = self.model.generate(**inputs, max_new_tokens=cap, do_sample=False,
                                      eos_token_id=self.processor.tokenizer.eos_token_id,
                                      pad_token_id=self.processor.tokenizer.pad_token_id)
        output = self.processor.tokenizer.decode(ids[0, inputs.input_ids.shape[1]:], skip_special_tokens=True)
        return dict(output=output, audio_samples=len(audio))


def select_ids(engine, audio, k, prompt):
    tokenizer = engine.processor.tokenizer
    messages = [dict(role="user",content=[dict(type="audio",audio="source-waveform"),dict(type="text",text=prompt)])]
    text = engine.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = engine.processor(text=text, audio=[audio], return_tensors="pt",
                              audio_kwargs=dict(sampling_rate=16000,truncation=False,padding="longest")).to(engine.device)
    frames = int(inputs["feature_attention_mask"].sum().item())
    assert frames >= len(audio)//engine.processor.feature_extractor.hop_length-2
    for key,value in inputs.items():
        if value.is_floating_point():
            inputs[key]=value.to(dtype=engine.dtype)
    cards = json.loads(prompt.split("\n", 1)[1])["candidates"]
    n = len(cards)
    if n < k:
        raise RuntimeError("Insufficient distinct candidates")
    # Each legal continuation encodes one candidate ID and a delimiter.
    prefix = inputs.input_ids.shape[1]
    pieces = {(pos, i): tokenizer.encode(("[" if pos == 0 else "")+str(i)+("]" if pos == k-1 else ","),add_special_tokens=False)
              for pos in range(k) for i in range(n)}
    def allowed(batch, ids):
        suffix = ids[prefix:].tolist()
        used = set()
        for pos in range(k):
            options = [(i,pieces[pos,i]) for i in range(n) if i not in used]
            complete = next(((i,t) for i,t in options if suffix[:len(t)] == t),None)
            if complete is None:
                return sorted({t[len(suffix)] for i,t in options if len(t)>len(suffix) and t[:len(suffix)]==suffix})
            i,t = complete
            used.add(i)
            suffix = suffix[len(t):]
        return [tokenizer.eos_token_id]
    with engine.torch.inference_mode():
        ids = engine.model.generate(**inputs, max_new_tokens=96, do_sample=False,
                                    prefix_allowed_tokens_fn=allowed,eos_token_id=tokenizer.eos_token_id)
    return tokenizer.decode(ids[0, inputs.input_ids.shape[1]:], skip_special_tokens=True).strip()

if __name__ == "__main__":
    run.main(Engine, select_ids, include_direct=False)
