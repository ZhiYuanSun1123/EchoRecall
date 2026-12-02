"""MOSS-Audio-8B-Instruct self-screening and matched MMAR re-listening."""
from functools import partial
import sys
from pathlib import Path
import mmar_eval as run
import torch
from common import SYSTEM, SEED

MODEL = Path("/mnt/a11/sunzy25/Model/openmoss/MOSS-Audio-8B-Instruct")
sys.path.insert(0, str(MODEL / "runtime"))
from src.modeling_moss_audio import MossAudioModel
from src.processing_moss_audio import MossAudioProcessor

run.out = run.base / "results" / "moss8b-instruct-own-aria-matched-review-v1"


class Engine:
    def __init__(self):
        self.torch = torch
        torch.manual_seed(SEED)
        self.processor = MossAudioProcessor.from_pretrained(str(MODEL), enable_time_marker=True)
        self.model, info = MossAudioModel.from_pretrained(
            str(MODEL), dtype=torch.bfloat16, local_files_only=True,
            device_map={"": "cuda:0"}, output_loading_info=True)
        if any(info.get(k) for k in ("missing_keys", "mismatched_keys", "error_msgs")):
            raise RuntimeError(str(info))
        self.model.eval()
        self.model.lm_head.register_forward_pre_hook(lambda module, args: (args[0][:, -1:, :],))
        assert self.processor.config.mel_sr == 16000

    def encode(self, prompt, audio):
        inputs = self.processor(text=prompt, audios=[audio], return_tensors="pt").to(self.model.device)
        inputs["audio_data"] = inputs["audio_data"].to(self.model.dtype)
        inputs["audio_input_mask"] = inputs.input_ids == self.processor.audio_token_id
        assert inputs.audio_input_mask.any()
        return inputs

    def call(self, prompt, cap, audio):
        inputs = self.encode(SYSTEM+"\n"+prompt, audio)
        with torch.inference_mode():
            generated = self.model.generate(**inputs, max_new_tokens=cap, do_sample=False, use_cache=True)
        output = self.processor.decode(generated[0, inputs.input_ids.shape[1]:], skip_special_tokens=True)
        return dict(output=output, audio_samples=len(audio))


if __name__ == "__main__":
    run.main(Engine, partial(run.select_ids, returns_prompt=True), include_direct=False, review_baseline=True)
