"""Direct two-GPU runner for the frozen ARIA question-stem ablation on a10."""
import os
import socket

import aria_questions_mmar as experiment
import torch
from backend import Engine as ShardedEngine
from common import MODEL, SEED
from qwen3b import select_ids
from transformers import Qwen2_5OmniProcessor, Qwen2_5OmniThinkerForConditionalGeneration


class LimitedEngine(ShardedEngine):
    def __init__(self):
        self.torch = torch
        self.dtype = torch.bfloat16
        if socket.gethostname().split('.')[0] != 'a10' or torch.cuda.device_count() != 2:
            raise RuntimeError("Expected two GPUs on a10")
        for device in range(2):
            total = torch.cuda.get_device_properties(device).total_memory
            torch.cuda.set_per_process_memory_fraction(9.75 * 1024**3 / total, device)
        torch.set_num_threads(2)
        torch.manual_seed(SEED)
        torch.backends.cuda.matmul.allow_tf32 = False
        self.processor = Qwen2_5OmniProcessor.from_pretrained(MODEL, local_files_only=True)
        self.model, info = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
            MODEL, torch_dtype=self.dtype, attn_implementation="sdpa", device_map="balanced",
            max_memory={0: "9GiB", 1: "9GiB"}, local_files_only=True, output_loading_info=True)
        if any(info.get(key) for key in ("missing_keys", "mismatched_keys", "error_msgs")):
            raise RuntimeError(str(info))
        self.device = self.model.get_input_embeddings().weight.device
        self.model.eval().requires_grad_(False)
        self.model.get_output_embeddings().register_forward_pre_hook(lambda m, x: (x[0][:, -1:, :],))
        for module in self.model.modules():
            if all(hasattr(module, n) for n in ("gate_proj", "up_proj", "down_proj")):
                module.forward = experiment.shared.chunked(module.forward, torch)
        print("loaded", os.environ["CUDA_VISIBLE_DEVICES"], flush=True)


if __name__ == "__main__":
    experiment.make_engine = lambda model: (LimitedEngine(), select_ids)
    experiment.main()
