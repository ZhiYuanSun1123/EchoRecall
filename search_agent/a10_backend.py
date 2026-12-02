"""Frozen local Qwen2.5-Omni Thinker; no downloaded models or paid APIs."""
import os
import time

from common import MODEL, SEED, SYSTEM, now


class Engine:
    def __init__(self):
        import torch
        import transformers
        from transformers import Qwen2_5OmniThinkerForConditionalGeneration, Qwen2_5OmniProcessor
        self.torch = torch
        torch.set_num_threads(2)
        torch.manual_seed(SEED)
        torch.backends.cuda.matmul.allow_tf32 = False
        if torch.cuda.device_count() != 3:
            raise RuntimeError('This direct a10 run must expose exactly three GPUs')
        if not all(torch.cuda.is_bf16_supported() for _ in range(3)):
            raise RuntimeError('BF16 unsupported')
        if os.environ.get('AUDIO_MEMORY_DIRECT_A10') != '1' or os.uname().nodename.split('.')[0] != 'a10':
            raise RuntimeError('User-authorized direct a10 execution required')
        self.dtype = torch.bfloat16
        self.processor = Qwen2_5OmniProcessor.from_pretrained(MODEL, local_files_only=True)
        self.model, info = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
            MODEL, torch_dtype=self.dtype, attn_implementation='sdpa',
            device_map='balanced', max_memory={i: '18GiB' for i in range(3)},
            local_files_only=True, output_loading_info=True)
        if info.get('missing_keys') or info.get('mismatched_keys') or info.get('error_msgs'):
            raise RuntimeError('Incomplete checkpoint: ' + str(info))
        placement = self.model.hf_device_map
        if any(str(v) in {'cpu', 'disk'} for v in placement.values()):
            raise RuntimeError('Unexpected CPU/disk model offload')
        self.device = self.model.get_input_embeddings().weight.device
        self.model.eval().requires_grad_(False)
        self.identity = dict(model=MODEL, torch=torch.__version__, transformers=transformers.__version__,
            precision='BF16', quantization=None, attention='sdpa', execution_mode='direct_a10', physical_gpu_indices=[3,4,5], pid=os.getpid(),
            slurm_job_id=os.environ.get('SLURM_JOB_ID'), slurm_job_gpus=os.environ.get('SLURM_JOB_GPUS'),
            visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
            devices=[torch.cuda.get_device_name(i) for i in range(3)],
            device_map={k: str(v) for k, v in placement.items()}, loading_info=info,
            parameter_dtypes=sorted({str(p.dtype) for p in self.model.parameters()}),
            trainable_parameters=sum(p.numel() for p in self.model.parameters() if p.requires_grad))

    def sync(self):
        for device in range(3):
            self.torch.cuda.synchronize(device)

    def call(self, prompt, cap, audio):
        torch = self.torch
        if audio is None:
            raise ValueError('Every experimental call must have the complete audio')
        messages = [
            {'role': 'system', 'content': [{'type': 'text', 'text': SYSTEM}]},
            {'role': 'user', 'content': [{'type': 'audio', 'audio': 'source-waveform'},
                                         {'type': 'text', 'text': prompt}]}]
        text = self.processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
        encoded = self.processor(text=text, audio=[audio], return_tensors='pt',
            audio_kwargs=dict(sampling_rate=16000, truncation=False, padding='longest'))
        frames = int(encoded['feature_attention_mask'].sum().item())
        expected = len(audio) // self.processor.feature_extractor.hop_length
        if frames < expected - 2:
            raise RuntimeError(f'Audio truncated: {frames} < {expected}')
        inputs = encoded.to(self.device)
        inputs = {k: v.to(dtype=self.dtype) if v.is_floating_point() else v for k, v in inputs.items()}
        length = inputs['input_ids'].shape[-1]
        text_config=getattr(self.model.config,'text_config',self.model.config)
        native_limit=getattr(text_config,'max_position_embeddings',None)
        if native_limit and length+cap>native_limit:
            raise RuntimeError(f'Full prompt exceeds native context window: {length}+{cap}>{native_limit}; no silent truncation')
        shapes = {k: list(v.shape) for k, v in inputs.items()}
        for d in [0, 1]:
            torch.cuda.reset_peak_memory_stats(d)
        self.sync()
        start = time.monotonic()
        print(f'{now()} generation_start cap={cap} audio={len(audio)/16000:.2f}s input={length}', flush=True)
        with torch.inference_mode():
            output = self.model.generate(**inputs, max_new_tokens=cap, do_sample=False,
                eos_token_id=self.processor.tokenizer.eos_token_id,
                pad_token_id=self.processor.tokenizer.pad_token_id, use_cache=True)
        self.sync()
        ids = output[0, length:]
        result = dict(prompt=prompt, output=self.processor.tokenizer.decode(ids, skip_special_tokens=True),
            input_tokens=length, output_tokens=len(ids), max_new_tokens=cap,
            hit_token_cap=len(ids) >= cap, audio_samples=len(audio), audio_feature_frames=frames,
            expected_audio_frames=expected, input_shapes=shapes, seconds=time.monotonic() - start,
            peak_gpu_bytes={str(d): torch.cuda.max_memory_allocated(d) for d in [0, 1]})
        print(f"{now()} generation_done tokens={len(ids)} seconds={result['seconds']:.2f}", flush=True)
        del output, ids, inputs, encoded
        return result
