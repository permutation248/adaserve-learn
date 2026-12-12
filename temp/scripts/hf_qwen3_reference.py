#!/usr/bin/env python3
"""Capture a short Transformers FP16 greedy reference for the native Qwen3 port."""

import argparse
import datetime as dt
import json
from pathlib import Path
import sys
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--expected', type=Path,
                        help='Optional recorded reference; compare full prompt/generated token IDs')
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f'Refusing to overwrite an existing reference: {args.output}')
    started_utc = dt.datetime.now(dt.timezone.utc).isoformat()
    started = time.monotonic()

    user_text = 'What is the capital of France? Answer in one short sentence.'
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    text = tokenizer.apply_chat_template(
        [{'role': 'user', 'content': user_text}], tokenize=False,
        add_generation_prompt=True, enable_thinking=False,
    )
    inputs = tokenizer(text, add_special_tokens=False, return_tensors='pt').to('cuda')
    model = AutoModelForCausalLM.from_pretrained(
        args.model, local_files_only=True, torch_dtype=torch.float16,
        attn_implementation='eager',
    ).to('cuda').eval()
    prompt_ids = inputs.input_ids[0].tolist()
    with torch.inference_mode():
        output = model.generate(**inputs, do_sample=False, max_new_tokens=8)
    generated_ids = output[0, len(prompt_ids):].tolist()
    if not generated_ids:
        raise RuntimeError('Reference model did not generate tokens')
    data = {
        'model': args.model.name, 'dtype': 'float16', 'attention': 'eager',
        'gpu': torch.cuda.get_device_name(0), 'user_text': user_text,
        'prompt': text, 'input_tokens': prompt_ids, 'generated_tokens': generated_ids,
        'output_text': tokenizer.decode(generated_ids, skip_special_tokens=True),
        'command_argv': [sys.executable, *sys.argv],
        'started_utc': started_utc,
        'finished_utc': dt.datetime.now(dt.timezone.utc).isoformat(),
        'wall_seconds_including_model_loading': time.monotonic() - started,
    }
    if args.expected:
        expected = json.loads(args.expected.read_text())
        checks = {
            'same_model_name': data['model'] == expected['model'],
            'same_prompt': data['prompt'] == expected['prompt'],
            'same_input_tokens': data['input_tokens'] == expected['input_tokens'],
            'same_generated_tokens': data['generated_tokens'] == expected['generated_tokens'],
            'terminated_at_eos': bool(generated_ids) and generated_ids[-1] in {151643, 151645},
        }
        data['reference_check'] = {'passed': all(checks.values()), 'checks': checks,
                                   'expected_file': str(args.expected)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as output_file:
        output_file.write(json.dumps(data, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(data, ensure_ascii=False), flush=True)
    if args.expected and not data['reference_check']['passed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
