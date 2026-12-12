#!/usr/bin/env python3
"""Export Qwen2 and Qwen3 checkpoints in AdaServe's FP16 raw-weight format.

Equivalent mapping: FlexFlowLLAMA.convert_hf_weight_name and the C++ FileDataLoader at the pinned flexllm-aec commit.
No FlexFlow runtime or second native build is needed for this data conversion.
"""
import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open
from tokenizers import Tokenizer


def export_tokenizer(source, destination, qwen3):
    source_sha = hashlib.sha256(source.read_bytes()).hexdigest()
    if not qwen3:
        shutil.copyfile(source, destination)
    else:
        tokenizer = json.loads(source.read_text())
        merges = tokenizer['model']['merges']
        if merges and isinstance(merges[0], list):
            # The pinned native Rust tokenizer predates the tuple encoding.
            if any(len(pair) != 2 or any(' ' in part for part in pair) for pair in merges):
                raise ValueError('Unexpected Qwen3 BPE merge format')
            tokenizer['model']['merges'] = [' '.join(pair) for pair in merges]
            destination.write_text(json.dumps(tokenizer, ensure_ascii=False))
            original = Tokenizer.from_file(str(source))
            converted = Tokenizer.from_file(str(destination))
            probes = [
                '<|im_start|>user\nWhat is the capital of France? Answer in one short sentence.'
                '<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n',
                'Explain how a key-value cache speeds up autoregressive decoding.',
                'def clamp(x, low, high):\n    return max(low, min(x, high))',
                '草稿模型生成候选 token，目标模型进行验证。',
            ]
            for text in probes:
                if original.encode(text, add_special_tokens=False).ids != converted.encode(
                    text, add_special_tokens=False
                ).ids:
                    raise ValueError('Tokenizer conversion changed token IDs')
        else:
            shutil.copyfile(source, destination)
    return source_sha, hashlib.sha256(destination.read_bytes()).hexdigest()


def export(model_id, source_root, output_root, offline=False):
    model_name = model_id.split('/')[-1]
    legacy_local = source_root / model_name.lower()
    local = source_root / model_name
    if not local.exists() and legacy_local.exists():
        local = legacy_local
    if not offline:
        snapshot_download(repo_id=model_id, local_dir=str(local), allow_patterns=[
            '*.safetensors', '*.json', '*.txt', '*.model',
        ])
    cfg = json.loads((local / 'config.json').read_text())
    if cfg['architectures'] not in (['Qwen2ForCausalLM'], ['Qwen3ForCausalLM']):
        raise ValueError(f"Unsupported checkpoint architecture: {cfg['architectures']}")
    qwen3 = cfg['architectures'] == ['Qwen3ForCausalLM']
    key = model_id.lower()
    config_dir = output_root / 'configs' / key
    tokenizer_dir = output_root / 'tokenizers' / key
    weight_dir = output_root / 'weights' / key / 'half-precision'
    for d in [config_dir, tokenizer_dir, weight_dir]:
        d.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(local / 'config.json', config_dir / 'config.json')
    if (local / 'generation_config.json').is_file():
        shutil.copyfile(local / 'generation_config.json', config_dir / 'generation_config.json')
    for name in ['tokenizer_config.json', 'special_tokens_map.json',
                 'added_tokens.json', 'vocab.json', 'merges.txt', 'tokenizer.model']:
        if (local / name).is_file():
            shutil.copyfile(local / name, tokenizer_dir / name)
    source_tokenizer_sha, converted_tokenizer_sha = export_tokenizer(
        local / 'tokenizer.json', tokenizer_dir / 'tokenizer.json', qwen3
    )

    index = local / 'model.safetensors.index.json'
    if index.exists():
        weight_map = json.loads(index.read_text())['weight_map']
        shards = sorted(set(weight_map.values()))
    else:
        shards = [x.name for x in local.glob('*.safetensors')]
    assert shards, f'No safetensor weights in {local}'
    manifest = {'model_id': model_id, 'format': 'raw FP16 row-major, original AdaServe mapping',
                'source_directory': str(local), 'weights': {}}
    for shard in shards:
        with safe_open(str(local / shard), framework='pt', device='cpu') as src:
            for name in src.keys():
                dest_name = name.removeprefix('model.')
                tensor = src.get_tensor(name).to(dtype=torch.float16).contiguous()
                out = weight_dir / dest_name
                partial = out.with_name(out.name + '.part')
                tensor.numpy().tofile(str(partial))
                partial.replace(out)
                assert out.stat().st_size == tensor.numel() * 2
                manifest['weights'][dest_name] = {
                    'source': name, 'shape': list(tensor.shape),
                    'bytes': out.stat().st_size,
                }
    if 'lm_head.weight' not in manifest['weights']:
        assert cfg.get('tie_word_embeddings', False)
        src, dst = weight_dir / 'embed_tokens.weight', weight_dir / 'lm_head.weight'
        if dst.exists():
            dst.unlink()
        try:
            os.link(src, dst)
        except OSError:
            shutil.copyfile(src, dst)
        manifest['weights']['lm_head.weight'] = {
            **manifest['weights']['embed_tokens.weight'],
            'source': 'model.embed_tokens.weight (tied lm_head)',
        }
    hidden = cfg['hidden_size']
    intermediate = cfg['intermediate_size']
    head_dim = cfg.get('head_dim', hidden // cfg['num_attention_heads'])
    q_size = head_dim * cfg['num_attention_heads']
    kv_size = head_dim * cfg['num_key_value_heads']
    expected = {
        'embed_tokens.weight': (cfg['vocab_size'], hidden),
        'lm_head.weight': (cfg['vocab_size'], hidden),
        'norm.weight': (hidden,),
    }
    layer_weights = {
        'input_layernorm.weight': (hidden,),
        'post_attention_layernorm.weight': (hidden,),
        'self_attn.q_proj.weight': (q_size, hidden),
        'self_attn.k_proj.weight': (kv_size, hidden),
        'self_attn.v_proj.weight': (kv_size, hidden),
        'self_attn.o_proj.weight': (hidden, q_size),
        'mlp.gate_proj.weight': (intermediate, hidden),
        'mlp.up_proj.weight': (intermediate, hidden),
        'mlp.down_proj.weight': (hidden, intermediate),
    }
    if qwen3:
        layer_weights.update({
            'self_attn.q_norm.weight': (head_dim,),
            'self_attn.k_norm.weight': (head_dim,),
        })
    if cfg.get('attention_bias', not qwen3):
        layer_weights.update({
            'self_attn.q_proj.bias': (q_size,),
            'self_attn.k_proj.bias': (kv_size,),
            'self_attn.v_proj.bias': (kv_size,),
        })
    for i in range(cfg['num_hidden_layers']):
        expected.update({f'layers.{i}.{name}': shape for name, shape in layer_weights.items()})
    for name, shape in expected.items():
        actual = manifest['weights'].get(name, {}).get('shape')
        if actual != list(shape):
            raise ValueError(f'{model_id}: {name} has shape {actual}, expected {list(shape)}')
    manifest['source_tokenizer_sha256'] = source_tokenizer_sha
    manifest['tokenizer_sha256'] = converted_tokenizer_sha
    manifest['weight_bytes'] = sum(x['bytes'] for x in manifest['weights'].values())
    manifest_path = output_root / ('conversion-' + model_id.replace('/', '--') + '.json')
    manifest['architecture'] = cfg['architectures'][0]
    manifest['num_hidden_layers'] = cfg['num_hidden_layers']
    manifest['head_dim'] = head_dim
    manifest['tied_lm_head'] = cfg.get('tie_word_embeddings', False)
    temporary_manifest = manifest_path.with_suffix('.json.tmp')
    temporary_manifest.write_text(json.dumps(manifest, indent=2) + '\n')
    temporary_manifest.replace(manifest_path)
    print(json.dumps({'model': model_id, 'weight_bytes': manifest['weight_bytes'],
                      'manifest': str(manifest_path), 'status': 'converted'}, ensure_ascii=False), flush=True)
    return manifest


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--source-root', type=Path, required=True)
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument('--offline', action='store_true')
    parser.add_argument('model_ids', nargs='+')
    args = parser.parse_args()
    manifests = [export(m, args.source_root, args.output_root, args.offline) for m in args.model_ids]
    assert len({m['tokenizer_sha256'] for m in manifests}) == 1, 'Target/draft tokenizer mismatch'
