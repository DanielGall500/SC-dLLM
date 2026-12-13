"""Batch compatible native Tau requests while retaining per-request RNGs."""

import ast
from collections import defaultdict
import contextlib
import inspect
import time
from functools import lru_cache, partial
from types import SimpleNamespace

import torch
from transformers.cache_utils import DynamicCache

from . import tau

FUNCTIONS = ("posterior", "commit_from_posterior", "finish_local_block", "sample_sc_dllm_tau")


def yield_forward(native_forward, model, **kwargs):
    class Capture:
        def __call__(self, **normalized):
            return "forward", model, normalized
    # Reuse the complete native wrapper, including use_cache=True and its
    # default/null argument handling. Only its final model call is deferred.
    event = native_forward(Capture(), **kwargs)
    result = yield event
    return result


def yield_expectation(q, weight):
    result = yield "expectation", q, weight
    return result


@lru_cache(maxsize=1)
def compile_native():
    """Turn the native forward and embedding calls into scheduler yield points."""
    native = tau
    trees = []

    class Calls(ast.NodeTransformer):
        def visit_Call(self, node):
            self.generic_visit(node)
            if isinstance(node.func,ast.Name):
                name = node.func.id
                if name in ("_call_forward", "_embedding_expectation"):
                    node.func.id = {"_call_forward": "yield_forward",
                                    "_embedding_expectation": "yield_expectation"}[name]
                    return ast.copy_location(ast.YieldFrom(node), node)
                if name in FUNCTIONS:
                    return ast.copy_location(ast.YieldFrom(node), node)
            return node

    for name in FUNCTIONS:
        tree = ast.parse(inspect.getsource(getattr(native, name)))
        function = tree.body[0]
        function.decorator_list = []
        trees.append(Calls().visit(function))
    module = ast.fix_missing_locations(ast.Module(body=trees, type_ignores=[]))
    namespace = dict(native.__dict__, yield_forward=partial(yield_forward, native._call_forward),
                     yield_expectation=yield_expectation)
    exec(compile(module, "<batched-tau>", "exec"), namespace)
    return namespace["sample_sc_dllm_tau"]


def cache_key(cache):
    if cache is None or len(cache) == 0:
        return 0, 0
    return (len(cache),int(cache.get_seq_length()))


def merge_cache(caches):
    if all(cache is None or len(cache) == 0 for cache in caches):
        return None
    layers = len(caches[0])
    return DynamicCache.from_legacy_cache(tuple(
        (torch.cat([c[layer][0] for c in caches],dim=0),
         torch.cat([c[layer][1] for c in caches],dim=0)) for layer in range(layers)))


def split_cache(cache, size):
    if cache is None:
        return [None] * size
    return [DynamicCache.from_legacy_cache(tuple((cache[layer][0][row:row+1],
                                                cache[layer][1][row:row+1])
                                               for layer in range(len(cache)))) for row in range(size)]


def forward_key(event):
    _,_,kwargs=event
    source='inputs_embeds' if kwargs.get('inputs_embeds') is not None else 'input_ids'
    tensor=kwargs[source]
    return ('forward',source,tuple(tensor.shape[1:]),str(tensor.dtype),
            cache_key(kwargs.get('past_key_values')),kwargs['update_past_key_values'],kwargs['block_size'])


@torch.no_grad()
def generate_sc_dllm_batch(model, prompts, *, seed=2718, max_new_tokens=2048, return_rng=False,
                   max_blocks=None, threshold=0.9, mask_id=None, eos_id=None,
                   block_size=None, subblock_size=None, max_context=2048, sigma=None):
    """Run one true request cohort; only compatible model calls are coalesced."""
    sample = compile_native()
    resolved_block_size = int(block_size if block_size is not None else getattr(model.config, "bd_size", 32))
    resolved_subblock_size = int(
        subblock_size if subblock_size is not None else getattr(model.config, "subblock_size", 8)
    )
    device=model.get_input_embeddings().weight.device
    cuda=device.type=='cuda'
    if cuda:
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    began=time.perf_counter()
    states=[]
    pending={}
    frontiers={}
    results=[None]*len(prompts)
    shares=[0.0]*len(prompts)
    counters=[dict(actual_forward_calls=0,qE_calls=0,qE_positions=0,profile=False,
                   physical_forward_call_share=0.0,physical_qE_call_share=0.0) for _ in prompts]
    physical=dict(forward_calls=0,qE_calls=0,max_forward_batch=0,forward_rows=0,
                  max_qE_sequences=0)
    autocast=torch.autocast('cuda',dtype=torch.bfloat16) if cuda else contextlib.nullcontext()
    try:
        with autocast:
            for row,prompt in enumerate(prompts):
                ids=torch.as_tensor(prompt,dtype=torch.long,device=device)[None,:]
                coroutine=sample(model,ids,m=8,seed=seed,max_new_tokens=max_new_tokens,
                    release_threshold=threshold,fast_path=True,early_finish=False,
                    return_rng=return_rng,max_blocks=max_blocks,
                    mask_id=mask_id,eos_id=eos_id,
                    block_size=resolved_block_size,subblock_size=resolved_subblock_size,
                    max_context=max_context,sigma=sigma)
                states.append(coroutine)
                try:
                    pending[row]=next(coroutine)
                    frontiers[row]=forward_key(pending[row])[4][1]
                except StopIteration as stop:
                    results[row] = stop.value
            while pending:
                buckets=defaultdict(list)
                for row,event in pending.items():
                    key=forward_key(event) if event[0]=='forward' else ('expectation',event[2].data_ptr(),frontiers[row])
                    buckets[key].append(row)
                # Finish the oldest cache frontier before advancing newer ones.
                # Otherwise one slow view can pin an entire old batched KV buffer
                # while many later-generation buffers accumulate behind it.
                frontier=min(frontiers[row] for row in pending)
                eligible=[entry for entry in buckets.items() if frontiers[entry[1][0]]==frontier]
                key,rows=max(eligible,key=lambda entry:len(entry[1]))
                if cuda:
                    torch.cuda.synchronize(device)
                start=time.perf_counter()
                if key[0]=='forward':
                    events=[pending[row] for row in rows]
                    kwargs=dict(events[0][2])
                    source=key[1]
                    kwargs[source]=torch.cat([event[2][source] for event in events],dim=0)
                    if source=='inputs_embeds':
                        kwargs['progress']=torch.cat([event[2]['progress'] for event in events],dim=0)
                    caches=[event[2].get('past_key_values') for event in events]
                    kwargs['past_key_values']=merge_cache(caches) if len(rows)>1 else caches[0]
                    # Prefix/flush logits are discarded by the native sampler.
                    # Computing only their final position changes neither hidden states nor KV.
                    if kwargs['update_past_key_values']:
                        kwargs['logits_to_keep'] = 1
                    output=model(**kwargs)
                    out_cache=(split_cache(output.past_key_values,len(rows))
                               if kwargs['update_past_key_values'] else caches)
                    values=[SimpleNamespace(logits=output.logits[i:i+1],past_key_values=out_cache[i])
                            for i in range(len(rows))]
                    for row in rows:
                        counters[row]['actual_forward_calls']+=1
                        counters[row]['physical_forward_call_share']+=1/len(rows)
                    physical['forward_calls']+=1
                    physical['forward_rows']+=len(rows)
                    physical['max_forward_batch']=max(physical['max_forward_batch'],len(rows))
                    del output,kwargs,events,caches,out_cache
                else:
                    events=[pending[row] for row in rows]
                    sizes=[event[1].shape[0] for event in events]
                    q=torch.cat([event[1] for event in events],dim=0)
                    with torch.autocast(device_type=device.type,enabled=False):
                        expected=q.float() @ events[0][2].float()
                    values=list(expected.split(sizes,dim=0))
                    for row,size in zip(rows,sizes):
                        counters[row]['qE_calls']+=1
                        counters[row]['qE_positions']+=size
                        counters[row]['physical_qE_call_share']+=1/len(rows)
                    physical['qE_calls']+=1
                    physical['max_qE_sequences']=max(physical['max_qE_sequences'],len(rows))
                    del expected,q,events
                if cuda:
                    torch.cuda.synchronize(device)
                elapsed=time.perf_counter()-start
                for row,value in zip(rows,values):
                    shares[row]+=elapsed/len(rows)
                    pending.pop(row)
                    try:
                        pending[row]=states[row].send(value)
                        if pending[row][0] == 'forward':
                            frontiers[row] = forward_key(pending[row])[4][1]
                    except StopIteration as stop:
                        results[row] = stop.value
                del values,value
            if cuda:
                torch.cuda.synchronize(device)
            elapsed=time.perf_counter()-began
        overhead=max(0.0,elapsed-sum(shares))/max(1,len(prompts))
        peak=(torch.cuda.max_memory_allocated(device)/1e9 if cuda else None)
        reserved=(torch.cuda.max_memory_reserved(device)/1e9 if cuda else None)
        for row,result in enumerate(results):
            latency=result['elapsed_seconds']
            result.update(condition=f'Tau{float(threshold)}',seed=seed,threshold=threshold,
                block_size=resolved_block_size,subblock_size=resolved_subblock_size,prompt_tokens=len(prompts[row]),
                generated_tokens=len(result['generated_ids']),fast_path=True,
                elapsed_seconds=shares[row]+overhead,request_latency_seconds=latency,
                native_batch_seconds=elapsed,actual_batch_size=len(prompts),
                batching='cooperative native Tau; exact-shape batched forwards and qE',
                operation_counts=counters[row],gpu_peak_allocated_gb=peak,
                gpu_peak_reserved_gb=reserved,physical_batch_operations=physical.copy(),
                )
            result['tokens_per_second']=result['generated_tokens']/max(result['elapsed_seconds'],1e-12)
            keys=('soft_calls','interior_calls','discrete_finish_calls','early_switches',
                  'fallback','selections','multi_commit_calls')
            result['sampler_counts']={k:sum(b['diagnostics'][k] for b in result['blocks']) for k in keys}
            result['sampler_counts']['soft_call_fraction']=(result['sampler_counts']['soft_calls']/max(1,result['counts']['denoise']))
        return results,dict(seconds=elapsed,peak_allocated_gb=peak,peak_reserved_gb=reserved,
                            active_requests=len(prompts),**physical)
    finally:
        for coroutine in states:
            coroutine.close()
