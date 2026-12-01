import torch
from scripts.benchmark_m47_12 import selective_checkpoint, tensor_error, policy


def test_selective_checkpoint_preserves_block_call():
    first, second = object(), object()
    seen = []
    def original(fn, *args, **kwargs):
        seen.append(kwargs)
        return fn(*args)
    def a(x, *, fixed_block=first):
        return x * 2
    def b(x, *, fixed_block=second):
        return x * 3
    call = selective_checkpoint(original, {id(first)})
    x = torch.tensor(2.0, requires_grad=True)
    (call(a,x,use_reentrant=False)+call(b,x,use_reentrant=False)).backward()
    assert x.grad.item()==5.0
    assert seen==[{"use_reentrant":False}]


def test_precision_policy_and_error():
    assert not policy("baseline")["amp"]
    assert policy("bf16_selective")["retained_layers"]==[0,2]
    ref={kind:{"x":torch.tensor([1.,2.])} for kind in ("gradients","parameters")}
    assert tensor_error(ref,ref)["gradients"]["relative_l2"]==0.0
