"""Mixed ActorBuffer unrolls must match independent real-observation clocks."""
from collections import namedtuple
from types import SimpleNamespace
import copy
import pytest
import torch
from thinker.actor_net import ActorNetSingle, RNNEncoder

Env=namedtuple('ClockEnv','step_status real_states real_transition search_state_reset')

def model(recurrent):
    net=ActorNetSingle.__new__(ActorNetSingle);torch.nn.Module.__init__(net)
    net.dynamic_search=True;net.real_state_rnn=recurrent;net.real_state_ch=-1
    net.float16=False;net.record_state=False;net.normalize=lambda x:x
    net.real_state_encoder=torch.nn.Sequential(torch.nn.Linear(3,4),torch.nn.Tanh())
    if recurrent:
        flags=SimpleNamespace(tran_dim=4,tran_layer_n=1,tran_lstm_no_attn=True,
                              tran_mem_n=4,tran_head_n=1,tran_attn_b=0,tran_t=1)
        net.r_encoder_rnn=RNNEncoder(4,flags)
        rs=net.r_encoder_rnn.initial_state(3);n=len(rs)
    else:rs=();n=0
    net.state_idx=dict(r=slice(0,n),pre_encoded_real_state=slice(n,n+1),encoded_real_state=slice(n+1,n+2))
    return net,rs+(torch.randn(3,4),torch.randn(3,4))

@pytest.mark.parametrize('recurrent',[False,True])
@pytest.mark.parametrize('input_grad',[False,True])
def test_mixed_clocks_match_independent_stream_values_states_and_gradients(recurrent,input_grad):
    torch.manual_seed(1701);net,core=model(recurrent);ref=copy.deepcopy(net)
    # Different unroll offsets, initial cached root, and a never-updated stream.
    clock=torch.tensor([[0,1,0],[1,0,0],[0,0,0],[0,1,0],[1,0,0]],dtype=torch.bool)
    reset=torch.zeros_like(clock);reset[2,1]=True
    frames=torch.randn(5,3,3,requires_grad=input_grad);other=frames.detach().clone().requires_grad_(input_grad)
    core=tuple(x.detach().requires_grad_() for x in core);other_core=tuple(x.detach().clone().requires_grad_() for x in core)
    done=torch.zeros_like(clock);done[3,1]=True
    env=Env(torch.ones(5,3,dtype=torch.long),frames,clock,reset)
    got=net.compute_encoded_real_state(env,core,done)
    pieces=[]
    for b in range(3):
        single=Env(env.step_status[:,b:b+1],other[:,b:b+1],clock[:,b:b+1],reset[:,b:b+1])
        pieces.append(ref.compute_encoded_real_state(single,tuple(x[b:b+1] for x in other_core),done[:,b:b+1]))
    expected=[]
    for i in (0,1):expected.append(torch.cat([p[i].reshape(5,1,-1) for p in pieces],1).flatten(0,1))
    for i in (0,1):torch.testing.assert_close(got[i],expected[i])
    if recurrent:
        for i,s in enumerate(got[2]):torch.testing.assert_close(s,torch.cat([p[2][i] for p in pieces]))
    regs=torch.cat([p[3] if torch.is_tensor(p[3]) else torch.zeros(5,1) for p in pieces],1)
    torch.testing.assert_close(got[3],regs)
    loss=got[0].square().sum()+got[1].square().sum()+got[3].sum()
    loss_ref=expected[0].square().sum()+expected[1].square().sum()+regs.sum()
    inputs=list(net.parameters())+list(core)+([frames] if input_grad else [])
    refs=list(ref.parameters())+list(other_core)+([other] if input_grad else [])
    grads=torch.autograd.grad(loss,inputs,create_graph=True,allow_unused=True)
    grads_ref=torch.autograd.grad(loss_ref,refs,create_graph=True,allow_unused=True)
    for g,h in zip(grads,grads_ref):
        assert (g is None)==(h is None)
        if g is not None:torch.testing.assert_close(g,h,rtol=2e-5,atol=2e-6)
    # Higher-order meta learning also differentiates through the encoder.
    second=torch.autograd.grad(sum(g.square().sum() for g in grads if g is not None),tuple(net.parameters()),allow_unused=True)
    second_ref=torch.autograd.grad(sum(g.square().sum() for g in grads_ref if g is not None),tuple(ref.parameters()),allow_unused=True)
    for g,h in zip(second,second_ref):
        assert (g is None)==(h is None)
        if g is not None:torch.testing.assert_close(g,h,rtol=3e-5,atol=1e-5)
