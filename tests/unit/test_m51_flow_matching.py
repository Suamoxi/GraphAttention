from dataclasses import replace
import math
import pytest
import torch

from graph_attention.data import SyntheticMeshDataset
from graph_attention.tasks import FlowMatchingTask
from graph_attention.tasks.m51_flow_matching import (
    MeanFluctuationFlowMatchingTask,TrigonometricFlowMatchingTask,
)
from graph_attention.tasks.mean_projection import SpatialMeanProjection


def synthetic():
    dataset=SyntheticMeshDataset(num_samples=2,spatial_dim=2,seed=7)
    task=FlowMatchingTask(state_fields=("rho","momentum"))
    return task.pack_and_prepare([dataset[0],dataset[1]],dataset.field_catalog)


def test_trig_target_and_endpoints():
    b=synthetic()
    task=TrigonometricFlowMatchingTask(state_fields=("rho","momentum"))
    x0=torch.randn(b.inputs.shape,generator=torch.Generator().manual_seed(4))
    times=torch.tensor([0.3,0.7])
    t=times[b.batch_index,None]
    problem=task.prescribed_problem(b,times,x0)
    torch.testing.assert_close(problem.inputs,torch.cos(math.pi*t/2)*x0+torch.sin(math.pi*t/2)*b.inputs)
    torch.testing.assert_close(problem.targets,math.pi/2*(-torch.sin(math.pi*t/2)*x0+torch.cos(math.pi*t/2)*b.inputs))
    for endpoint,expected in [(0.,x0),(1.,b.inputs)]:
        torch.testing.assert_close(task.prescribed_problem(b,torch.full((2,),endpoint),x0).inputs,
                                   expected,atol=0,rtol=0)
    h=1e-3
    numerical=(task.prescribed_problem(b,times+h,x0).inputs-task.prescribed_problem(b,times-h,x0).inputs)/(2*h)
    torch.testing.assert_close(numerical,problem.targets,atol=5e-4,rtol=5e-4)
    with pytest.raises(ValueError,match="deterministic ODE"):
        task.sampler_name(steps=50,method="flow_sde")


def mean_task_and_batch():
    b=synthetic()
    x=torch.randn((len(b.inputs),5),generator=torch.Generator().manual_seed(8))
    # Synthetic batch for the task contract: explicit nonuniform quadrature.
    packed=replace(b.source,node_weights=torch.linspace(1.,2.,len(x)))
    channels=("rho.value","rhou.x","rhov.y","rhow.z","rhoE.value")
    b=replace(b,source=packed,inputs=x,targets=x.clone(),input_channels=channels,target_channels=channels)
    task=MeanFluctuationFlowMatchingTask(state_fields=("rho","rhou","rhov","rhow","rhoE"),
        physical_nondimensionalization=True,global_condition_center=(0.,0.,0.,0.),
        global_condition_scale=(0.1,0.2,0.3,0.4),fixed_density_mean_standardized=0.)
    return task,b


class ConstantModel(torch.nn.Module):
    def forward(self,state,**kwargs):
        # A purely global predicted velocity should be entirely projected out.
        return torch.ones_like(state)*7.


def test_mean_task_training_projection_and_conditioning():
    task,b=mean_task_and_batch()
    p=SpatialMeanProjection(b)
    problem=task.make_training_problem(b,generator=torch.Generator().manual_seed(12))
    torch.testing.assert_close(p.means(problem.inputs),torch.zeros((2,5)),atol=2e-6,rtol=0)
    torch.testing.assert_close(p.means(problem.targets),torch.zeros((2,5)),atol=2e-6,rtol=0)
    torch.testing.assert_close(problem.conditioning[:,-5:-1],p.means(b.inputs)[:,1:]/torch.tensor([.1,.2,.3,.4]))
    pred=torch.randn(problem.targets.shape,requires_grad=True)
    loss=task.training_loss(pred,problem).mean
    loss.backward()
    assert torch.isfinite(pred.grad).all()
    # Raw global head offsets cannot affect the effective loss.
    torch.testing.assert_close(loss,task.training_loss(pred+3.,problem).mean,atol=1e-6,rtol=1e-6)


def test_mean_task_requires_independent_means_and_no_reference_leakage():
    task,b=mean_task_and_batch()
    p=SpatialMeanProjection(b)
    model=ConstantModel()
    requested=torch.tensor([[0.,1.,-2.,3.,1.],[0.,-1.,2.,1.,-2.]])
    with pytest.raises(ValueError,match="independently supplied"):
        task.sample_standardized(model,b,steps=3)
    y=task.sample_standardized(model,b,steps=3,target_means=requested,sampling_keys=("g0","g1"))
    changed=replace(b,inputs=b.inputs+99.,targets=b.targets-99.)
    other=task.sample_standardized(model,changed,steps=3,target_means=requested,sampling_keys=("g0","g1"))
    torch.testing.assert_close(y,other,rtol=0,atol=0)
    torch.testing.assert_close(p.means(y),requested,atol=2e-6,rtol=0)
    with pytest.raises(ValueError,match="density mean"):
        task.sample_standardized(model,b,steps=3,target_means=requested+1.)
