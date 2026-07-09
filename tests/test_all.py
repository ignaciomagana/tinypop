import numpy as np, yaml
from scipy.special import logsumexp
from typer.testing import CliRunner
from tinypop.data import Event, EventSet, InjectionSet
from tinypop.io import write_hdf5, write_npz, model_from_config
from tinypop.models import *
from tinypop.likelihood import HyperLikelihood
from tinypop.diagnostics import *
from tinypop.cli import app


def basic():
    e=Event('e', {'x':np.array([0.2,0.4,0.6]), 'y':np.ones(3)}, np.zeros(3))
    ev=EventSet([e]); inj=InjectionSet({'x':np.array([0.2,0.4,0.6,0.8]), 'y':np.ones(4)}, np.zeros(4), 8)
    return ev, inj, Uniform('x','lo','hi')

def test_data_validation_and_roundtrip(tmp_path):
    import pytest
    with pytest.raises(ValueError): Event('bad', {'x':[1,2]}, [0])
    ev,inj,_=basic(); ev.require_columns(['x'])
    with pytest.raises(ValueError): InjectionSet({'x':[1,2]}, [0,0], 1)
    h=tmp_path/'d.h5'; n=tmp_path/'d.npz'; write_hdf5(h,ev,inj); write_npz(n,ev,inj)
    assert EventSet.from_hdf5(h).names==['e']; assert InjectionSet.from_hdf5(h).n_generated==8
    assert EventSet.from_npz(n).names==['e']; assert InjectionSet.from_npz(n).n_detected==4

def integ(model, params, col='x', lo=0, hi=1):
    x=np.linspace(lo,hi,20000); return np.trapz(np.exp(model.log_prob({col:x}, params)), x)

def test_models():
    assert abs(integ(Uniform('x','lo','hi'), {'lo':0,'hi':1})-1)<1e-3
    assert abs(integ(PowerLaw('x','a','lo','hi'), {'a':2,'lo':1,'hi':10}, lo=1, hi=10)-1)<1e-3
    assert abs(integ(PowerLaw('x','a','lo','hi'), {'a':1+1e-10,'lo':1,'hi':10}, lo=1, hi=10)-1)<1e-3
    assert np.isfinite(Gaussian('x','m','s').log_prob({'x':np.array([0.])},{'m':0,'s':1})).all()
    assert abs(integ(TruncatedGaussian('x','m','s','lo','hi'), {'m':0.5,'s':0.2,'lo':0,'hi':1})-1)<1e-3
    u=Uniform('x','lo','hi'); g=Gaussian('x','m','s'); prod=u*g; th={'x':np.array([0.2,0.5])}; p={'lo':0,'hi':1,'m':0,'s':1}
    assert np.allclose(prod.log_prob(th,p), u.log_prob(th,p)+g.log_prob(th,p))
    mix=MixtureModel([Gaussian('x','m1','s'), Gaussian('x','m2','s')], ['w1','w2'])
    assert np.isfinite(mix.log_prob(th, {'m1':0,'m2':1,'s':1,'w1':1,'w2':2})).all()

def test_likelihood_invariants():
    ev,inj,model=basic(); params={'lo':0,'hi':1}; like=HyperLikelihood(ev,inj,model)
    lw=model.log_prob(ev.events[0].theta(['x']), params)-ev.events[0].log_ref_prior
    assert np.isclose(like.event_log_terms(params)['e'], logsumexp(lw)-np.log(3))
    ilw=model.log_prob(inj.theta(['x']), params)-inj.log_draw_pdf
    assert np.isclose(like.selection_beta(params), np.exp(logsumexp(ilw)-np.log(8)))
    assert np.isclose(like.log_likelihood(params), sum(like.event_log_terms(params).values())-np.log(like.selection_beta(params)))
    ex=HyperLikelihood(ev,inj,model,'explicit',2.0); pp=dict(params, rate=3)
    assert np.isclose(ex.log_likelihood(pp), np.log(3)+sum(ex.event_log_terms(pp).values())-3*2*ex.selection_beta(pp))
    assert HyperLikelihood(ev,inj,Uniform('x','lo','hi')).log_likelihood({'lo':2,'hi':3}) == -np.inf
    assert np.isclose(HyperLikelihood(EventSet(list(reversed(ev.events))),inj,model).log_likelihood(params), like.log_likelihood(params))
    e2=Event('e', {'x':ev.events[0].samples['x'][::-1], 'y':np.ones(3)}, ev.events[0].log_ref_prior[::-1])
    assert np.isclose(HyperLikelihood(EventSet([e2]),inj,model).event_log_terms(params)['e'], like.event_log_terms(params)['e'])
    inj2=InjectionSet({'x':np.tile(inj.samples['x'],2), 'y':np.ones(8)}, np.tile(inj.log_draw_pdf,2), 16)
    assert np.isclose(HyperLikelihood(ev,inj2,model).selection_beta(params), like.selection_beta(params))

def test_diagnostics():
    assert effective_sample_size_from_log_weights(np.zeros(10)) == 10
    assert effective_sample_size_from_log_weights([0,-1000,-1000]) < 1.01
    assert max_weight_fraction_from_log_weights([0,-1000]) > .99
    ev=EventSet([Event('e', {'x':np.r_[0,np.ones(20)]}, np.zeros(21))]); inj=InjectionSet({'x':np.r_[0,np.ones(20)]}, np.zeros(21), 1000)
    rep=HyperLikelihood(ev,inj,Gaussian('x','m','s')).diagnostics({'m':0,'s':0.001})
    assert rep.warnings
    assert 'high relative MC error' in ' '.join(rep.selection.warnings)

def test_io_and_cli(tmp_path):
    cfg={'model':{'factors':[{'type':'uniform','column':'x','minimum':'lo','maximum':'hi'}]}}
    assert model_from_config(cfg).required_columns == ('x',)
    r=CliRunner(); h=tmp_path/'ex.h5'; res=r.invoke(app, ['simulate-example', str(h)]); assert res.exit_code==0 and h.exists()
    c=tmp_path/'c.yaml'; card=tmp_path/'card.yaml'
    cfg=yaml.safe_load(open('examples/config_minimal.yaml')); cfg['data']['file']=str(h); yaml.safe_dump(cfg, open(c,'w'))
    res=r.invoke(app, ['check', str(c), '--write-card', str(card)]); assert res.exit_code==0, res.output
    assert card.exists() and yaml.safe_load(open(card))['schema_version']=='0.1'
