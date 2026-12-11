"""Reusable Native preparation still follows changing values and byte budgets."""

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.linalg import expm

import hilbera as hb
from hilbera import _core
from hilbera.numerics.coordinates import export_array, upload_array
from hilbera.numerics.execution import execution


def test_raw_and_endpoint_bound_models_share_native_preparation():
    exe=execution("native",precision="fp64")
    exe._native.clear()
    left=hb.HilbertSpace(hb.Ket(),hb.Ket())
    right=hb.HilbertSpace(hb.Ket(),hb.Ket(),hb.Ket())
    space=left & right
    model=hb.coherent(hb.operator([[.1,.3],[.3,.2]],source=left))
    model+=hb.dissipator(.2*(right.basis[0] @ hb.dag(right.basis[1])))
    raw=_core.prepare_native(exe._native,model._native,space._native)
    placed=_core.prepare_native(exe._native,model._on(space)._native)
    assert raw is placed
    # Ordinary evolution uses that same canonical mathematical binding; its
    # local preparations remain usable with a different numerical input.
    for ket in (hb.joint(left.basis[0], right.basis[1]),hb.joint(left.basis[1], right.basis[0])):
        hb.evolve(ket,model,.13,backend="native",precision="fp64")
        assert _core.prepare_native(exe._native,model._native,space._native) is raw


def test_amplitude_closure_shares_the_proved_relation_across_states():
    space=hb.HilbertSpace(*(hb.Ket() for _ in range(6)))
    a,b,c,_,e,_=space.basis
    model=(hb.coherent(a @ hb.dag(b)+b @ hb.dag(a))
           +hb.dissipator(c @ hb.dag(b)))._on(space)
    relation=_core.generator_relations(
        model._native.coherent,model._native.collapse)
    first=_core.model_amplitude_closure(relation,6,frozenset({(0,0)}))
    assert set(first)=={(0,0),(1,0),(2,0)}
    assert _core.model_amplitude_closure(relation,6,frozenset({(0,0)})) is first
    isolated=_core.model_amplitude_closure(relation,6,frozenset({(4,0)}))
    assert set(isolated)=={(4,0)}
    assert _core.model_amplitude_closure(relation,6,None) is None
    # Reusing geometry never reuses the previous state's amplitudes.
    for initial in (a,(a+1j*b)/np.sqrt(2),e):
        actual=hb.matrix(hb.evolve(initial,model,.17,backend="native",precision="fp64"))
        h=hb.matrix(model.hamiltonian);l=hb.matrix(c @ hb.dag(b));identity=np.eye(6)
        loss=l.conj().T@l
        g=-1j*(np.kron(identity,h)-np.kron(h.T,identity))
        g+=np.kron(l.conj(),l)-.5*(np.kron(identity,loss)+np.kron(loss.T,identity))
        v=hb.matrix(initial).ravel()
        expected=(expm(.17*g)@np.outer(v,v.conj()).ravel(order="F")).reshape(6,6,order="F")
        assert_allclose(actual,expected,atol=2e-12)


@pytest.mark.parametrize("precision", ["fp32", "fp64"])
def test_density_cache_accounts_for_lazy_dense_propagator(precision):
    exe = execution("native", precision=precision)
    exe._native.clear()
    space = hb.HilbertSpace(hb.Ket(), hb.Ket())
    g, e = space.basis
    h = np.array([[0.0, 0.7], [0.7, 0.2]])
    l = np.array([[0.0, 0.3], [0.0, 0.0]])
    model = hb.coherent(hb.operator(h, source=space)) + hb.dissipator(0.3*(g @ hb.dag(e)))
    prepared = _core.prepare_native(exe._native, model._native)
    layout = _core.DensityCoordinates(space._native)
    plan = _core.prepare_density(prepared, layout, ())
    assert plan.strategy == "dense"
    before_plan = plan.storage_bytes
    before_cache = _core.density_cache_info(exe._native)
    options = _core.Options(0.0, 0.37, *exe.tolerances, np.inf)
    actual = export_array(exe, plan.matrix(options))
    after_plan = plan.storage_bytes
    after_cache = _core.density_cache_info(exe._native)
    # HarmonicFlow's retained matrix used to be invisible to this budget.
    assert after_plan >= before_plan + 16*(8 if exe.fp32 else 16)
    assert after_cache[0] == before_cache[0]
    assert after_cache[1] - before_cache[1] == after_plan - before_plan
    identity = np.eye(2)
    loss = l.conj().T @ l
    generator = -1j*(np.kron(identity, h)-np.kron(h.T, identity))
    generator += np.kron(l.conj(), l)-0.5*(np.kron(identity, loss)+np.kron(loss.T, identity))
    assert_allclose(actual, expm(0.37*generator), atol=2e-6 if exe.fp32 else 2e-12)
    plan.matrix(options)
    assert _core.density_cache_info(exe._native) == after_cache


@pytest.mark.parametrize("precision", ["fp32", "fp64"])
def test_restricted_kernel_reuses_proof_and_respects_request_budget(precision):
    exe = execution("native", precision=precision)
    exe._native.clear()
    space = hb.HilbertSpace(*(hb.Ket() for _ in range(3)))
    h = np.array([[0.0, 0.4, 0.0], [0.4, 0.1, 0.0], [0.0, 0.0, 1.2]])
    model = hb.coherent(hb.operator(h, source=space))
    prepared = _core.prepare_native(exe._native, model._native)
    compact = prepared.full.restricted([0, 1])
    assert compact is not None
    assert prepared.full.restricted([0, 1]) is compact
    assert prepared.full.restricted([0, 1], 1) is None
    assert prepared.full.restricted([0, 2]) is None
    options = _core.Options(0.0, 0.23, *exe.tolerances, np.inf)
    for values in (np.array([1.0, 0.0]), np.array([1.0, 1j])/np.sqrt(2)):
        actual = export_array(exe, compact.coherent(upload_array(exe, values[:, None]), options))
        expected = expm(-0.23j*h[:2, :2]) @ values
        assert_allclose(actual[:, 0], expected, atol=2e-6 if exe.fp32 else 2e-12)


def test_coordinate_map_upload_is_shared_across_values_and_solve():
    context = execution("native", precision="fp64")._native
    context.clear()
    space = hb.HilbertSpace(hb.Ket(), hb.Ket())
    coefficients = np.array([[1, 0, 0, .1j], [0, 2, .2, 0], [0, .1, 3, 0], [.2, 0, 0, 4]], complex)
    mapping = hb.operator_map(coefficients, source=space)
    for entries in (np.eye(2), np.array([[1j, 2], [-.5j, 3]])):
        state = hb.operator(entries, source=space)
        mapped = mapping @ state
        expected = coefficients @ entries.ravel(order="F")
        assert_allclose(hb.matrix(mapped).ravel(order="F"), expected)
        assert_allclose(hb.matrix(hb.solve(mapping, mapped)), entries, atol=1e-14)
    info = context.map_cache_info
    assert info["materializations"]["coordinates"] == 1
    assert info["matrices"] == info["factors"] == info["factorizations"] == 1


def test_restricted_cache_charges_direct_core_endpoint_growth():
    exe=execution("native",precision="fp64")
    exe._native.clear()
    active=192
    space=hb.HilbertSpace(*(hb.Ket() for _ in range(active+8)))
    block=np.array([[0.,.4],[.4,.1]])
    h=np.zeros((active+8,active+8))
    h[:active,:active]=np.kron(np.eye(active//2),block)
    prepared=_core.prepare_native(exe._native,hb.coherent(hb.operator(h,source=space))._native)
    identity=upload_array(exe,np.eye(active+1))
    selections=[]
    for tail in range(active,active+8):
        selected=list(range(active))+[tail]
        compact=prepared.full.restricted(selected)
        selections.append(compact)
        core=compact.core
        before=prepared.full.restricted_cache_info[1]
        for duration in (.1,.2,.3,.4):
            result=core.coherent(identity,_core.Options(0.,duration,1e-9,1e-11,np.inf))
        count,retained=prepared.full.restricted_cache_info
        assert retained<=16*1024*1024
        if tail==active:
            assert retained>=before+4*(active+1)**2*16
            expected=np.eye(active+1,dtype=complex)
            expected[:active,:active]=np.kron(np.eye(active//2),expm(-.4j*block))
            assert_allclose(export_array(exe,result),expected,atol=2e-12)
    # The external handles above still own their numerical results safely,
    # but the parent cache must evict rather than silently exceed its budget.
    assert count<8
    assert prepared.full.restricted(list(range(active))+[active]) is not selections[0]


def test_model_cache_tracks_direct_core_and_waiting_retention():
    exe=execution("native",precision="fp64")
    exe._native.clear()
    space=hb.HilbertSpace(hb.Ket(),hb.Ket())
    h=np.array([[0.,.4],[.4,.1]])
    l=np.array([[0.,.3],[0.,0.]])
    model=hb.coherent(hb.operator(h,source=space))+hb.dissipator(hb.operator(l,source=space))
    prepared=_core.prepare_native(exe._native,model._native)
    initial=_core.model_cache_info(exe._native)
    assert initial[0]==1 and 0<initial[1]<256*1024*1024
    core=prepared.full.core
    assert _core.model_cache_info(exe._native)[1]>initial[1]
    options=_core.Options(0.,.23,1e-9,1e-11,np.inf)
    before_model=prepared.storage_bytes
    before_cache=_core.model_cache_info(exe._native)[1]
    actual=core.coherent(upload_array(exe,np.eye(2)),options)
    assert_allclose(export_array(exe,actual),expm(-.23j*h),atol=2e-12)
    after_cache=_core.model_cache_info(exe._native)[1]
    assert after_cache>before_cache
    assert after_cache-before_cache==prepared.storage_bytes-before_model
    core.coherent(upload_array(exe,np.eye(2)),options)
    assert _core.model_cache_info(exe._native)[1]==after_cache

    before_cache=_core.model_cache_info(exe._native)[1]
    flow=prepared.full.waiting(.23)
    assert flow is not None
    assert _core.model_cache_info(exe._native)[1]>before_cache
    before_model=prepared.storage_bytes
    before_cache=_core.model_cache_info(exe._native)[1]
    value=np.array([[1.],[1j]])/np.sqrt(2)
    actual=flow.propagate(upload_array(exe,value),options)
    assert_allclose(export_array(exe,actual),expm(.23*(-1j*h-.5*l.conj().T@l))@value,atol=2e-12)
    assert _core.model_cache_info(exe._native)[1]-before_cache==prepared.storage_bytes-before_model
    assert prepared.storage_bytes>before_model


def test_model_cache_tracks_local_component_core_without_joint_preparation():
    exe=execution("native",precision="fp64")
    exe._native.clear()
    left=hb.HilbertSpace(hb.Ket(),hb.Ket())
    right=hb.HilbertSpace(hb.Ket(),hb.Ket(),hb.Ket())
    local=(np.array([[0.,.4],[.4,.1]]),np.array([[.1,.2,0.],[.2,.3,.1],[0.,.1,-.2]]))
    model=hb.coherent(hb.operator(local[0],source=left))+hb.coherent(hb.operator(local[1],source=right))
    prepared=_core.prepare_native(exe._native,model._native,(left&right)._native)
    assert len(prepared.components)==2
    full_before=prepared.full.storage_bytes
    for axes,kernel,_ in prepared.components:
        h=local[axes[0]]
        before_model=prepared.storage_bytes
        before_cache=_core.model_cache_info(exe._native)[1]
        actual=kernel.core.coherent(upload_array(exe,np.eye(len(h))),_core.Options(0.,.17,1e-9,1e-11,np.inf))
        assert_allclose(export_array(exe,actual),expm(-.17j*h),atol=2e-12)
        assert prepared.storage_bytes>before_model
        assert _core.model_cache_info(exe._native)[1]-before_cache==prepared.storage_bytes-before_model
    assert prepared.full.storage_bytes==full_before


def test_density_cache_counts_shared_kernel_once_and_observes_direct_core():
    exe=execution("native",precision="fp64")
    exe._native.clear()
    space=hb.HilbertSpace(hb.Ket(),hb.Ket(),hb.Ket())
    h=np.array([[0.,.4,0.],[.4,.1,0.],[0.,0.,.7]])
    model=hb.coherent(hb.operator(h,source=space))
    prepared=_core.prepare_native(exe._native,model._native)
    full=_core.prepare_density(prepared,_core.DensityCoordinates(space._native),())
    compact=_core.prepare_density(prepared,_core.DensityCoordinates(space._native,[0,1,3,4]),())
    assert full is not compact
    assert _core.density_cache_info(exe._native,False)[0]==2
    before_kernel=prepared.full.storage_bytes
    before_cache=_core.density_cache_info(exe._native,False)[1]
    actual=prepared.full.core.coherent(upload_array(exe,np.eye(3)),_core.Options(0.,.19,1e-9,1e-11,np.inf))
    growth=prepared.full.storage_bytes-before_kernel
    assert growth>0
    # Reading this snapshot cannot refresh the pool: the direct core growth
    # notification itself must already have charged the one shared owner.
    assert _core.density_cache_info(exe._native,False)[1]-before_cache==growth
    assert_allclose(export_array(exe,actual),expm(-.19j*h),atol=2e-12)


def test_model_eviction_preserves_external_numerical_handles():
    exe=execution("native",precision="fp64")
    exe._native.clear()
    space=hb.HilbertSpace(hb.Ket(),hb.Ket())
    h=np.array([[0.,.4],[.4,.1]])
    operator=hb.operator(h,source=space)
    model=hb.coherent(operator)
    first=_core.prepare_native(exe._native,model._native)
    core=first.full.core
    identity=upload_array(exe,np.eye(2))
    options=_core.Options(0.,.13,1e-9,1e-11,np.inf)
    core.coherent(identity,options)
    for index in range(32):
        other=hb.coherent((2.+index/10)*operator)
        _core.prepare_native(exe._native,other._native).full.core.coherent(identity,options)
    count,retained=_core.model_cache_info(exe._native)
    assert count==32 and 0<retained<=256*1024*1024
    assert _core.prepare_native(exe._native,model._native) is not first
    assert_allclose(export_array(exe,core.coherent(identity,options)),expm(-.13j*h),atol=2e-12)
    exe._native.clear()
    assert _core.model_cache_info(exe._native)==(0,0)
    assert_allclose(export_array(exe,core.coherent(identity,options)),expm(-.13j*h),atol=2e-12)
