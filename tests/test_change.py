import numpy as np
from PIL import Image
import pytest

from vlm_lab.change_gate import decide,route
from vlm_lab.change_track import fit,score,track,shift
from vlm_lab.change_results import evaluate,METHODS,speed
from vlm_lab.studio_io import validate,InvalidMedia


def fake_model(intercept=2.,enabled=True):
    data = dict(mean=[0.]*8,sd=[1.]*8,coef=[0.]*8+[intercept])
    return {k:dict(enabled=enabled,model=data) for k in ("device","light")}


def test_switch_word_order_and_time_scope():
    rule = route("Is the lamp on?",["No","Yes","Not clear"])
    assert rule==dict(path="light",on=1,off=0)
    assert route("Is the lamp off?",["No","Yes"])["on"]==0
    assert route("Is the lamp on at the end?",["No","Yes"])["path"]=="keep"
    assert route("灯亮了吗",["否","是"])["on"]==1
    assert route("Is the appliance connected to electricity?",["Yes","No"])["path"]=="keep"


def test_causal_question_cannot_infer_why_from_dark_frame():
    rule = route("Why did the lamp not turn on?",["It worked","It broke","No power"])
    observation = dict(features=[0.]*8,coverage=.9)
    result = decide(rule,[1.,2.,3.],observation,fake_model(-2.))
    assert result["reason"]=="cause"
    assert result["final"]==[1.,2.,3.]


@pytest.mark.parametrize("confidence,cover,enabled,reason",[
    (2.,.95,True,"change"),(.1,.99,True,"uncertain"),(2.,.1,True,"uncertain"),
    (2.,.95,False,"unreliable")])
def test_override_requires_spatial_and_validation_support(confidence,cover,enabled,reason):
    rule = route("Was the light on?",["yes","no"])
    ev = dict(features=[0.]*8,coverage=cover)
    x = decide(rule,[0.,1.],ev,fake_model(confidence,enabled))
    assert x["reason"]==reason
    assert np.argmax(x["final"])==(0 if reason=="change" else 1)


def test_semantic_partial_peak_does_not_overturn():
    rule = route("Where is this?",["kitchen","garden"])
    scores = [[.09,.14],[.08,.12],[.13,.08],[.12,.11]]
    x = decide(rule,[.2,0],scores)
    assert x["reason"]=="conflict" and x["final"]==[.2,0.]
    assert np.argmax(x["proposal"])==1
    y = decide(rule,[.2,0],scores[:2]*2)
    assert y["reason"]=="agreement" and np.argmax(y["final"])==1


def test_static_scene_is_finite_and_low_signal():
    im = Image.new("RGB",(72,60),(75,75,75))
    out = track([im]*8)
    assert max(map(abs,out["features"]))<1.e-6
    assert np.isfinite(out["curve"]).all()
    with pytest.raises(ValueError):
        track([im]*7)


def test_bright_patch_tracks_the_correct_time():
    scene = np.full((80,128),35,np.uint8)
    light = scene.copy()
    light[30:44,70:89]=254
    q = track([Image.fromarray(x) for x in [scene]*4+[light]*4])
    assert q["bright"]>=4 and q["dim"]<4
    assert q["features"][0]>.7 and len(q["points"])==8
    assert 70/128<q["points"][4][0]<89/128


def test_registration_recovers_small_camera_motion():
    a = np.random.default_rng(102).integers(0,256,(80,128),dtype=np.uint8)
    t,quality = shift(a,np.roll(a,(1,2),axis=(0,1)))
    assert np.allclose(t,[2,1],atol=.4) and quality>.3


def test_fixed_regularizer_and_constant_column():
    x = [[i]+[2]*7 for i in range(20)]
    head = fit(x,[0]*10+[1]*10)
    assert score(head,x[-1])>score(head,x[0])
    with pytest.raises(ValueError):
        fit(x,[0]*20)


def test_safety_checks():
    with pytest.raises(InvalidMedia):
        validate("video","guarded_only","Question?")
    with pytest.raises(InvalidMedia):
        validate("video","guarded","Question?\nA. Yes\nB. yes")
    with pytest.raises(ValueError):
        decide({"path":"visual"},[.1,0],np.full((4,2),np.nan))
    with pytest.raises(ValueError):
        speed([])


def test_repeated_questions_share_one_resampling_unit():
    def sample(label):
        s = {m:[1.,0.,0.] for m in METHODS}
        s["guarded"] = [0.,1.,0.]
        return dict(scores=s,reason="agreement",label=label)
    out = evaluate([dict(answers=[sample(x) for x in [0,1,1,1]])])
    assert out["lost"]["guarded"]==1 and out["fixed"]["guarded"]==3
    assert out["guarded_delta"]["four"]["ci"]==[50.,50.]


def test_posthoc_controls_keep_unsupported_answers_and_move_whole_clips():
    from vlm_lab.change_results import diagnostic, records
    stats = diagnostic(records()[:128])
    assert stats["constant_on"] == {"correct":108,"lost":7,"fixed":32}
    assert stats["shuffle"]["actual"] == 41
    assert stats["shuffle"]["n"] == 10000
