from itertools import permutations as orders
import numpy as np
import pytest

from vlm_lab.balance import aligned,permutations,use_text,combine
from vlm_lab.studio_io import InvalidMedia,validate


def test_letter_bias_is_removed_by_alignment():
    for order in orders(("water","cloud","river","snow")):
        p = permutations(order)
        assert all(len({row[i] for row in p})==4 for i in range(4))
        content = np.array([len(x) for x in order])
        raw = [content[o]+np.array([8.,-3.,-4.,-1.]) for o in p]
        assert np.allclose(aligned(p,raw),content)


def test_binary_numeric_and_short_description():
    for words in (["yes","No.","unsure"],["是","否"],["1","2"]):
        assert not use_text(words)
    assert use_text(["at night","in daylight"])


def test_ties_and_reordering_are_canonical():
    for order in orders(["red","blue","green"]):
        p = permutations(order)
        raw = np.ones((3,3))
        ev = dict(gram=np.eye(8),query=np.zeros(8),direction=0,pair=False,matches=np.ones((8,3))*.5)
        out,idx,_ = combine(p,raw,ev,range(8),[0,2,4,7],True)
        assert order[idx]=="blue"
        assert max(out["final"])==0


def test_disabled_branch_ignores_strong_but_meaningless_scores():
    ev = dict(gram=np.eye(8),query=np.zeros(8),direction=0,pair=False,matches=np.tile([0.,1.],(8,1)))
    out,choice,_ = combine([[0,1],[1,0]],[[1,0],[0,1]],ev,range(8),[0,2,4,7],False)
    assert choice==0 and np.argmax(out["peak"])==1


def test_validation_and_cycle_guards():
    with pytest.raises(InvalidMedia):
        validate("video","balance_only","Question?\nA. left\nB. Left")
    with pytest.raises(ValueError):
        permutations(["blue","blue"])
    with pytest.raises(ValueError):
        aligned([[0,1],[0,1]],np.ones((2,2)))
    with pytest.raises(ValueError):
        aligned([[0,1],[1,0]],np.full((2,2),float("nan")))
