import numpy as np
import pytest

from src.eval.metrics import accuracy, critical_recall, false_alarm_rate, macro_f1, top_k_recall

# 6 clips, 3 classes; class 0 is critical
Y = np.array([0, 0, 1, 1, 2, 2])
P = np.array([[0.9, 0.05, 0.05],    # right
              [0.2, 0.7, 0.1],      # missed critical
              [0.6, 0.3, 0.1],      # false alarm (>= 0.5)
              [0.1, 0.8, 0.1],      # right
              [0.4, 0.3, 0.3],      # top-1 critical but below tau
              [0.1, 0.2, 0.7]])     # right
PRED = P.argmax(axis=1)


def test_accuracy_and_f1():
    assert accuracy(Y, PRED) == pytest.approx(0.5)
    # per class F1: class0 P=1/3 R=1/2 -> 0.4; class1 0.5; class2 P=1 R=0.5 -> 2/3
    assert macro_f1(Y, PRED) == pytest.approx((0.4 + 0.5 + 2 / 3) / 3)


def test_critical_recall():
    assert critical_recall(Y, PRED, [0]) == pytest.approx(0.5)


def test_false_alarm_rate():
    assert false_alarm_rate(P, Y, [0], tau=0.5) == pytest.approx(0.25)
    assert false_alarm_rate(P, Y, [0], tau=0.3) == pytest.approx(0.5)


def test_top_k():
    assert top_k_recall(P, Y, k=3) == 1.0
