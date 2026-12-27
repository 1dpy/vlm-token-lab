"""Experiment 14: a single forward question map with a flat spatial reference."""
import numpy as np

from .evidence import make_plan


def choose(visual, attention):
    # Keep 22 cells/frame on average. Each frame still has a protected anchor.
    return make_plan(visual, attention, np.ones(512), (8, 8, 8), budget=176)
