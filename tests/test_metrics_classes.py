import math

import numpy as np

from segmentation3d.classes import CLASS_NAMES, IGNORE_INDEX, PALETTE, RAW_TO_INDEX, class_table, colorize, remap_labels
from segmentation3d.metrics import confusion_matrix, iou_per_class, summarize


def test_confusion_matrix_ignores_negative_labels():
    y_true = np.array([0, 0, 1, 1, 2, -1])
    y_pred = np.array([0, 1, 1, 1, 0, 2])
    conf = confusion_matrix(y_true, y_pred, 3)
    np.testing.assert_array_equal(conf, [[1, 1, 0], [0, 2, 0], [1, 0, 0]])


def test_iou_and_summary_on_known_matrix():
    conf = np.array([[1, 1, 0], [0, 2, 0], [1, 0, 0]])
    iou = iou_per_class(conf)
    np.testing.assert_allclose(iou, [1 / 3, 2 / 3, 0.0])
    summary = summarize(conf)
    assert summary["overall_accuracy"] == 3 / 5
    assert math.isclose(summary["mean_iou"], (1 / 3 + 2 / 3 + 0) / 3)
    assert math.isclose(summary["mean_class_accuracy"], (0.5 + 1 + 0) / 3)
    assert summary["classes_present"] == 3


def test_absent_class_is_excluded_from_miou():
    conf = np.array([[4, 0], [0, 0]])
    iou = iou_per_class(conf)
    assert iou[0] == 1.0 and np.isnan(iou[1])
    assert summarize(conf)["mean_iou"] == 1.0
    assert summarize(conf)["classes_present"] == 1


def test_remap_paris_lille_ids_to_model_indices():
    raw = np.array([304020000, 203000000, 999, 100000000])
    np.testing.assert_array_equal(remap_labels(raw), [11, 1, IGNORE_INDEX, 0])


def test_class_table_follows_checkpoint_mapping():
    # Le checkpoint stocke label_to_idx avec des clés NumPy ; l'ordre peut différer de la table par défaut.
    mapping = {np.int64(304020000): 0, np.int64(203000000): 1, np.int64(123): 2}
    raw_ids, names, palette = class_table(mapping, 3)
    assert raw_ids == [304020000, 203000000, 123]
    assert names[:2] == ["arbre", "bâtiment"] and names[2] == "classe 2"
    assert palette.shape == (3, 3) and palette.dtype == np.uint8
    np.testing.assert_array_equal(palette[0], PALETTE[RAW_TO_INDEX[304020000]])


def test_default_table_has_twelve_distinct_classes():
    assert len(CLASS_NAMES) == len(set(CLASS_NAMES)) == 12
    assert len({tuple(c) for c in PALETTE}) == 12


def test_colorize_paints_unknown_labels_black():
    colors = colorize(np.array([11, -1, 99]))
    np.testing.assert_array_equal(colors[0], PALETTE[11])
    np.testing.assert_array_equal(colors[1:], 0)
