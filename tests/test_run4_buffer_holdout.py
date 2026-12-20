import numpy as np

from subsurface_uq.experiments.legacy.run4_buffer_holdout import Wells, geometry, splits


def test_distance_in_projected_metres_including_outside_corners():
    # The native axes are rotated relative to projected east/north.
    angle = np.deg2rad(28.)
    rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    rc = np.array([[4.5, 4.5], [-2.5, 4.5], [-2., -2.5], [9.5, 2.]])
    affine = [10., 0., 500., 0., -10., 1000.]
    to_xy = np.array([[0., 10.], [-10., 0.]])
    registration = {"native_rc_to_parent_rc": rotation/5, "parent_rc_offset": [2., 3.]}
    xy = (rc @ (rotation/5).T + [2.5, 3.5]) @ to_xy.T + [500., 1000.]
    actual, inside, distance = geometry(xy, registration, affine, (10, 10))
    np.testing.assert_allclose(actual, rc, atol=1e-12)
    np.testing.assert_allclose(distance, [10., 4., 5., 0.], atol=1e-12)
    np.testing.assert_array_equal(inside[:3], [True, False, False])


def test_holdout_blocks_exclude_exterior_training_wells_and_apply_guard():
    interior = np.array([[i*2000+1900., 500.] for i in range(6)])
    exterior = np.array([[5500., 600.], [9100., -100.]])
    xy = np.vstack([interior, exterior])
    n = len(xy)
    inside = np.arange(n) < len(interior)
    wells = Wells(np.arange(n), xy, xy, np.arange(n, dtype=float), inside, np.zeros(n))
    tested = {0: [], 500: []}
    by_fold = {}
    for guard, fold, test, allowed in splits(wells):
        assert np.all(inside[test])
        tested[guard].extend(np.where(test)[0])
        if guard == 0:
            by_fold[fold] = (test, allowed)
        else:
            np.testing.assert_array_equal(test, by_fold[fold][0])
            assert np.all(~allowed | by_fold[fold][1])
        for lo in np.floor(xy[test] / 2000) * 2000:
            excluded = np.all((xy >= lo - guard) & (xy < lo + 2000 + guard), axis=1)
            assert not np.any(excluded & allowed)
    for indices in tested.values():
        np.testing.assert_array_equal(sorted(indices), np.flatnonzero(inside))
