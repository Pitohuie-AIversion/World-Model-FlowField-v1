"""Unit tests for ShearFlowDataset and Sliding Window mechanism."""

import os
import tempfile
import h5py
import numpy as np
import torch
import pytest
from torch.utils.data import DataLoader
from src.data.shear_flow_dataset import ShearFlowDataset
from src.data.normalization import FieldNormalizer
from src.data.windows import generate_window_indices


def create_mock_shear_flow_hdf5(file_path: str, n_sims: int = 2, t_steps: int = 15, ny: int = 32, nx: int = 64):
    """Creates a synthetic HDF5 file conforming to The Well's shear_flow schema."""
    with h5py.File(file_path, "w") as h5:
        # velocity: (N_sim, T, Ny, Nx, 2)
        vel = np.random.randn(n_sims, t_steps, ny, nx, 2).astype(np.float32)
        h5.create_dataset("velocity", data=vel)

        # pressure: (N_sim, T, Ny, Nx)
        p = np.random.randn(n_sims, t_steps, ny, nx).astype(np.float32)
        h5.create_dataset("pressure", data=p)

        # tracer: (N_sim, T, Ny, Nx)
        s = np.random.uniform(0.0, 1.0, size=(n_sims, t_steps, ny, nx)).astype(np.float32)
        h5.create_dataset("tracer", data=s)


def test_shear_flow_dataset():
    with tempfile.TemporaryDirectory() as tmpdir:
        mock_file = os.path.join(tmpdir, "shear_flow_Reynolds_1e4_Schmidt_1e-1.hdf5")
        create_mock_shear_flow_hdf5(mock_file, n_sims=2, t_steps=15, ny=32, nx=64)

        # L=4, H=2, stride=2
        dataset = ShearFlowDataset(
            file_paths=[mock_file],
            history_length=4,
            horizon=2,
            stride=2,
            preload_to_memory=False,
        )

        # Check total sample count
        # Windows per trajectory: (15 - 6) // 2 + 1 = 5 windows
        # 2 simulations * 5 windows = 10 samples
        assert len(dataset) == 10

        sample = dataset[0]
        assert sample["history"].shape == (4, 4, 32, 64)
        assert sample["future"].shape == (2, 4, 32, 64)
        assert sample["re"].item() == pytest.approx(1e4)
        assert sample["sc"].item() == pytest.approx(0.1)

        # Test DataLoader batching
        loader = DataLoader(dataset, batch_size=2, shuffle=False)
        batch = next(iter(loader))
        assert batch["history"].shape == (2, 4, 4, 32, 64)
        assert batch["future"].shape == (2, 2, 4, 32, 64)
        assert batch["re"].shape == (2,)
        assert batch["sc"].shape == (2,)
        dataset.close()


def test_dataset_with_normalizer():
    with tempfile.TemporaryDirectory() as tmpdir:
        mock_file = os.path.join(tmpdir, "shear_flow_Reynolds_5e4_Schmidt_1e0.hdf5")
        create_mock_shear_flow_hdf5(mock_file, n_sims=1, t_steps=10, ny=16, nx=32)

        normalizer = FieldNormalizer(
            mean=[0.0, 0.0, 1.0, 0.5],
            std=[1.0, 1.0, 2.0, 0.25],
        )

        dataset = ShearFlowDataset(
            file_paths=[mock_file],
            history_length=3,
            horizon=1,
            normalizer=normalizer,
        )

        sample = dataset[0]
        assert sample["history"].shape == (3, 4, 16, 32)
        assert sample["future"].shape == (1, 4, 16, 32)
        dataset.close()


@pytest.mark.parametrize("layout", ["channels_last", "channels_first", "separate"])
def test_cached_and_lazy_windows_match_with_tracer_alias(tmp_path, layout):
    path = str(tmp_path / "shear_flow_Reynolds_1e4_Schmidt_1e-1.hdf5")
    u = np.arange(2 * 7 * 5 * 9, dtype=np.float32).reshape(2, 7, 5, 9)
    with h5py.File(path, "w") as h5:
        if layout == "separate":
            h5["u"], h5["v"] = u, -u
        else:
            axis = -1 if layout == "channels_last" else 2
            h5["velocity"] = np.stack([u, -u], axis=axis)
        h5["pressure"] = (u + 1)[..., None]
        h5["s"] = (u + 2)[..., None]
        h5["time"] = np.arange(7, dtype=np.float32)
    expected = np.stack([u, -u, u + 1, u + 2], axis=2)[1, -5:, :, ::2, ::2]
    for preload in (False, True):
        ds = ShearFlowDataset(
            file_paths=[path], preload_to_memory=preload,
            downsample_factor=2, require_tracer=True,
        )
        try:
            sample = ds[-1]
            window = torch.cat([sample["history"], sample["future"]])
            torch.testing.assert_close(window, torch.from_numpy(expected))
            if preload:
                assert ds._cached_data[0].shape == (2, 7, 4, 3, 5)
        finally:
            ds.close()


def test_spawn_after_parent_reads_sample(tmp_path):
    path = str(tmp_path / "shear_flow_Reynolds_1e4_Schmidt_1e-1.hdf5")
    create_mock_shear_flow_hdf5(path, n_sims=1, t_steps=5, ny=4, nx=8)
    dataset = ShearFlowDataset(file_paths=[path])
    try:
        preview = dataset[0]
        batches = list(DataLoader(dataset, num_workers=1, multiprocessing_context="spawn"))
        torch.testing.assert_close(batches[0]["history"][0], preview["history"])
        assert dataset._file_handles[path].id.valid
    finally:
        dataset.close()


@pytest.mark.parametrize("steps", [12, 13])
def test_grouped_preload_reads_only_selected_trajectories(tmp_path, monkeypatch, steps):
    path = str(tmp_path / "shear_flow_Reynolds_1e4_Schmidt_1e-1.hdf5")
    u = np.arange(5 * steps * 5 * 9, dtype=np.float32).reshape(5, steps, 5, 9)
    with h5py.File(path, "w") as h5:
        h5.create_dataset("velocity", data=np.stack([u, -u], axis=-1), compression="gzip")
        h5["time"] = np.arange(steps, dtype=np.float32)

    selected = set()
    read = h5py.Dataset.__getitem__

    def track_read(dataset, key):
        if dataset.name == "/velocity":
            selected.update(np.atleast_1d(np.arange(dataset.shape[0])[key[0]]))
        return read(dataset, key)

    monkeypatch.setattr(h5py.Dataset, "__getitem__", track_read)
    ds = ShearFlowDataset(
        trajectories=[{"file_path": path, "traj_idx": i, "cluster_id": 10 + i} for i in (4, 1)],
        history_length=4, horizon=2, stride=3, downsample_factor=2, preload_to_memory=True,
    )
    try:
        assert selected == {1, 4}
        assert ds._cached_data[0].shape == (2, steps, 4, 3, 5)
        assert len(ds) == 6
        for index, (sim, start) in enumerate((s, t) for s in (1, 4) for t in (0, 3, 6)):
            sample = ds[index]
            assert sample["traj_idx"].item() == sim
            assert sample["cluster_id"].item() == 10 + sim
            assert sample["start_t"].item() == start
            frames = torch.cat([sample["history"], sample["future"]])
            torch.testing.assert_close(frames[:, 0], torch.from_numpy(u[sim, start:start + 6, ::2, ::2]))
            torch.testing.assert_close(sample["time"], torch.arange(start, start + 6, dtype=torch.float32))
    finally:
        ds.close()
