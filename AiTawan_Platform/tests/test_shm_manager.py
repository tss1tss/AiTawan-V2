"""Tests for SharedMemoryManager adhering to AGENTS.md Rule 7."""

from multiprocessing.shared_memory import SharedMemory
import numpy as np
import pytest

from AiTawan.core.shm_manager import HEADER_SIZE, SharedMemoryError, SharedMemoryManager


@pytest.fixture(autouse=True)
def clean_shm():
    """Ensure all shared memory blocks are released after each test."""
    yield
    SharedMemoryManager.clear_all()


def test_rule_7_rejection_of_non_ndarray():
    """STRICT RULE 7: Shared memory is EXCLUSIVELY for numpy.ndarray.

    Reject strings, dicts, lists, ints, None, and arbitrary objects.
    """
    manager = SharedMemoryManager()

    forbidden_inputs = [
        "not an image string",
        {"key": "value"},
        [1, 2, 3],
        12345,
        None,
        {"shape": [10, 10], "data": "dummy"},
    ]

    for item in forbidden_inputs:
        with pytest.raises(TypeError) as excinfo:
            manager.write_image(item)
        assert "STRICT SHARED MEMORY RULE VIOLATION (AGENTS.md Rule 7)" in str(excinfo.value)


def test_write_and_read_color_image():
    """Verify storing and reading a 3-channel BGR/RGB OpenCV image."""
    manager = SharedMemoryManager()

    # Typical OpenCV frame: (480, 640, 3) uint8
    img = np.random.randint(0, 256, (480, 640, 3), dtype=np.uint8)

    shm_name = manager.write_image(img)
    assert isinstance(shm_name, str)
    assert len(shm_name) > 0

    recovered = manager.read_image(shm_name, copy=True)
    assert recovered.shape == (480, 640, 3)
    assert recovered.dtype == np.uint8
    assert np.array_equal(img, recovered)

    # Release block
    assert manager.release_image(shm_name) is True


def test_read_image_without_copy():
    """Verify read_image with copy=False provides a direct view into shared memory."""
    manager = SharedMemoryManager()

    img = np.zeros((10, 10, 3), dtype=np.uint8)
    img[0, 0] = [10, 20, 30]

    shm_name = manager.write_image(img)
    view = manager.read_image(shm_name, copy=False)

    assert np.array_equal(img, view)
    assert manager.release_image(shm_name) is True


def test_write_and_read_grayscale_image():
    """Verify storing and reading a 2D grayscale image."""
    manager = SharedMemoryManager()

    img = np.random.randint(0, 256, (120, 160), dtype=np.uint8)

    shm_name = manager.write_image(img)
    recovered = manager.read_image(shm_name)

    assert recovered.shape == (120, 160)
    assert recovered.dtype == np.uint8
    assert np.array_equal(img, recovered)

    manager.release_image(shm_name)


def test_write_and_read_float_image():
    """Verify storing and reading float32 arrays (depth maps or normalized tensors)."""
    manager = SharedMemoryManager()

    img = np.random.randn(224, 224, 3).astype(np.float32)

    shm_name = manager.write_image(img)
    recovered = manager.read_image(shm_name)

    assert recovered.shape == (224, 224, 3)
    assert recovered.dtype == np.float32
    assert np.allclose(img, recovered)

    manager.release_image(shm_name)


def test_non_contiguous_slice_image():
    """Verify handling of sliced / non-contiguous image arrays."""
    manager = SharedMemoryManager()

    full = np.random.randint(0, 256, (100, 100, 3), dtype=np.uint8)
    # Slicing creates non-contiguous array
    sliced = full[::-1, :, ::-1]
    assert not sliced.flags["C_CONTIGUOUS"]

    shm_name = manager.write_image(sliced)
    recovered = manager.read_image(shm_name)

    assert recovered.shape == sliced.shape
    assert np.array_equal(sliced, recovered)

    manager.release_image(shm_name)


def test_block_reuse_and_resize():
    """Verify reusing an existing block with fixed name, and resizing when larger."""
    manager = SharedMemoryManager()
    custom_name = "test_custom_block_001"

    img_small = np.zeros((10, 10), dtype=np.uint8)
    name1 = manager.write_image(img_small, name=custom_name)
    assert name1 == custom_name

    # Overwrite with same size or smaller - should reuse block
    img_same = np.ones((10, 10), dtype=np.uint8) * 50
    name2 = manager.write_image(img_same, name=custom_name)
    assert name2 == custom_name
    recovered = manager.read_image(name2)
    assert np.array_equal(recovered, img_same)

    # Overwrite with larger image - should re-allocate
    img_large = np.zeros((100, 100), dtype=np.uint8)
    name3 = manager.write_image(img_large, name=custom_name)
    assert name3 == custom_name
    recovered_large = manager.read_image(name3)
    assert recovered_large.shape == (100, 100)

    manager.release_image(custom_name)


def test_invalid_header_raises_error():
    """Verify reading a shared memory block with corrupt/invalid magic header fails gracefully."""
    raw_shm = SharedMemory(create=True, size=512)
    raw_shm.buf[:4] = b"BAD!"

    manager = SharedMemoryManager()
    try:
        with pytest.raises(SharedMemoryError) as exc:
            manager.read_image(raw_shm.name)
        assert "invalid magic header" in str(exc.value)
    finally:
        raw_shm.close()
        raw_shm.unlink()


def test_invalid_metadata_length_raises_error():
    """Verify corrupt metadata length header raises error."""
    import struct

    raw_shm = SharedMemory(create=True, size=512)
    raw_shm.buf[:4] = b"AIMG"
    raw_shm.buf[4:8] = struct.pack("<I", 999999)  # Exceeds max header

    manager = SharedMemoryManager()
    try:
        with pytest.raises(SharedMemoryError) as exc:
            manager.read_image(raw_shm.name)
        assert "Invalid metadata length" in str(exc.value)
    finally:
        raw_shm.close()
        raw_shm.unlink()


def test_context_manager_cleanup():
    """Verify context manager automatically cleans up shared memory."""
    img = np.zeros((50, 50), dtype=np.uint8)
    shm_name = None

    with SharedMemoryManager() as smm:
        shm_name = smm.write_image(img)
        assert smm.exists(shm_name) is True

    # After exit, the manager should have released its blocks
    mgr = SharedMemoryManager()
    assert mgr.exists(shm_name) is False


def test_read_nonexistent_block_raises():
    """Verify reading a nonexistent block raises SharedMemoryError."""
    manager = SharedMemoryManager()

    with pytest.raises(SharedMemoryError):
        manager.read_image("nonexistent_aitawan_block_xyz")


def test_release_nonexistent_block():
    """Verify releasing an untracked or nonexistent block returns False without raising."""
    manager = SharedMemoryManager()
    assert manager.release_image("nonexistent_aitawan_block_xyz") is False


def test_class_level_api():
    """Verify class-level convenience methods."""
    img = np.ones((64, 64, 3), dtype=np.uint8) * 128

    shm_name = SharedMemoryManager.write(img)
    recovered = SharedMemoryManager.read(shm_name)

    assert np.array_equal(img, recovered)
    assert SharedMemoryManager.release(shm_name) is True
