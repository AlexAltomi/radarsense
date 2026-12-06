"""The INT8 check must reject the Week 4 fake INT8 file and accept a file that really stores 8-bit weights."""
import pytest
from int8_check import MAX_SIZE_RATIO, judge

FP32 = 269_544  # bytes of the Week 4 FP32 file
FAKE = 283_424  # bytes of the Week 4 "INT8" file, which still held float32 weights


def tensors(*dtypes):
    return [{"name": f"t{i}", "shape": [1], "dtype": d} for i, d in enumerate(dtypes)]


def test_the_week_4_fake_int8_file_is_rejected_even_with_8_bit_tensors():
    ok, reason = judge(FP32, FAKE, tensors("int8", "float32", "int8"))
    assert not ok and "105%" in reason and "float32" in reason


def test_a_much_smaller_file_with_8_bit_tensors_is_accepted():
    ok, reason = judge(FP32, 90_000, tensors("int8", "int32", "float32"))
    assert ok and "33%" in reason


def test_a_small_file_without_8_bit_tensors_is_rejected():
    ok, reason = judge(FP32, 90_000, tensors("float16", "float32"))
    assert not ok and "No 8-bit tensor" in reason


def test_the_size_limit_is_a_hard_edge():
    edge = int(FP32 * MAX_SIZE_RATIO)
    assert judge(FP32, edge, tensors("int8"))[0]
    assert not judge(FP32, edge + 100, tensors("int8"))[0]


def test_uint8_counts_as_8_bit():
    assert judge(FP32, 80_000, tensors("uint8"))[0]


@pytest.mark.parametrize("size", [FP32, FP32 * 2])
def test_a_file_as_large_as_fp32_is_never_real_int8(size):
    assert not judge(FP32, size, tensors("int8"))[0]
