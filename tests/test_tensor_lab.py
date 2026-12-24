"""
Faz 4 - Tensor ve Neural Network Lab Birim Testleri
"""

import pytest
from src.tensor.tensor_ops import TensorOps
from src.tensor.nn_ops import NNOps


def test_tensor_inspection():
    # 3D Tensor: [Batch=2, Seq=4, Dim=8]
    info = TensorOps.inspect_tensor([2, 4, 8], dtype_str="float32")
    assert info["rank"] == 3
    assert info["numel"] == 64
    assert info["bytes_per_element"] == 4
    assert info["total_bytes"] == 256
    assert info["is_contiguous"] is True
    assert len(info["stride"]) == 3
    assert info["stride"] == [32, 8, 1]

    # Non-contiguous transpose test
    transposed_info = TensorOps.inspect_tensor([2, 4, 8], dtype_str="float32", simulate_transpose=True)
    assert transposed_info["is_contiguous"] is False
    assert transposed_info["shape"] == [2, 8, 4]


def test_broadcasting_compatible():
    # [3, 1] and [1, 4] -> [3, 4]
    result = TensorOps.check_broadcasting([3, 1], [1, 4])
    assert result["is_compatible"] is True
    assert result["result_shape"] == [3, 4]
    assert len(result["steps"]) == 2

    # [2, 3, 4] and [4] -> [2, 3, 4]
    res2 = TensorOps.check_broadcasting([2, 3, 4], [4])
    assert res2["is_compatible"] is True
    assert res2["result_shape"] == [2, 3, 4]


def test_broadcasting_incompatible():
    # [3, 2] and [3, 3] -> Incompatible
    result = TensorOps.check_broadcasting([3, 2], [3, 3])
    assert result["is_compatible"] is False
    assert result["result_shape"] is None
    assert result["error_dimension"] is not None


def test_gemm_simulation():
    # A: 2x3, B: 3x2
    mat_a = [
        [1.0, 2.0, 3.0],
        [4.0, 5.0, 6.0]
    ]
    mat_b = [
        [7.0, 8.0],
        [9.0, 1.0],
        [2.0, 3.0]
    ]
    gemm_res = TensorOps.simulate_gemm(mat_a, mat_b, bias=[0.5, 1.0])
    assert gemm_res["shape_c"] == [2, 2]
    # C[0][0] = 1*7 + 2*9 + 3*2 + 0.5 = 7 + 18 + 6 + 0.5 = 31.5
    assert gemm_res["matrix_c"][0][0] == 31.5
    assert len(gemm_res["cell_steps"]) == 4

    # Dimension mismatch check
    with pytest.raises(ValueError):
        TensorOps.simulate_gemm(mat_a, [[1.0, 2.0]])


def test_activations_and_derivatives():
    inputs = [-2.0, -0.5, 0.0, 0.5, 2.0]
    act = NNOps.compute_activations(inputs)
    assert len(act["data_points"]) == 5
    
    # ReLU properties
    assert act["data_points"][0]["relu"] == 0.0
    assert act["data_points"][4]["relu"] == 2.0

    # GELU smooth negative property
    assert act["data_points"][0]["gelu"] < 0.0 or act["data_points"][1]["gelu"] < 0.0
    
    # Softmax sum ~ 1.0
    s_sum = sum(p["softmax"] for p in act["data_points"])
    assert round(s_sum, 2) == 1.0


def test_linear_forward_backward():
    x = [1.0, 2.0]
    target = [3.0]
    res = NNOps.simulate_linear_forward_backward(x, target, learning_rate=0.01)
    
    assert res["in_features"] == 2
    assert res["out_features"] == 1
    assert "predictions" in res
    assert "loss" in res
    assert "weight_gradients" in res
    assert "updated_weights" in res


def test_transformer_ffn():
    d_model = 8
    ffn_res = NNOps.simulate_transformer_ffn(d_model=d_model, sequence_length=4)
    assert ffn_res["d_ff"] == 32
    assert ffn_res["input_shape"] == [1, 4, 8]
    assert ffn_res["hidden_expanded_shape"] == [1, 4, 32]
    assert ffn_res["output_shape"] == [1, 4, 8]


def test_gemm_benchmark():
    bench = TensorOps.benchmark_gemm(m=256, k=256, n=256)
    assert "cpu" in bench
    assert "total_flops" in bench
    assert bench["cpu"]["duration_ms"] >= 0
    if bench["mps_metal"] is not None and "duration_ms" in bench["mps_metal"]:
        assert bench["mps_metal"]["duration_ms"] >= 0

