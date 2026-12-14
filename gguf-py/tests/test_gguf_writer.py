import argparse
import numpy as np
import pytest

from gguf import (
    GGML_QUANT_SIZES,
    GGML_ROW_META_SIZES,
    GGMLQuantizationType,
    GGUFReader,
    GGUFWriter,
    LlamaFileType,
    quant_row_size,
    quant_shape_from_byte_shape,
    quant_shape_to_byte_shape,
)
from gguf.scripts.gguf_convert_endian import convert_byteorder


@pytest.mark.parametrize("use_temp_file", [False, True])
def test_tensor_filter_preserves_data_offsets(tmp_path, use_temp_file):
    path = tmp_path / "filtered.gguf"
    data = np.arange(32, dtype=np.float32).reshape(1, 32)
    writer = GGUFWriter(path, "qwen4exp", use_temp_file=use_temp_file,
                        tensor_filter=lambda name: name != "excluded")
    writer.add_tensor("first", data)
    writer.add_tensor("excluded", data + 100)
    writer.add_tensor("last", data + 200)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    tensors = GGUFReader(path).tensors
    assert [t.name for t in tensors] == ["first", "last"]
    np.testing.assert_array_equal(tensors[0].data, data)
    np.testing.assert_array_equal(tensors[1].data, data + 200)


def test_kt_row_meta_shapes():
    assert GGML_QUANT_SIZES[GGMLQuantizationType.IQ3_KT] == (256, 100)
    assert GGML_QUANT_SIZES[GGMLQuantizationType.IQ4_KT] == (256, 128)
    assert GGML_ROW_META_SIZES[GGMLQuantizationType.IQ3_KT] == 4
    assert GGML_ROW_META_SIZES[GGMLQuantizationType.IQ4_KT] == 4
    assert LlamaFileType.MOSTLY_IQ3_KT == 43
    assert LlamaFileType.MOSTLY_IQ4_KT == 44

    assert quant_row_size(0, GGMLQuantizationType.IQ3_KT) == 0
    assert quant_row_size(256, GGMLQuantizationType.IQ3_KT) == 104
    assert quant_row_size(512, GGMLQuantizationType.IQ3_KT) == 204
    assert quant_row_size(256, GGMLQuantizationType.IQ4_KT) == 132
    assert quant_row_size(512, GGMLQuantizationType.IQ4_KT) == 260

    assert quant_shape_to_byte_shape((5, 512), GGMLQuantizationType.IQ3_KT) == (5, 204)
    assert quant_shape_from_byte_shape((5, 204), GGMLQuantizationType.IQ3_KT) == (5, 512)
    assert quant_shape_to_byte_shape((2, 4, 256), GGMLQuantizationType.IQ4_KT) == (2, 4, 132)
    assert quant_shape_from_byte_shape((2, 4, 132), GGMLQuantizationType.IQ4_KT) == (2, 4, 256)
    assert quant_shape_to_byte_shape((3, 0), GGMLQuantizationType.IQ3_KT) == (3, 0)
    assert quant_shape_from_byte_shape((3, 0), GGMLQuantizationType.IQ3_KT) == (3, 0)
    assert quant_shape_to_byte_shape((), GGMLQuantizationType.IQ3_KT) == ()
    assert quant_shape_from_byte_shape((), GGMLQuantizationType.IQ3_KT) == ()

    with pytest.raises(ValueError):
        quant_shape_from_byte_shape((5, 200), GGMLQuantizationType.IQ3_KT)
    with pytest.raises(ValueError):
        quant_shape_from_byte_shape((5, 4), GGMLQuantizationType.IQ4_KT)


@pytest.mark.parametrize("use_temp_file", [False, True])
def test_kt_gguf_roundtrip_and_endian_conversion(tmp_path, monkeypatch, use_temp_file):
    rng = np.random.default_rng(1234)
    w3 = rng.integers(0, 256, size=(5, 204), dtype=np.uint8)
    w4 = rng.integers(0, 256, size=(2, 4, 132), dtype=np.uint8)
    w3_empty_cols = np.zeros((3, 0), dtype=np.uint8)
    w4_empty_rows = np.zeros((0, 132), dtype=np.uint8)

    path = tmp_path / "kt_roundtrip.gguf"
    writer = GGUFWriter(path, "llama", use_temp_file=use_temp_file)
    writer.add_file_type(LlamaFileType.MOSTLY_IQ3_KT)
    writer.add_tensor("kt3.weight", w3, raw_dtype=GGMLQuantizationType.IQ3_KT)
    writer.add_tensor("kt4.weight", w4, raw_dtype=GGMLQuantizationType.IQ4_KT)
    writer.add_tensor("kt3_empty_cols.weight", w3_empty_cols, raw_dtype=GGMLQuantizationType.IQ3_KT)
    writer.add_tensor("kt4_empty_rows.weight", w4_empty_rows, raw_dtype=GGMLQuantizationType.IQ4_KT)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    reader = GGUFReader(path, "r")
    assert len(reader.tensors) == 4
    t3, t4, t3_ec, t4_er = reader.tensors
    assert t3.tensor_type == GGMLQuantizationType.IQ3_KT
    assert t3.shape.tolist() == [512, 5]
    assert t3.n_bytes == 5 * 204
    assert t3.data.shape == (5, 204)
    np.testing.assert_array_equal(t3.data, w3)

    assert t4.tensor_type == GGMLQuantizationType.IQ4_KT
    assert t4.shape.tolist() == [256, 4, 2]
    assert t4.n_bytes == 2 * 4 * 132
    assert t4.data.shape == (2, 4, 132)
    np.testing.assert_array_equal(t4.data, w4)

    assert t3_ec.shape.tolist() == [0, 3]
    assert t3_ec.n_bytes == 0
    assert t3_ec.data.shape == (3, 0)
    assert t4_er.shape.tolist() == [256, 0]
    assert t4_er.n_bytes == 0
    assert t4_er.data.shape == (0, 132)
    del reader

    monkeypatch.setattr("builtins.input", lambda _prompt="": "YES")
    r_be = GGUFReader(path, "r+")
    convert_byteorder(r_be, argparse.Namespace(order="big", dry_run=False))
    del r_be

    r_check = GGUFReader(path, "r")
    t3_be, t4_be, t3_ec_be, t4_er_be = r_check.tensors
    np.testing.assert_array_equal(t3_be.data[:, 0:4], w3[:, 0:4][:, ::-1])
    np.testing.assert_array_equal(t3_be.data[:, 4:8], w3[:, 4:8])  # IQ3_KT subblock scales stay unswapped
    assert not np.array_equal(t3_be.data[:, 8:72], w3[:, 8:72])
    np.testing.assert_array_equal(t3_be.data[:, 72:104], w3[:, 72:104])  # IQ3_KT qh bytes stay unswapped
    np.testing.assert_array_equal(t4_be.data[:, :, 0:4], w4[:, :, 0:4][:, :, ::-1])
    assert not np.array_equal(t4_be.data[:, :, 4:36], w4[:, :, 4:36])
    np.testing.assert_array_equal(t4_be.data[:, :, 36:], w4[:, :, 36:])  # IQ4_KT ql/qh bytes stay unswapped
    assert t3_ec_be.data.shape == (3, 0)
    assert t4_er_be.data.shape == (0, 132)
    del r_check

    r_le = GGUFReader(path, "r+")
    convert_byteorder(r_le, argparse.Namespace(order="little", dry_run=False))
    del r_le

    r_final = GGUFReader(path, "r")
    np.testing.assert_array_equal(r_final.tensors[0].data, w3)
    np.testing.assert_array_equal(r_final.tensors[1].data, w4)
    assert r_final.tensors[2].data.shape == (3, 0)
    assert r_final.tensors[3].data.shape == (0, 132)
