"""Quantize the ONNX model to INT8 for mobile deployment."""
import pathlib
import numpy as np
import onnxruntime as ort
from onnxruntime.quantization import quantize_dynamic, QuantType

IN_ONNX = "assets/models/saarthi_speed_v4.onnx"
OUT_ONNX = "assets/models/saarthi_speed_v4_int8.onnx"

if __name__ == "__main__":
    print("Quantizing ONNX to INT8...")
    quantize_dynamic(
        model_input=IN_ONNX,
        model_output=OUT_ONNX,
        weight_type=QuantType.QUInt8
    )
    print(f"Successfully exported {OUT_ONNX} ({pathlib.Path(OUT_ONNX).stat().st_size / 1024:.1f} KB)")

    # Parity Check
    print("\nRunning Parity Check (INT8 vs original)...")
    sess_fp32 = ort.InferenceSession(IN_ONNX)
    sess_int8 = ort.InferenceSession(OUT_ONNX)

    x_np = np.random.default_rng(0).standard_normal((10, 50, 9), dtype=np.float32)
    y_fp32 = sess_fp32.run(None, {"imu_window": x_np})[0]
    y_int8 = sess_int8.run(None, {"imu_window": x_np})[0]

    d_vel = np.abs(y_fp32[:, 0] - y_int8[:, 0])
    d_head = np.abs((np.rad2deg(np.arctan2(y_fp32[:, 1], y_fp32[:, 2])) - np.rad2deg(np.arctan2(y_int8[:, 1], y_int8[:, 2])) + 180) % 360 - 180)

    print(f"  max |dvel|  = {d_vel.max():.6f}")
    print(f"  max |dhead| = {d_head.max():.6f} deg")
    
    if d_vel.max() < 0.05 and d_head.max() < 2.0:
        print("PARITY PASS! (INT8 model is ready for mobile)")
    else:
        print("PARITY FAIL!")
