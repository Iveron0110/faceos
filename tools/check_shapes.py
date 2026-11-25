import sys
import numpy as np
import onnxruntime as ort

path = sys.argv[1]
sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
print("input name:", sess.get_inputs()[0].name, sess.get_inputs()[0].shape)
print("outputs:", [(o.name, o.shape) for o in sess.get_outputs()])

for size in (320, 640):
    x = np.zeros((1, 3, size, size), dtype=np.float32)
    try:
        outs = sess.run(None, {sess.get_inputs()[0].name: x})
        print(f"--- {size}x{size} OK, {len(outs)} outputs")
        for o, meta in zip(outs, sess.get_outputs()):
            print("   ", meta.name, o.shape, o.dtype)
    except Exception as e:
        print(f"--- {size}x{size} FAIL: {e}")
