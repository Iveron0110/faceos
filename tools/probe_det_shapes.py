import numpy as np, onnxruntime as ort
p = r"D:\AndroidProject\app\src\main\assets\models\scrfd_500m_kps.onnx"
so = ort.SessionOptions(); so.log_severity_level = 3
s = ort.InferenceSession(p, so, providers=["CPUExecutionProvider"])
iname = s.get_inputs()[0].name
print("input:", s.get_inputs()[0].shape, s.get_inputs()[0].type)
for size in (320, 640):
    x = (np.random.rand(1,3,size,size).astype(np.float32)*255 - 127.5)/128
    outs = s.run(None, {iname: x})
    shapes = [o.shape for o in outs]
    print(f"size={size} -> {len(outs)} outputs, shapes={shapes}")
